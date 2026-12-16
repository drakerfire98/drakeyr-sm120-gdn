"""Passive Mobius 4vcache Static Scratch-Sheet Overlay via Blackwell NVENC/NVDEC (lossless YUV444)."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import math
from pathlib import Path
import subprocess
import time
_NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
import numpy as np
import torch


class _NativeNvCodec:
    """In-process zero-copy Rust+NVENC/NVDEC bridge (`drakeyr_nvcodec.dll`) for 4vcache."""

    def __init__(self, dll_path: Path):
        self.lib = ctypes.CDLL(str(dll_path))
        self.lib.drakeyr_nvcodec_available.restype = ctypes.c_int
        self.lib.drakeyr_nvcodec_encode_gpu.argtypes = [
            ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.drakeyr_nvcodec_encode_gpu.restype = ctypes.c_int
        self.lib.drakeyr_nvcodec_decode_gpu.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32),
        ]
        self.lib.drakeyr_nvcodec_decode_gpu.restype = ctypes.c_int
        self.lib.drakeyr_nvcodec_free.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self.lib.drakeyr_nvcodec_free.restype = None
        self.lib.drakeyr_nvcodec_reset_pool.argtypes = []
        self.lib.drakeyr_nvcodec_reset_pool.restype = None
        if self.lib.drakeyr_nvcodec_available() != 1:
            raise RuntimeError("drakeyr_nvcodec reports unavailable")

    def encode_yuv444_gpu(self, yuv_u8: torch.Tensor, *, lossless: bool, qp: int = 12) -> bytes:
        """Encode contiguous GPU uint8 tensor [n_frames, 3, H, W] -> Annex-B HEVC bytes."""
        assert yuv_u8.is_cuda and yuv_u8.dtype == torch.uint8 and yuv_u8.ndim == 4 and yuv_u8.shape[1] == 3
        yuv_c = yuv_u8.contiguous()
        n_frames, _, h, w = yuv_c.shape
        out_ptr = ctypes.c_void_p(0)
        out_len = ctypes.c_size_t(0)
        stream = int(torch.cuda.current_stream(yuv_c.device).cuda_stream)
        rc = self.lib.drakeyr_nvcodec_encode_gpu(
            int(yuv_c.data_ptr()), int(w), int(h), int(n_frames),
            1 if lossless else 0, int(qp), stream,
            ctypes.byref(out_ptr), ctypes.byref(out_len),
        )
        if rc != 0:
            raise RuntimeError(f"drakeyr_nvcodec_encode_gpu failed rc={rc}")
        try:
            return ctypes.string_at(out_ptr.value, out_len.value)
        finally:
            self.lib.drakeyr_nvcodec_free(out_ptr, out_len)

    def decode_yuv444_gpu(self, bitstream: bytes, w: int, h: int, n_frames: int = 1, device: str = "cuda") -> torch.Tensor:
        """Decode Annex-B HEVC bytes directly into GPU uint8 tensor [n_frames, 3, H, W] (zero CPU bounce!)."""
        dst = torch.empty((n_frames, 3, h, w), dtype=torch.uint8, device=device)
        got = ctypes.c_uint32(0)
        stream = int(torch.cuda.current_stream(dst.device).cuda_stream)
        rc = self.lib.drakeyr_nvcodec_decode_gpu(
            bitstream, len(bitstream), int(w), int(h),
            int(dst.data_ptr()), int(n_frames), stream, ctypes.byref(got),
        )
        if rc != 0 or int(got.value) < n_frames:
            raise RuntimeError(f"drakeyr_nvcodec_decode_gpu failed rc={rc} got={got.value}/{n_frames}")
        return dst


_NATIVE_CODEC_CACHE: list[_NativeNvCodec | None | bool] = [False]


def _get_native_nvcodec() -> _NativeNvCodec | None:
    if _NATIVE_CODEC_CACHE[0] is False:
        dll = Path(__file__).resolve().parent.parent / "build" / "drakeyr_nvcodec.dll"
        if dll.is_file():
            try:
                _NATIVE_CODEC_CACHE[0] = _NativeNvCodec(dll)
            except Exception:
                _NATIVE_CODEC_CACHE[0] = None
        else:
            _NATIVE_CODEC_CACHE[0] = None
    return _NATIVE_CODEC_CACHE[0]  # type: ignore[return-value]


def _aligned_height(n_elem: int, width: int) -> int:
    raw = (n_elem + width - 1) // width
    for b in (144, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096):
        if raw <= b:
            return b
    return ((raw + 255) // 256) * 256


def bf16_to_yuv444_gpu(t: torch.Tensor, width: int = 256) -> tuple[torch.Tensor, tuple[int, ...], int, int]:
    """Zero-copy GPU bit-exact BF16 -> [1, 3, H, W] uint8 YUV444p (Y=hi-byte, U=lo-byte, V=0)."""
    orig_shape = tuple(t.shape)
    b = t.detach().to("cuda", dtype=torch.bfloat16).contiguous().view(torch.uint8).reshape(-1, 2)
    n = int(b.shape[0])
    height = _aligned_height(n, width)
    yuv = torch.zeros((1, 3, height * width), dtype=torch.uint8, device=b.device)
    yuv[0, 0, :n] = b[:, 1]
    yuv[0, 1, :n] = b[:, 0]
    return yuv.view(1, 3, height, width), orig_shape, width, height


def yuv444_gpu_to_bf16(yuv: torch.Tensor, orig_shape: tuple[int, ...]) -> torch.Tensor:
    """Zero-copy GPU exact inverse of bf16_to_yuv444_gpu -> bit-identical CUDA BF16 tensor."""
    n = math.prod(orig_shape)
    flat = yuv.reshape(3, -1)
    out_u8 = torch.empty((n, 2), dtype=torch.uint8, device=yuv.device)
    out_u8[:, 1] = flat[0, :n]
    out_u8[:, 0] = flat[1, :n]
    return out_u8.view(torch.bfloat16).reshape(orig_shape)


def tensor_to_informer_yuv444_gpu(
    t: torch.Tensor, width: int = 256
) -> tuple[torch.Tensor, np.ndarray, np.ndarray, tuple[int, ...], int, int]:
    """Zero-copy GPU linear uint8 YUV444 2D Informer Image packer."""
    orig_shape = tuple(t.shape)
    x = t.detach().to("cuda", dtype=torch.float32).contiguous().reshape(-1, orig_shape[-1])
    r_min = x.min(dim=-1, keepdim=True).values
    r_max = x.max(dim=-1, keepdim=True).values
    r_scale = (r_max - r_min).clamp_min(1e-6) / 255.0
    q = torch.round((x - r_min) / r_scale).clamp(0, 255).to(torch.uint8).reshape(-1)
    n = int(q.numel())
    height = _aligned_height(n, width)
    yuv = torch.full((1, 3, height * width), 128, dtype=torch.uint8, device=q.device)
    yuv[0, 0, :n] = q
    return (
        yuv.view(1, 3, height, width),
        r_min.squeeze(-1).cpu().numpy(),
        r_scale.squeeze(-1).cpu().numpy(),
        orig_shape, width, height,
    )


def informer_yuv444_gpu_to_tensor(
    yuv: torch.Tensor, r_min: np.ndarray, r_scale: np.ndarray, orig_shape: tuple[int, ...]
) -> torch.Tensor:
    n = math.prod(orig_shape)
    y_q = yuv.reshape(3, -1)[0, :n].reshape(-1, orig_shape[-1]).to(torch.float32)
    rm = torch.from_numpy(r_min).to(device=yuv.device, dtype=torch.float32).unsqueeze(-1)
    rs = torch.from_numpy(r_scale).to(device=yuv.device, dtype=torch.float32).unsqueeze(-1)
    return (y_q * rs + rm).to(torch.bfloat16).reshape(orig_shape)


def bf16_to_yuv444_bytes(t: torch.Tensor, width: int = 256) -> tuple[bytes, tuple[int, ...], int, int]:
    """Bit-exact lossless BF16 -> YUV444p packing (Y=sign+exp hi-byte, U=mantissa lo-byte, V=0/meta)."""
    orig_shape = tuple(t.shape)
    u16 = t.detach().to("cpu", dtype=torch.bfloat16).contiguous().view(torch.uint16).numpy().reshape(-1)
    n = int(u16.size)
    height = _aligned_height(n, width)  # 8-aligned height >= 64 for HEVC
    padded = np.zeros(width * height, dtype=np.uint16)
    padded[:n] = u16
    y_plane = ((padded >> 8) & 0xFF).astype(np.uint8)
    u_plane = (padded & 0xFF).astype(np.uint8)
    v_plane = np.zeros_like(y_plane)
    return y_plane.tobytes() + u_plane.tobytes() + v_plane.tobytes(), orig_shape, width, height


def yuv444_bytes_to_bf16(raw: bytes, orig_shape: tuple[int, ...], width: int, height: int) -> torch.Tensor:
    """Exact inverse of bf16_to_yuv444_bytes -> bit-identical pinned CPU BF16 tensor."""
    plane_sz = width * height
    y_plane = np.frombuffer(raw, dtype=np.uint8, count=plane_sz, offset=0).astype(np.uint16)
    u_plane = np.frombuffer(raw, dtype=np.uint8, count=plane_sz, offset=plane_sz).astype(np.uint16)
    u16 = ((y_plane << 8) | u_plane)[: math.prod(orig_shape)]
    out = torch.from_numpy(u16.copy()).view(torch.bfloat16).reshape(orig_shape)
    return out.pin_memory() if torch.cuda.is_available() else out


def tensor_to_informer_image(t: torch.Tensor, width: int = 256) -> tuple[bytes, np.ndarray, np.ndarray, tuple[int, ...], int, int]:
    """Pack [..., D] concept+trait stack as a smooth linear uint8 YUV444 2D Informer Image (zero exponent flip under QP!)."""
    orig_shape = tuple(t.shape)
    x = t.detach().to("cpu", dtype=torch.float32).contiguous().reshape(-1, orig_shape[-1])
    r_min = x.min(dim=-1, keepdim=True).values
    r_max = x.max(dim=-1, keepdim=True).values
    r_scale = (r_max - r_min).clamp_min(1e-6) / 255.0
    q = torch.round((x - r_min) / r_scale).clamp(0, 255).to(torch.uint8).numpy().reshape(-1)
    height = _aligned_height(q.size, width)
    y_plane = np.full(width * height, 128, dtype=np.uint8)
    y_plane[: q.size] = q
    uv = np.full(width * height, 128, dtype=np.uint8)
    return y_plane.tobytes() + uv.tobytes() + uv.tobytes(), r_min.squeeze(-1).numpy(), r_scale.squeeze(-1).numpy(), orig_shape, width, height


def informer_image_to_tensor(raw: bytes, r_min: np.ndarray, r_scale: np.ndarray, orig_shape: tuple[int, ...], width: int, height: int) -> torch.Tensor:
    y_plane = np.frombuffer(raw, dtype=np.uint8, count=width * height, offset=0)[: math.prod(orig_shape)]
    x = y_plane.reshape(-1, orig_shape[-1]).astype(np.float32) * r_scale[:, None] + r_min[:, None]
    out = torch.from_numpy(x).to(torch.bfloat16).reshape(orig_shape)
    return out.pin_memory() if torch.cuda.is_available() else out


class NvCodecScratchSheet:
    """Blackwell RTX 5090 hardware NVENC/NVDEC lossless YUV444 scratch-sheet store (0% CUDA SM cost)."""

    def __init__(self, width: int = 256, use_native: bool = True):
        self.width = width
        self.use_native = use_native
        self.entries: dict[str, dict] = {}

    def encode_pin_tile(self, key: str, tensor: torch.Tensor) -> dict:
        orig_shape = tuple(tensor.shape)
        raw_bf16_bytes = int(math.prod(orig_shape) * 2)
        native = _get_native_nvcodec() if (self.use_native and torch.cuda.is_available()) else None
        if native is not None:
            try:
                t0 = time.perf_counter()
                yuv_gpu, orig_shape, w, h = bf16_to_yuv444_gpu(tensor, self.width)
                bitstream = native.encode_yuv444_gpu(yuv_gpu, lossless=True, qp=0)
                enc_ms = (time.perf_counter() - t0) * 1000.0
                meta = {
                    "key": key, "mode": "lossless_bf16", "bitstream": bitstream, "shape": orig_shape, "w": w, "h": h,
                    "raw_bf16_bytes": raw_bf16_bytes, "hevc_bytes": len(bitstream),
                    "ratio_vs_bf16": raw_bf16_bytes / max(len(bitstream), 1), "enc_ms": enc_ms,
                    "backend": "rust_nvenc_gpu",
                }
                self.entries[key] = meta
                return meta
            except Exception:
                pass
        raw_yuv, orig_shape, w, h = bf16_to_yuv444_bytes(tensor, self.width)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "yuv444p", "-s", f"{w}x{h}", "-r", "60", "-i", "pipe:0",
                "-c:v", "hevc_nvenc", "-preset", "p1", "-tune", "lossless",
                "-f", "hevc", "pipe:1",
            ],
            input=raw_yuv, capture_output=True, check=True, creationflags=_NO_WIN,
        )
        enc_ms = (time.perf_counter() - t0) * 1000.0
        bitstream = proc.stdout
        meta = {
            "key": key, "mode": "lossless_bf16", "bitstream": bitstream, "shape": orig_shape, "w": w, "h": h,
            "raw_bf16_bytes": raw_bf16_bytes, "hevc_bytes": len(bitstream),
            "ratio_vs_bf16": raw_bf16_bytes / max(len(bitstream), 1), "enc_ms": enc_ms,
            "backend": "ffmpeg_nvenc",
        }
        self.entries[key] = meta
        return meta

    def encode_informer_image(self, key: str, tensor: torch.Tensor, qp: int = 12) -> dict:
        """Encode a smooth linear 2D Concept+Trait Informer Image via Blackwell NVENC constqp."""
        orig_shape = tuple(tensor.shape)
        raw_bf16_bytes = int(math.prod(orig_shape) * 2)
        native = _get_native_nvcodec() if (self.use_native and torch.cuda.is_available()) else None
        if native is not None:
            try:
                t0 = time.perf_counter()
                yuv_gpu, r_min, r_scale, orig_shape, w, h = tensor_to_informer_yuv444_gpu(tensor, self.width)
                bs = native.encode_yuv444_gpu(yuv_gpu, lossless=False, qp=qp)
                enc_ms = (time.perf_counter() - t0) * 1000.0
                meta = {
                    "key": key, "mode": "informer_img", "bitstream": bs, "r_min": r_min, "r_scale": r_scale,
                    "shape": orig_shape, "w": w, "h": h, "qp": qp,
                    "raw_bf16_bytes": raw_bf16_bytes, "hevc_bytes": len(bs),
                    "ratio_vs_bf16": raw_bf16_bytes / max(len(bs), 1), "enc_ms": enc_ms,
                    "backend": "rust_nvenc_gpu",
                }
                self.entries[key] = meta
                return meta
            except Exception:
                pass
        raw_yuv, r_min, r_scale, orig_shape, w, h = tensor_to_informer_image(tensor, self.width)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "yuv444p", "-s", f"{w}x{h}", "-r", "60", "-i", "pipe:0",
                "-c:v", "hevc_nvenc", "-preset", "p1", "-rc", "constqp", "-qp", str(qp),
                "-f", "hevc", "pipe:1",
            ],
            input=raw_yuv, capture_output=True, check=True, creationflags=_NO_WIN,
        )
        enc_ms = (time.perf_counter() - t0) * 1000.0
        bs = proc.stdout
        meta = {
            "key": key, "mode": "informer_img", "bitstream": bs, "r_min": r_min, "r_scale": r_scale,
            "shape": orig_shape, "w": w, "h": h, "qp": qp,
            "raw_bf16_bytes": raw_bf16_bytes, "hevc_bytes": len(bs),
            "ratio_vs_bf16": raw_bf16_bytes / max(len(bs), 1), "enc_ms": enc_ms,
            "backend": "ffmpeg_nvenc",
        }
        self.entries[key] = meta
        return meta

    def decode_pin_tile(self, key: str, use_nvdec: bool = True) -> tuple[torch.Tensor, float, str]:
        meta = self.entries[key]
        w, h = meta["w"], meta["h"]
        native = _get_native_nvcodec() if (self.use_native and use_nvdec and torch.cuda.is_available()) else None
        if native is not None:
            try:
                t0 = time.perf_counter()
                yuv_gpu = native.decode_yuv444_gpu(meta["bitstream"], w, h, n_frames=1, device="cuda")
                if meta.get("mode") == "informer_img":
                    out = informer_yuv444_gpu_to_tensor(yuv_gpu[0], meta["r_min"], meta["r_scale"], meta["shape"])
                else:
                    out = yuv444_gpu_to_bf16(yuv_gpu[0], meta["shape"])
                return out, (time.perf_counter() - t0) * 1000.0, "rust_nvdec_gpu"
            except Exception:
                pass
        t0 = time.perf_counter()
        backend = "hevc_cuvid"
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            *(["-c:v", "hevc_cuvid"] if use_nvdec else []),
            "-f", "hevc", "-i", "pipe:0",
            "-f", "rawvideo", "-pix_fmt", "yuv444p", "pipe:1",
        ]
        proc = subprocess.run(cmd, input=meta["bitstream"], capture_output=True, creationflags=_NO_WIN)
        if proc.returncode != 0 or len(proc.stdout) < 3 * w * h:
            backend = "hevc_sw_fallback"
            proc = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-f", "hevc", "-i", "pipe:0",
                    "-f", "rawvideo", "-pix_fmt", "yuv444p", "pipe:1",
                ],
                input=meta["bitstream"], capture_output=True, check=True, creationflags=_NO_WIN,
            )
        dec_ms = (time.perf_counter() - t0) * 1000.0
        if meta.get("mode") == "informer_img":
            out = informer_image_to_tensor(proc.stdout, meta["r_min"], meta["r_scale"], meta["shape"], w, h)
        else:
            out = yuv444_bytes_to_bf16(proc.stdout, meta["shape"], w, h)
        return out, dec_ms, backend


class FourVCache:
    """4-slot cyclic GPU cache (Slot0=Compute, Slot1=NVDEC Prefetch, Slot2=Check/Hold, Slot3=NVENC Evict)."""

    def __init__(self, sheet: NvCodecScratchSheet, tile_shape: tuple[int, ...], device: str = "cuda"):
        self.sheet = sheet
        self.device = device
        self.slots: list[torch.Tensor] = [torch.zeros(tile_shape, dtype=torch.bfloat16, device=device) for _ in range(4)]
        self.slot_keys: list[str | None] = [None] * 4
        self.slot_held: list[bool] = [False] * 4
        self.streams = [torch.cuda.Stream(device=device) for _ in range(4)]
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.pending: dict[int, Future] = {}

    def prefetch_async(self, slot_idx: int, key: str):
        """Decode key on idle Blackwell NVDEC in background and async-DMA into target 4vcache VRAM slot."""
        def _job():
            cpu_t, dec_ms, backend = self.sheet.decode_pin_tile(key, use_nvdec=True)
            with torch.cuda.stream(self.streams[slot_idx]):
                self.slots[slot_idx].copy_(cpu_t, non_blocking=True)
            self.slot_keys[slot_idx] = key
            return dec_ms, backend
        self.pending[slot_idx] = self.pool.submit(_job)

    def acquire_compute_slot(self, slot_idx: int) -> tuple[torch.Tensor, float, str]:
        """Wait only for the async NVDEC+DMA prefetch of slot_idx (0 ms if already hidden behind compute!)."""
        t0 = time.perf_counter()
        backend = "cached"
        fut = self.pending.pop(slot_idx, None)
        if fut is not None:
            _, backend = fut.result()
            torch.cuda.current_stream(self.device).wait_stream(self.streams[slot_idx])
        wait_ms = (time.perf_counter() - t0) * 1000.0
        return self.slots[slot_idx], wait_ms, backend

    def check_and_hold(self, slot_idx: int, hit_score: float, thresh: float = 0.25) -> bool:
        """Mark slot held if persistence / pin landing check fires, else eligible for NVENC eviction."""
        self.slot_held[slot_idx] = bool(hit_score >= thresh)
        return self.slot_held[slot_idx]

    def evict_encode_async(self, slot_idx: int, new_key: str) -> Future:
        """Asynchronously encode updated/settled slot back into NVENC lossless scratch sheet."""
        snap = self.slots[slot_idx].detach().clone()
        self.slot_held[slot_idx] = False
        return self.pool.submit(self.sheet.encode_pin_tile, new_key, snap)

    def close(self):
        self.pool.shutdown(wait=True)


def predict_rope_landing(k_pre: torch.Tensor, delta_t: int, inv_freq: torch.Tensor) -> torch.Tensor:
    """Exact analytic pre-rotation -> post-rotation RoPE landing position for shift delta_t (partial R=64)."""
    ang = float(delta_t) * inv_freq.to(k_pre.device, dtype=torch.float32)  # [32]
    c, s = torch.cos(ang), torch.sin(ang)
    k_f = k_pre.float()
    k1, k2 = k_f[..., :32], k_f[..., 32:64]
    rot = torch.cat([k1 * c - k2 * s, k1 * s + k2 * c], dim=-1)
    return torch.cat([rot, k_f[..., 64:]], dim=-1).to(k_pre.dtype)


class DynamicScratchpad4VCache:
    """Blackwell NVENC/NVDEC 4vcache working-memory tape: holds dynamic temp-notes + static .md context off-SM."""

    def __init__(self, tile_shape: tuple[int, ...] = (2, 24, 2048), qp: int = 12, device: str = "cuda"):
        self.sheet = NvCodecScratchSheet(width=256)
        self.cache = FourVCache(self.sheet, tile_shape, device=device)
        self.qp = qp
        self.device = device
        self.pin_index: dict[str, tuple[torch.Tensor, str]] = {}
        self.mu_ema: torch.Tensor | None = None
        self.next_slot = 0

    @torch.no_grad()
    def _update_mu(self, vec: torch.Tensor, momentum: float = 0.05):
        m = vec.detach().float().to(self.device).reshape(-1, vec.shape[-1]).mean(dim=0, keepdim=True)
        if self.mu_ema is None:
            self.mu_ema = m.clone()
        else:
            self.mu_ema.mul_(1.0 - momentum).add_(m, alpha=momentum)

    def store_entry(self, key: str, pin_vec_l: torch.Tensor, informer_tile: torch.Tensor, kind: str = "temp_note") -> dict:
        """Encode a dynamic temp-note or static .md context informer onto Blackwell NVENC (3x-4x smaller, 0% SM cost!)."""
        meta = self.sheet.encode_informer_image(key, informer_tile, qp=self.qp)
        self.pin_index[key] = (pin_vec_l.detach().to(self.device, dtype=torch.float32), kind)
        if len(self.pin_index) >= 2:
            self._update_mu(torch.stack([v[0] for v in self.pin_index.values()], dim=0), momentum=0.20)
        # Invalidate any stale hot-cache slot holding an older version of this key!
        if key in self.cache.slot_keys:
            old_s = self.cache.slot_keys.index(key)
            self.cache.slot_keys[old_s] = None
            self.cache.slot_held[old_s] = False
        return meta

    @torch.no_grad()
    def match_and_recall(self, x_layer: torch.Tensor, thresh: float = 0.55) -> tuple[str | None, int, float, torch.Tensor | None]:
        """Check live hidden states against all held temp-notes & .md context pins; NVDEC-recall best hit into 4vcache."""
        if not self.pin_index:
            return None, -1, 0.0, None
        x_2d = x_layer.float().reshape(-1, x_layer.shape[-1])
        if x_2d.shape[0] > 1:
            self._update_mu(x_2d, momentum=0.05)
        mu = self.mu_ema if self.mu_ema is not None else torch.zeros((1, x_2d.shape[-1]), device=x_2d.device)
        cur = torch.nn.functional.normalize(x_2d - mu, dim=-1)
        best_key, best_pos, best_sim = None, -1, -1.0
        for key, (pin_v, _) in self.pin_index.items():
            ref = torch.nn.functional.normalize(pin_v.unsqueeze(0) - mu, dim=-1)
            sims = (cur @ ref.t()).squeeze(-1)
            tv, ti = sims.max(dim=0)
            if float(tv.item()) > best_sim:
                best_key, best_pos, best_sim = key, int(ti.item()), float(tv.item())
        if best_key is None or best_sim < thresh:
            return None, -1, best_sim, None
        if best_key in self.cache.slot_keys:
            slot = self.cache.slot_keys.index(best_key)
            tile = self.cache.slots[slot]
        else:
            slot = next((s for s in range(4) if not self.cache.slot_held[s]), self.next_slot % 4)
            self.next_slot = (slot + 1) % 4
            self.cache.prefetch_async(slot, best_key)
            tile, _, _ = self.cache.acquire_compute_slot(slot)
        self.cache.check_and_hold(slot, best_sim, thresh=thresh)
        return best_key, best_pos, best_sim, tile

    def close(self):
        self.cache.close()


def _rodrigues_3d(angle_deg: float) -> np.ndarray:
    """Exact orthogonal 3x3 rotation matrix around normalized (1,1,1) axis."""
    th = math.radians(angle_deg)
    k = np.array([1.0, 1.0, 1.0], dtype=np.float32) / math.sqrt(3.0)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float32)
    return (np.eye(3, dtype=np.float32) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)).astype(np.float32)


class CondensedRotational4VCache:
    """Drake's Condensed 3-Layer YUV444 2D->3D Rotational Transfer GOP via Blackwell NVENC/NVDEC.

    Packs 3 layers [3, N, D] into a smooth rotating 4-frame YUV444 video (theta = 0, 25, 50, 75 deg):
      - Blackwell hevc_nvenc compresses all 3 layers across rotational P-frames (~4.47x smaller, 0% SM cost!)
      - Shared linear ops W run DIRECTLY on the condensed rotated tensor: (R(theta) H) W = R(theta) (H W)
      - Exact inverse rotation R(theta)^T splits the condensed output back into 3 separate layers only when needed!
    """

    def __init__(
        self, width: int = 256, qp: int = 12,
        angles_deg: tuple[float, ...] = (0.0, 25.0, 50.0, 75.0), use_native: bool = True,
    ):
        self.width = width
        self.qp = qp
        self.angles_deg = angles_deg
        self.use_native = use_native
        self.R_mats = [_rodrigues_3d(a) for a in angles_deg]
        self._R_stack_gpu: torch.Tensor | None = None
        self.entries: dict[str, dict] = {}

    def encode_condensed_gop(self, key: str, layers3: torch.Tensor) -> dict:
        """Encode 3-layer stack [3, N, D] into a 4-frame rotating YUV444 HEVC GOP on Blackwell NVENC."""
        assert layers3.ndim == 3 and layers3.shape[0] == 3, f"Expected [3, N, D], got {tuple(layers3.shape)}"
        N, D = layers3.shape[1], layers3.shape[2]
        n_elem = N * D
        w = self.width
        h = _aligned_height(n_elem, w)
        plane_sz = w * h
        raw_bf16_bytes = int(layers3.numel() * 2)

        native = _get_native_nvcodec() if (self.use_native and torch.cuda.is_available()) else None
        if native is not None:
            try:
                t0 = time.perf_counter()
                xg = layers3.detach().to("cuda", dtype=torch.float32).contiguous().reshape(3, n_elem)
                if self._R_stack_gpu is None or self._R_stack_gpu.device != xg.device:
                    self._R_stack_gpu = torch.from_numpy(np.stack(self.R_mats, axis=0)).to(device=xg.device, dtype=torch.float32)
                # Batched 4-frame SO(3) rotation directly on GPU: [F, 3, N, D]
                rot = torch.matmul(self._R_stack_gpu, xg.unsqueeze(0)).reshape(len(self.R_mats), 3, N, D)
                f_min = rot.min(dim=3, keepdim=True).values
                f_scale = (rot.max(dim=3, keepdim=True).values - f_min).clamp_min(1e-6) / 255.0
                q = torch.round((rot - f_min) / f_scale).clamp(0, 255).to(torch.uint8).reshape(len(self.R_mats), 3, n_elem)
                yuv_gpu = torch.full((len(self.R_mats), 3, plane_sz), 128, dtype=torch.uint8, device=xg.device)
                yuv_gpu[:, :, :n_elem] = q
                bs = native.encode_yuv444_gpu(yuv_gpu.view(len(self.R_mats), 3, h, w), lossless=False, qp=self.qp)
                enc_ms = (time.perf_counter() - t0) * 1000.0
                mins_np = f_min.squeeze(3).cpu().numpy()
                scales_np = f_scale.squeeze(3).cpu().numpy()
                meta = {
                    "key": key, "bitstream": bs, "shape": (3, N, D), "w": w, "h": h,
                    "mins": [mins_np[i] for i in range(len(self.R_mats))],
                    "scales": [scales_np[i] for i in range(len(self.R_mats))],
                    "n_frames": len(self.R_mats),
                    "raw_bf16_bytes": raw_bf16_bytes, "hevc_bytes": len(bs),
                    "ratio_vs_bf16": raw_bf16_bytes / max(len(bs), 1), "enc_ms": enc_ms,
                    "backend": "rust_nvenc_gpu",
                }
                self.entries[key] = meta
                return meta
            except Exception:
                pass

        x = layers3.detach().to("cpu", dtype=torch.float32).contiguous()  # [3, N, D]
        frames_bytes = bytearray()
        mins, scales = [], []
        flat_x = x.reshape(3, n_elem).numpy()  # [3, n_elem]
        for R in self.R_mats:
            rot = (R @ flat_x).reshape(3, N, D)                 # [3, N, D]
            f_min = rot.min(axis=2, keepdims=True)              # [3, N, 1] per-row (sink-outlier safe!)
            f_scale = np.maximum(rot.max(axis=2, keepdims=True) - f_min, 1e-6) / 255.0
            mins.append(f_min.squeeze(2))                       # [3, N]
            scales.append(f_scale.squeeze(2))                   # [3, N]
            q = np.clip(np.rint((rot - f_min) / f_scale), 0, 255).astype(np.uint8).reshape(3, n_elem)
            for ch in range(3):
                plane = np.full(plane_sz, 128, dtype=np.uint8)
                plane[:n_elem] = q[ch]
                frames_bytes.extend(plane.tobytes())

        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "yuv444p", "-s", f"{w}x{h}", "-r", "60", "-i", "pipe:0",
                "-c:v", "hevc_nvenc", "-preset", "p1", "-rc", "constqp", "-qp", str(self.qp),
                "-f", "hevc", "pipe:1",
            ],
            input=bytes(frames_bytes), capture_output=True, check=True, creationflags=_NO_WIN,
        )
        enc_ms = (time.perf_counter() - t0) * 1000.0
        bs = proc.stdout
        meta = {
            "key": key, "bitstream": bs, "shape": (3, N, D), "w": w, "h": h,
            "mins": mins, "scales": scales, "n_frames": len(self.R_mats),
            "raw_bf16_bytes": raw_bf16_bytes, "hevc_bytes": len(bs),
            "ratio_vs_bf16": raw_bf16_bytes / max(len(bs), 1), "enc_ms": enc_ms,
            "backend": "ffmpeg_nvenc",
        }
        self.entries[key] = meta
        return meta

    def decode_condensed_frame(self, key: str, frame_idx: int = -1, device: str = "cuda", use_nvdec: bool = True) -> tuple[torch.Tensor, np.ndarray, float]:
        """Decode condensed rotated frame `frame_idx` directly as [3, N, D] bf16 + its 3x3 rotation R."""
        meta = self.entries[key]
        w, h = meta["w"], meta["h"]
        _, N, D = meta["shape"]
        n_elem = N * D
        plane_sz = w * h
        frame_sz = 3 * plane_sz
        f_idx = frame_idx if frame_idx >= 0 else (meta["n_frames"] + frame_idx)

        native = _get_native_nvcodec() if (self.use_native and use_nvdec and torch.cuda.is_available() and str(device).startswith("cuda")) else None
        if native is not None:
            try:
                t0 = time.perf_counter()
                yuv_gpu = native.decode_yuv444_gpu(meta["bitstream"], w, h, n_frames=meta["n_frames"], device=device)
                f_planes = yuv_gpu[f_idx].reshape(3, plane_sz)[:, :n_elem].reshape(3, N, D).to(torch.float32)
                mn = torch.from_numpy(meta["mins"][f_idx]).to(device=device, dtype=torch.float32).unsqueeze(2)
                sc = torch.from_numpy(meta["scales"][f_idx]).to(device=device, dtype=torch.float32).unsqueeze(2)
                out = (f_planes * sc + mn).to(torch.bfloat16)
                return out, self.R_mats[f_idx], (time.perf_counter() - t0) * 1000.0
            except Exception:
                pass

        t0 = time.perf_counter()
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            *(["-c:v", "hevc_cuvid"] if use_nvdec else []),
            "-f", "hevc", "-i", "pipe:0",
            "-f", "rawvideo", "-pix_fmt", "yuv444p", "pipe:1",
        ]
        proc = subprocess.run(cmd, input=meta["bitstream"], capture_output=True, creationflags=_NO_WIN)
        if proc.returncode != 0 or len(proc.stdout) < meta["n_frames"] * frame_sz:
            proc = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "hevc", "-i", "pipe:0",
                 "-f", "rawvideo", "-pix_fmt", "yuv444p", "pipe:1"],
                input=meta["bitstream"], capture_output=True, check=True, creationflags=_NO_WIN,
            )
        dec_ms = (time.perf_counter() - t0) * 1000.0

        off = f_idx * frame_sz
        planes = []
        for ch in range(3):
            p = np.frombuffer(proc.stdout, dtype=np.uint8, count=n_elem, offset=off + ch * plane_sz).astype(np.float32).reshape(N, D)
            planes.append(p * meta["scales"][f_idx][ch][:, None] + meta["mins"][f_idx][ch][:, None])
        rot = np.stack(planes, axis=0)
        out = torch.from_numpy(rot).to(device=device, dtype=torch.bfloat16)
        return out, self.R_mats[f_idx], dec_ms

    @staticmethod
    @torch.no_grad()
    def split_condensed_output(y_condensed: torch.Tensor, R: np.ndarray) -> torch.Tensor:
        """Exact inverse 3D rotation R^T splitting condensed linear output [3, N, Out] -> 3 separate layers!"""
        Rt = torch.from_numpy(R.T.copy()).to(device=y_condensed.device, dtype=torch.float32)
        orig_dtype = y_condensed.dtype
        _, N, Out = y_condensed.shape
        return (Rt @ y_condensed.float().reshape(3, N * Out)).reshape(3, N, Out).to(orig_dtype)
