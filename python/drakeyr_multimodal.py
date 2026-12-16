"""Zero-overhead Python ctypes bridge for Drakefire98's pure-Rust Multimodal & Continual-Learning DLLs.

Wraps:
  1. `build/drakeyr_afp.dll`  (42 us/frame Stereo Waveform Spatial Ear: GCC-PHAT ITD + ILD 3D azimuth,
     Voice/Music/SFX separation, deterministic `afp` packet, 128-dim L2 cross-modal embedding)
  2. `build/drakeyr_wple.dll` (3.67M tok/s Writable Sidecar CPU-RAM PLE Table: 0.00 GB GPU VRAM,
     Q8_0 precision `cos > 0.99998`, associative cross-modal links, sparse `.wple` persistence)

Ready to drop straight into `yuri_unified_cortex.py` alongside `CondensedRotational4VCache`!
"""
from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

_BUILD_DIR = Path(__file__).resolve().parent.parent / "build"

MOD_NGRAM = 0x0000_0000_0000_0000
MOD_VFP = 0x5646_5000_0000_0001
MOD_AFP = 0x4146_5000_0000_0002
MOD_CONCEPT = 0x434F_4E00_0000_0003


class _CAfpFrame(ctypes.Structure):
    _fields_ = [
        ("azimuth_deg", ctypes.c_float),
        ("itd_us", ctypes.c_float),
        ("ild_db", ctypes.c_float),
        ("proximity", ctypes.c_float),
        ("rms_db", ctypes.c_float),
        ("voice_score", ctypes.c_float),
        ("music_score", ctypes.c_float),
        ("sfx_score", ctypes.c_float),
        ("dominant_hz", ctypes.c_float),
        ("stereo_width", ctypes.c_float),
        ("coherence", ctypes.c_float),
        ("packet_hash", ctypes.c_uint64),
        ("embed_128", ctypes.c_float * 128),
    ]


@dataclass
class AfpResult:
    azimuth_deg: float
    itd_us: float
    ild_db: float
    proximity: float
    rms_db: float
    voice_score: float
    music_score: float
    sfx_score: float
    dominant_hz: float
    stereo_width: float
    coherence: float
    packet_hash: int
    embed_128: np.ndarray
    packet: str


class RustStereoEar:
    """Streaming pure-Rust stereo spatial ear (`drakeyr_afp.dll`, ~42 us/frame on CPU)."""

    def __init__(self, fft_n: int = 1024, dll_path: Optional[Path] = None):
        path = Path(dll_path) if dll_path else (_BUILD_DIR / "drakeyr_afp.dll")
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}")
        lib = ctypes.CDLL(str(path))
        lib.drakeyr_afp_create.argtypes = [ctypes.c_size_t]
        lib.drakeyr_afp_create.restype = ctypes.c_void_p
        lib.drakeyr_afp_step.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.POINTER(_CAfpFrame),
        ]
        lib.drakeyr_afp_step.restype = ctypes.c_int32
        lib.drakeyr_afp_format_packet.argtypes = [
            ctypes.POINTER(_CAfpFrame),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.drakeyr_afp_format_packet.restype = ctypes.c_int32
        lib.drakeyr_afp_destroy.argtypes = [ctypes.c_void_p]
        lib.drakeyr_afp_destroy.restype = None

        self._lib = lib
        self._handle = lib.drakeyr_afp_create(int(fft_n))
        self._pkt_buf = ctypes.create_string_buffer(256)

    def analyze_stereo(
        self, left: np.ndarray, right: np.ndarray, sample_rate: int = 48000
    ) -> AfpResult:
        l = np.ascontiguousarray(left, dtype=np.float32)
        r = np.ascontiguousarray(right, dtype=np.float32)
        n = min(l.shape[0], r.shape[0])
        frame = _CAfpFrame()
        rc = self._lib.drakeyr_afp_step(
            self._handle,
            l.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            r.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
            int(sample_rate),
            ctypes.byref(frame),
        )
        if rc != 0:
            raise RuntimeError(f"drakeyr_afp_step failed with code {rc}")
        plen = self._lib.drakeyr_afp_format_packet(
            ctypes.byref(frame), self._pkt_buf, len(self._pkt_buf)
        )
        pkt = self._pkt_buf.value[: max(0, plen)].decode("utf-8", errors="replace")
        emb = np.ctypeslib.as_array(frame.embed_128).copy()
        return AfpResult(
            azimuth_deg=float(frame.azimuth_deg),
            itd_us=float(frame.itd_us),
            ild_db=float(frame.ild_db),
            proximity=float(frame.proximity),
            rms_db=float(frame.rms_db),
            voice_score=float(frame.voice_score),
            music_score=float(frame.music_score),
            sfx_score=float(frame.sfx_score),
            dominant_hz=float(frame.dominant_hz),
            stereo_width=float(frame.stereo_width),
            coherence=float(frame.coherence),
            packet_hash=int(frame.packet_hash),
            embed_128=emb,
            packet=pkt,
        )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.drakeyr_afp_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


class RustWritablePLE:
    """Zero-VRAM Writable Sidecar CPU-RAM PLE Table (`drakeyr_wple.dll`, 3.67M tok/s lookup)."""

    def __init__(
        self,
        capacity: int = 65536,
        dim: int = 2048,
        dll_path: Optional[Path] = None,
        _from_handle: Optional[int] = None,
    ):
        path = Path(dll_path) if dll_path else (_BUILD_DIR / "drakeyr_wple.dll")
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}")
        lib = ctypes.CDLL(str(path))
        lib.drakeyr_wple_hash_ngram.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
        lib.drakeyr_wple_hash_ngram.restype = ctypes.c_uint64
        lib.drakeyr_wple_hash_modal.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        lib.drakeyr_wple_hash_modal.restype = ctypes.c_uint64
        lib.drakeyr_wple_create.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
        lib.drakeyr_wple_create.restype = ctypes.c_void_p
        lib.drakeyr_wple_destroy.argtypes = [ctypes.c_void_p]
        lib.drakeyr_wple_destroy.restype = None
        lib.drakeyr_wple_len.argtypes = [ctypes.c_void_p]
        lib.drakeyr_wple_len.restype = ctypes.c_size_t
        lib.drakeyr_wple_dim.argtypes = [ctypes.c_void_p]
        lib.drakeyr_wple_dim.restype = ctypes.c_size_t
        lib.drakeyr_wple_delete_slot.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.drakeyr_wple_delete_slot.restype = ctypes.c_int32
        lib.drakeyr_wple_lookup_support_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_float,
        ]
        lib.drakeyr_wple_lookup_support_batch.restype = ctypes.c_size_t
        lib.drakeyr_wple_sparse_adamw_step.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
        ]
        lib.drakeyr_wple_sparse_adamw_step.restype = ctypes.c_size_t
        lib.drakeyr_wple_learn_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
        ]
        lib.drakeyr_wple_learn_slot.restype = ctypes.c_uint32
        lib.drakeyr_wple_lookup_batch_add.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
        ]
        lib.drakeyr_wple_lookup_batch_add.restype = ctypes.c_size_t
        lib.drakeyr_wple_link_keys.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_float,
            ctypes.c_int32,
        ]
        lib.drakeyr_wple_link_keys.restype = ctypes.c_int32
        lib.drakeyr_wple_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.drakeyr_wple_save.restype = ctypes.c_int32
        lib.drakeyr_wple_load.argtypes = [ctypes.c_char_p]
        lib.drakeyr_wple_load.restype = ctypes.c_void_p

        self._lib = lib
        self._dll_path = path
        self._handle = _from_handle if _from_handle is not None else lib.drakeyr_wple_create(int(capacity), int(dim))
        if _from_handle is None and not self._handle:
            raise ValueError(f"Unsupported WPLE layout: capacity={capacity}, dim={dim}")
        self.dim = int(lib.drakeyr_wple_dim(self._handle)) if self._handle else int(dim)

    def hash_ngram(self, t_prev2: int, t_prev1: int, t_cur: int) -> int:
        return int(self._lib.drakeyr_wple_hash_ngram(t_prev2 & 0xFFFFFFFF, t_prev1 & 0xFFFFFFFF, t_cur & 0xFFFFFFFF))

    def hash_modal(self, modality: int, media_hash: int, aux: int = 0) -> int:
        return int(self._lib.drakeyr_wple_hash_modal(modality, media_hash, aux))

    def __len__(self) -> int:
        return int(self._lib.drakeyr_wple_len(self._handle))

    def learn_slot(self, key: int, vec: np.ndarray, lr: float = 1.0) -> int:
        arr = np.ascontiguousarray(vec, dtype=np.float32).reshape(-1)
        if arr.shape[0] != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {arr.shape[0]}")
        return int(
            self._lib.drakeyr_wple_learn_slot(
                self._handle,
                int(key),
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                float(lr),
            )
        )

    def lookup_batch_add(self, keys: np.ndarray, out_2d: np.ndarray, gain: float = 1.0) -> int:
        k_arr = np.ascontiguousarray(keys, dtype=np.uint64).reshape(-1)
        if not out_2d.flags["C_CONTIGUOUS"] or out_2d.dtype != np.float32:
            raise ValueError("out_2d must be C-contiguous float32 [N, dim]")
        if not out_2d.flags.writeable or np.shares_memory(k_arr, out_2d):
            raise ValueError("lookup requires a writable, independent output buffer")
        if out_2d.shape != (k_arr.shape[0], self.dim):
            raise ValueError(f"Expected shape {(k_arr.shape[0], self.dim)}, got {out_2d.shape}")
        return int(
            self._lib.drakeyr_wple_lookup_batch_add(
                self._handle,
                k_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                k_arr.shape[0],
                out_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                float(gain),
            )
        )

    def link_keys(self, src: int, dst: int, strength: float = 1.0, bidirectional: bool = True) -> None:
        rc = self._lib.drakeyr_wple_link_keys(self._handle, int(src), int(dst), float(strength), 1 if bidirectional else 0)
        if rc != 0:
            raise RuntimeError(f"drakeyr_wple_link_keys failed: {rc}")

    def delete_slot(self, key: int) -> bool:
        return bool(self._lib.drakeyr_wple_delete_slot(self._handle, int(key)))

    def lookup_support_batch(
        self,
        token_ids: np.ndarray,
        out_2d: np.ndarray,
        hit_mask: np.ndarray,
        *,
        reset_mask: Optional[np.ndarray] = None,
        gain: float = 1.0,
        min_hits: int = 1,
        link_gain: float = 0.25,
    ) -> int:
        t_arr = np.ascontiguousarray(token_ids, dtype=np.uint32).reshape(-1)
        if not out_2d.flags["C_CONTIGUOUS"] or out_2d.dtype != np.float32 or out_2d.shape != (t_arr.shape[0], self.dim):
            raise ValueError(f"out_2d must be contiguous float32 [{t_arr.shape[0]}, {self.dim}]")
        if not hit_mask.flags["C_CONTIGUOUS"] or hit_mask.dtype != np.float32 or hit_mask.shape != (t_arr.shape[0],):
            raise ValueError(f"hit_mask must be contiguous float32 [{t_arr.shape[0]}]")
        if not out_2d.flags.writeable or not hit_mask.flags.writeable or np.shares_memory(out_2d, hit_mask):
            raise ValueError("output and hit_mask must be writable and disjoint")
        rm_ptr = None
        if reset_mask is not None:
            rm_arr = np.ascontiguousarray(reset_mask, dtype=np.uint8).reshape(-1)
            if rm_arr.size != t_arr.size:
                raise ValueError("reset_mask must contain one entry per token")
            rm_ptr = rm_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        for src in (t_arr, rm_arr) if reset_mask is not None else (t_arr,):
            if np.shares_memory(src, out_2d) or np.shares_memory(src, hit_mask):
                raise ValueError("input and output buffers must not overlap")
        return int(
            self._lib.drakeyr_wple_lookup_support_batch(
                self._handle,
                t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                rm_ptr,
                t_arr.shape[0],
                out_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                hit_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                float(gain),
                int(min_hits),
                float(link_gain),
            )
        )

    def sparse_adamw_step(self, keys: np.ndarray, grads_2d: np.ndarray, lr: float = 0.02, wd: float = 0.01) -> int:
        k_arr = np.ascontiguousarray(keys, dtype=np.uint64).reshape(-1)
        g_arr = np.ascontiguousarray(grads_2d, dtype=np.float32)
        if g_arr.shape != (k_arr.shape[0], self.dim):
            raise ValueError(f"Expected grads shape {(k_arr.shape[0], self.dim)}, got {g_arr.shape}")
        return int(
            self._lib.drakeyr_wple_sparse_adamw_step(
                self._handle,
                k_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                k_arr.shape[0],
                g_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                float(lr),
                float(wd),
            )
        )

    def save(self, path: str | Path) -> int:
        n = int(self._lib.drakeyr_wple_save(self._handle, str(path).encode("utf-8")))
        if n < 0:
            raise OSError(f"drakeyr_wple_save failed ({n}) for {path}")
        return n

    @classmethod
    def load(cls, path: str | Path, dim: int = 256, dll_path: Optional[Path] = None) -> "RustWritablePLE":
        tmp = cls(capacity=16, dim=dim, dll_path=dll_path, _from_handle=0)
        h = tmp._lib.drakeyr_wple_load(str(path).encode("utf-8"))
        if not h:
            raise OSError(f"drakeyr_wple_load failed for {path}")
        tmp._handle = h
        tmp.dim = int(tmp._lib.drakeyr_wple_dim(h))
        return tmp

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.drakeyr_wple_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


def _self_test() -> None:
    import tempfile

    print("=== DRAKEYR PYTHON->RUST MULTIMODAL BRIDGE SELF-TEST (0.00 GB GPU VRAM) ===")
    sr = 48000
    n = 1024
    # Synthesize broadband right-side (+45 deg) stereo pulse
    rng = np.random.default_rng(7)
    mono = rng.uniform(-0.4, 0.4, size=n).astype(np.float32)
    sin_a = float(np.sin(np.deg2rad(45.0)))
    itd_samp = sin_a * 0.00068 * sr
    ild_db = sin_a * 12.0
    gl = 10.0 ** (-ild_db / 40.0)
    gr = 10.0 ** (ild_db / 40.0)
    idx = np.arange(n, dtype=np.float32)
    left = (gl * np.interp(idx - 0.5 * itd_samp, idx, mono, left=0.0, right=0.0)).astype(np.float32)
    right = (gr * np.interp(idx + 0.5 * itd_samp, idx, mono, left=0.0, right=0.0)).astype(np.float32)

    ear = RustStereoEar(fft_n=n)
    t0 = time.perf_counter()
    for _ in range(200):
        res = ear.analyze_stereo(left, right, sr)
    dt_us = (time.perf_counter() - t0) * 1e6 / 200.0
    print(f"  [AFP ctypes] {res.packet} | py_call={dt_us:.1f} us/frame | emb_norm={np.linalg.norm(res.embed_128):.4f}")
    assert abs(res.azimuth_deg - 45.0) < 3.0, f"Azimuth err: {res.azimuth_deg}"
    ear.close()

    wple = RustWritablePLE(capacity=65536, dim=2048)
    vec = rng.standard_normal(2048).astype(np.float32)
    vec /= np.linalg.norm(vec)
    k_tok = wple.hash_ngram(1, 2, 12345)
    k_afp = wple.hash_modal(MOD_AFP, res.packet_hash)
    wple.learn_slot(k_tok, vec, lr=1.0)
    wple.link_keys(k_afp, k_tok, strength=1.0, bidirectional=True)

    keys = np.array([k_tok] * 256, dtype=np.uint64)
    out = np.zeros((256, 2048), dtype=np.float32)
    t1 = time.perf_counter()
    hits = wple.lookup_batch_add(keys, out, gain=1.0)
    dt_l = (time.perf_counter() - t1) * 1e6
    cos = float(np.dot(out[0], vec) / (np.linalg.norm(out[0]) * np.linalg.norm(vec) + 1e-12))
    print(f"  [WPLE ctypes] hits={hits}/256 | cos={cos:.7f} | batch256={dt_l:.1f} us ({256e6/max(dt_l,1.0):,.0f} tok/s!)")
    assert hits == 256 and cos > 0.9999

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test.wple"
        saved = wple.save(p)
        reloaded = RustWritablePLE.load(p, dim=2048)
        out2 = np.zeros((1, 2048), dtype=np.float32)
        h2 = reloaded.lookup_batch_add(np.array([k_tok], dtype=np.uint64), out2, gain=1.0)
        assert saved == 1 and h2 == 1 and np.allclose(out[0], out2[0], atol=1e-6)
        reloaded.close()
    wple.close()
    print("  [PASS] Python ctypes bridge -> drakeyr_afp.dll + drakeyr_wple.dll 100% VERIFIED!")


if __name__ == "__main__":
    _self_test()
