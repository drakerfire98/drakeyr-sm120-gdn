"""Standalone PyTorch autograd wrapper for the Blackwell sm_120 Gated DeltaNet (GDN) CUDA kernel."""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
import torch

_LIB = None


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib_name = "drakeyr_sm120.dll" if sys.platform == "win32" else "libdrakeyr_sm120.so"
    candidates = [
        Path(os.environ.get("DRAKEYR_SM120_LIB", "")) if os.environ.get("DRAKEYR_SM120_LIB") else None,
        Path(__file__).resolve().parent.parent / "build" / lib_name,
        Path(__file__).resolve().parent / lib_name,
    ]
    for p in candidates:
        if p and p.is_file():
            lib = ctypes.CDLL(str(p))
            vp = ctypes.c_void_p
            lib.drakeyr_gdn_fwd_f32.argtypes = [vp] * 9 + [ctypes.c_int] * 4 + [vp]
            lib.drakeyr_gdn_bwd_f32.argtypes = [vp] * 13 + [ctypes.c_int] * 3 + [vp]
            lib.drakeyr_ulp_mask_bf16.argtypes = [vp, vp, ctypes.c_float, ctypes.c_int64, vp]
            _LIB = lib
            return lib
    raise FileNotFoundError(
        f"Could not find {lib_name}. Build it with build.ps1 / make or set DRAKEYR_SM120_LIB."
    )


class Sm120GDNFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor):
        assert q.is_cuda and k.is_cuda and v.is_cuda, "Inputs must be CUDA tensors"
        assert q.shape[-1] == 128 and k.shape[-1] == 128 and v.shape[-1] == 128, "v1 kernel targets D_HEAD == 128"
        lib = _load_lib()
        q, k, v = q.contiguous().float(), k.contiguous().float(), v.contiguous().float()
        g, beta = g.contiguous().float(), beta.contiguous().float()
        B, T, H, D = q.shape
        need_bwd = int(any(x.requires_grad for x in (q, k, v, g, beta)))
        n_ckpt = (T + 15) // 16
        y = torch.empty_like(q)
        r = torch.empty_like(q) if need_bwd else torch.empty(1, device=q.device)
        delta = torch.empty_like(q) if need_bwd else torch.empty(1, device=q.device)
        s_ckpt = (
            torch.empty((B * H, n_ckpt, D, D), device=q.device, dtype=torch.float32)
            if need_bwd
            else torch.empty(1, device=q.device)
        )
        st = torch.cuda.current_stream(q.device).cuda_stream
        err = lib.drakeyr_gdn_fwd_f32(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(), beta.data_ptr(),
            y.data_ptr(), r.data_ptr(), delta.data_ptr(), s_ckpt.data_ptr(), B, T, H, need_bwd, st,
        )
        if err != 0:
            raise RuntimeError(f"drakeyr_gdn_fwd_f32 CUDA error {err}")
        if need_bwd:
            ctx.save_for_backward(q, k, g, beta, r, delta, s_ckpt)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        lib = _load_lib()
        q, k, g, beta, r, delta, s_ckpt = ctx.saved_tensors
        dy = dy.contiguous().float()
        B, T, H, _ = q.shape
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(q)
        dg, db = torch.empty_like(g), torch.empty_like(beta)
        st = torch.cuda.current_stream(q.device).cuda_stream
        err = lib.drakeyr_gdn_bwd_f32(
            q.data_ptr(), k.data_ptr(), g.data_ptr(), beta.data_ptr(),
            r.data_ptr(), delta.data_ptr(), s_ckpt.data_ptr(), dy.data_ptr(),
            dq.data_ptr(), dk.data_ptr(), dv.data_ptr(), dg.data_ptr(), db.data_ptr(), B, T, H, st,
        )
        if err != 0:
            raise RuntimeError(f"drakeyr_gdn_bwd_f32 CUDA error {err}")
        return dq, dk, dv, dg, db


def gdn_sm120(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Drop-in exact Gated DeltaNet (D=128) forward + backward on Blackwell sm_120 (and sm_80+)."""
    return Sm120GDNFunction.apply(q, k, v, g, beta)


@torch.no_grad()
def ulp_mask_bf16_(w0_bf16: torch.Tensor, dw_f32: torch.Tensor, ulp_thresh: float = 0.55) -> torch.Tensor:
    """In-place bit-exact BF16 ULP dead-zone mask on FP32 update tensor `dw_f32`."""
    assert w0_bf16.dtype == torch.bfloat16 and dw_f32.dtype == torch.float32
    lib = _load_lib()
    st = torch.cuda.current_stream(w0_bf16.device).cuda_stream
    err = lib.drakeyr_ulp_mask_bf16(w0_bf16.data_ptr(), dw_f32.data_ptr(), ctypes.c_float(ulp_thresh), dw_f32.numel(), st)
    if err != 0:
        raise RuntimeError(f"drakeyr_ulp_mask_bf16 CUDA error {err}")
    return dw_f32
