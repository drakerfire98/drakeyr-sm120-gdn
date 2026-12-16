"""Kernel v2A: Zero-Loss Chunked WY (C=64) Blackwell Tensor-Core Gated DeltaNet with BF16/GQA & s_init/s_final."""
from __future__ import annotations

import ctypes
import math
import os
import sys
from pathlib import Path
import torch

_LIB_V2 = None
C_CHUNK = 64


def _load_v2() -> ctypes.CDLL:
    global _LIB_V2
    if _LIB_V2 is not None:
        return _LIB_V2
    lib_name = "drakeyr_sm120_v2.dll" if sys.platform == "win32" else "libdrakeyr_sm120_v2.so"
    candidates = [
        Path(os.environ.get("DRAKEYR_SM120_V2_LIB", "")) if os.environ.get("DRAKEYR_SM120_V2_LIB") else None,
        Path(__file__).resolve().parent.parent / "build" / lib_name,
        Path(__file__).resolve().parent / lib_name,
    ]
    for p in candidates:
        if p and p.is_file():
            lib = ctypes.CDLL(str(p))
            vp, ci, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
            lib.drakeyr_v2_wy_prep.argtypes = [vp] * 16 + [ci] * 8 + [vp]
            lib.drakeyr_v2_tril_inv.argtypes = [vp] * 7 + [ci] * 4 + [cf, vp]
            lib.drakeyr_v2_unpack_fwd.argtypes = [vp, vp] + [ci] * 6 + [vp]
            lib.drakeyr_v2_pack_dy.argtypes = [vp, vp] + [ci] * 6 + [vp]
            lib.drakeyr_v2_bwd_reduce.argtypes = [vp] * 16 + [ci] * 4 + [cf, vp]
            lib.drakeyr_v2_scatter_bwd.argtypes = [vp] * 6 + [ci] * 8 + [vp]
            lib.drakeyr_v2_norm_silu_gate_fwd.argtypes = [vp] * 5 + [ci, cf, vp]
            lib.drakeyr_v2_norm_silu_gate_bwd.argtypes = [vp] * 8 + [ci, vp]
            c64 = ctypes.c_int64
            if hasattr(lib, "drakeyr_v2_online_ce_inplace_bf16"):
                lib.drakeyr_v2_online_ce_inplace_bf16.argtypes = [vp, vp, vp, ci, ci, cf, vp]
            if hasattr(lib, "drakeyr_v2_rmsnorm_fwd"):
                lib.drakeyr_v2_rmsnorm_fwd.argtypes = [vp] * 4 + [ci, ci, cf, vp]
                lib.drakeyr_v2_rmsnorm_bwd.argtypes = [vp] * 6 + [ci, ci, vp]
            if hasattr(lib, "drakeyr_v2_swiglu_fwd"):
                lib.drakeyr_v2_swiglu_fwd.argtypes = [vp, vp, vp, c64, vp]
                lib.drakeyr_v2_swiglu_bwd.argtypes = [vp] * 5 + [c64, vp]
            if hasattr(lib, "drakeyr_v2_conv4_silu_l2norm_fwd"):
                lib.drakeyr_v2_conv4_silu_l2norm_fwd.argtypes = [vp] * 7 + [ci] * 4 + [cf, vp]
                lib.drakeyr_v2_conv4_silu_l2norm_bwd.argtypes = [vp] * 10 + [ci] * 4 + [vp]
            if hasattr(lib, "drakeyr_v2_quant_fp8_e4m3"):
                lib.drakeyr_v2_quant_fp8_e4m3.argtypes = [vp, vp, vp, c64, vp]
            if hasattr(lib, "drakeyr_v2_quant_fp8_dual_t"):
                lib.drakeyr_v2_quant_fp8_dual_t.argtypes = [vp, vp, vp, vp, ci, ci, vp]
            if hasattr(lib, "drakeyr_v2_quant_nvfp4"):
                lib.drakeyr_v2_quant_nvfp4.argtypes = [vp, vp, vp, vp, ci, ci, ctypes.c_uint32, vp]
                lib.drakeyr_v2_quant_nvfp4_t.argtypes = [vp, vp, vp, vp, ci, ci, ctypes.c_uint32, vp]
            if hasattr(lib, "drakeyr_v2_trig_cone_sparse_attn"):
                lib.drakeyr_v2_trig_cone_sparse_attn.argtypes = [vp] * 7 + [ci] * 6 + [vp]
            if hasattr(lib, "drakeyr_v2_adamw_bf16_state"):
                lib.drakeyr_v2_adamw_bf16_state.argtypes = [vp] * 5 + [c64] + [cf] * 8 + [ctypes.c_uint32, vp]
            if hasattr(lib, "drakeyr_v2_adamw_bitsplit_8bit"):
                lib.drakeyr_v2_adamw_bitsplit_8bit.argtypes = [vp] * 7 + [c64] + [cf] * 8 + [vp]
            if hasattr(lib, "drakeyr_v2_region_sparse_ffn_fwd"):
                lib.drakeyr_v2_region_sparse_ffn_fwd.argtypes = [vp] * 6 + [ci, ci, vp]
            if hasattr(lib, "drakeyr_v2_region_sparse_ffn_b6_fwd"):
                lib.drakeyr_v2_region_sparse_ffn_b6_fwd.argtypes = [vp] * 7 + [ci, ci, ci, vp]
            if hasattr(lib, "drakeyr_v2_wy_prep_bf16"):
                lib.drakeyr_v2_wy_prep_bf16.argtypes = [vp] * 16 + [ci] * 7 + [vp]
                lib.drakeyr_v2_tril_inv_bf16.argtypes = [vp] * 7 + [ci] * 4 + [cf, vp]
                lib.drakeyr_v2_unpack_fwd_bf16.argtypes = [vp, vp] + [ci] * 5 + [vp]
                lib.drakeyr_v2_pack_dy_bf16.argtypes = [vp, vp] + [ci] * 5 + [vp]
                lib.drakeyr_v2_bwd_reduce_bf16.argtypes = [vp] * 16 + [ci] * 4 + [cf, vp]
                lib.drakeyr_v2_scatter_bwd_bf16.argtypes = [vp] * 6 + [ci] * 7 + [vp]
            if hasattr(lib, "drakeyr_v2_rot3_bf16"):
                lib.drakeyr_v2_rot3_bf16.argtypes = [vp, vp] + [cf] * 9 + [c64, vp]
            if hasattr(lib, "drakeyr_v2_partial_rope_bf16"):
                lib.drakeyr_v2_partial_rope_bf16.argtypes = [vp] * 4 + [ci] * 5 + [vp]
            if hasattr(lib, "drakeyr_v2_bwd_dots_bf16"):
                lib.drakeyr_v2_bwd_dots_bf16.argtypes = [vp] * 15 + [ci] * 5 + [vp]
            if hasattr(lib, "drakeyr_v2_scatter_bwd_fused_bf16"):
                lib.drakeyr_v2_scatter_bwd_fused_bf16.argtypes = [vp] * 13 + [ci] * 7 + [cf, vp]
            if hasattr(lib, "drakeyr_v2_online_topk_kd_inplace_bf16"):
                lib.drakeyr_v2_online_topk_kd_inplace_bf16.argtypes = [vp] * 4 + [ci, ci] + [cf] * 4 + [c64] * 3 + [vp]
            if hasattr(lib, "drakeyr_v2_online_topk_tail_kd_inplace_bf16"):
                lib.drakeyr_v2_online_topk_tail_kd_inplace_bf16.argtypes = [vp] * 4 + [ci, ci] + [cf] * 4 + [c64] * 3 + [vp]
            if hasattr(lib, "drakeyr_v2_gdn_interchunk_fwd_bf16"):
                lib.drakeyr_v2_gdn_interchunk_fwd_bf16.argtypes = [vp] * 11 + [ci, ci, vp]
            if hasattr(lib, "drakeyr_v2_gdn_interchunk_bwd_bf16"):
                lib.drakeyr_v2_gdn_interchunk_bwd_bf16.argtypes = [vp] * 11 + [ci, ci, vp]
            if hasattr(lib, "drakeyr_v2_bwd_reduce_coalesced_bf16"):
                lib.drakeyr_v2_bwd_reduce_coalesced_bf16.argtypes = [vp] * 16 + [ci] * 4 + [cf, vp]
            if hasattr(lib, "drakeyr_v2_bwd_dots_slim_bf16"):
                lib.drakeyr_v2_bwd_dots_slim_bf16.argtypes = [vp] * 14 + [ci] * 4 + [cf, vp]
            _LIB_V2 = lib
            return lib
    raise FileNotFoundError(f"Could not find {lib_name}. Build cuda/drakeyr_sm120_v2.cu first.")


class Sm120GDNV2Function(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,            # [B, T, H_qk, D] (bf16 or f32)
        k: torch.Tensor,            # [B, T, H_qk, D]
        v: torch.Tensor,            # [B, T, H_v,  D]
        g: torch.Tensor,            # [B, T, H_v] (f32)
        beta: torch.Tensor,         # [B, T, H_v] (f32)
        s_init: torch.Tensor | None,
        reset_mask: torch.Tensor | None,
        tile_gqa: bool,
        return_final_state: bool,
        bf16_tc: bool,
    ):
        assert q.is_cuda and k.is_cuda and v.is_cuda
        assert q.dtype == k.dtype == v.dtype and q.dtype in (torch.float32, torch.bfloat16)
        B, T, H_qk, D = q.shape
        H_v = v.shape[2]
        assert D in (64, 128) and (H_v % H_qk == 0)
        is_bf16 = 1 if q.dtype == torch.bfloat16 else 0
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        g, beta = g.contiguous().float(), beta.contiguous().float()
        rm = reset_mask.contiguous().to(torch.uint8) if reset_mask is not None else None

        lib = _load_v2()
        dev = q.device
        st = torch.cuda.current_stream(dev).cuda_stream
        N_c = (T + C_CHUNK - 1) // C_CHUNK
        BH = B * H_v
        BHN = N_c * BH
        scale = D ** -0.5

        native_bf16 = bool(bf16_tc and is_bf16 == 1 and hasattr(lib, "drakeyr_v2_wy_prep_bf16"))
        chunk_dt = torch.bfloat16 if native_bf16 else torch.float32
        need_bwd = any(x is not None and x.requires_grad for x in (q, k, v, g, beta, s_init))

        q_c     = torch.empty((BHN, C_CHUNK, D), device=dev, dtype=chunk_dt)
        k_c     = torch.empty_like(q_c)
        v_c     = torch.empty_like(q_c) if (need_bwd or not native_bf16) else None
        k_tilde = torch.empty_like(q_c)
        v_tilde = torch.empty_like(q_c)
        q_dec   = torch.empty_like(q_c)
        k_end   = torch.empty_like(q_c)
        gamma_c = torch.empty((BHN, C_CHUNK), device=dev, dtype=torch.float32)
        g_end   = torch.empty((BHN,), device=dev, dtype=torch.float32)
        beta_c  = torch.empty((BHN, C_CHUNK), device=dev, dtype=torch.float32)

        if native_bf16:
            err = lib.drakeyr_v2_wy_prep_bf16(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(), beta.data_ptr(),
                rm.data_ptr() if rm is not None else 0,
                q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr() if v_c is not None else 0,
                k_tilde.data_ptr(), v_tilde.data_ptr(), q_dec.data_ptr(), k_end.data_ptr(),
                gamma_c.data_ptr(), g_end.data_ptr(), beta_c.data_ptr(),
                B, T, H_qk, H_v, D, N_c, 1 if tile_gqa else 0, st,
            )
        else:
            err = lib.drakeyr_v2_wy_prep(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(), beta.data_ptr(),
                rm.data_ptr() if rm is not None else 0,
                q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr(),
                k_tilde.data_ptr(), v_tilde.data_ptr(), q_dec.data_ptr(), k_end.data_ptr(),
                gamma_c.data_ptr(), g_end.data_ptr(), beta_c.data_ptr(),
                B, T, H_qk, H_v, D, N_c, 1 if tile_gqa else 0, is_bf16, st,
            )
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_wy_prep err={err}")

        def _bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            if native_bf16:
                return torch.bmm(a, b)
            if bf16_tc:
                return torch.bmm(a.to(torch.bfloat16), b.to(torch.bfloat16)).float()
            return torch.bmm(a, b)

        # Parallel Blackwell Tensor-Core Gram matrices across ALL B*H_v*N_c chunks at once!
        kk = _bmm(k_c, k_c.transpose(1, 2))
        qk = _bmm(q_c, k_c.transpose(1, 2))

        L_inv = torch.empty((BHN, C_CHUNK, C_CHUNK), device=dev, dtype=chunk_dt)
        M     = torch.empty_like(L_inv)
        rm_ptr = rm.data_ptr() if rm is not None else 0
        if native_bf16:
            err = lib.drakeyr_v2_tril_inv_bf16(
                kk.data_ptr(), qk.data_ptr(), gamma_c.data_ptr(), beta_c.data_ptr(), rm_ptr,
                L_inv.data_ptr(), M.data_ptr(), BHN, B, T, H_v, ctypes.c_float(scale), st,
            )
        else:
            err = lib.drakeyr_v2_tril_inv(
                kk.data_ptr(), qk.data_ptr(), gamma_c.data_ptr(), beta_c.data_ptr(), rm_ptr,
                L_inv.data_ptr(), M.data_ptr(), BHN, B, T, H_v, ctypes.c_float(scale), st,
            )
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_tril_inv err={err}")

        # Parallel WY factors across ALL chunks at once
        W0 = _bmm(L_inv, k_tilde).view(N_c, BH, C_CHUNK, D)
        U0 = _bmm(L_inv, v_tilde).view(N_c, BH, C_CHUNK, D)
        M_v = M.view(N_c, BH, C_CHUNK, C_CHUNK)
        q_dec_v = q_dec.view(N_c, BH, C_CHUNK, D)
        k_end_v = k_end.view(N_c, BH, C_CHUNK, D)
        g_end_v = (g_end.to(chunk_dt) if native_bf16 else g_end).view(N_c, BH, 1, 1)

        # Inter-chunk recurrence: Kernel 26a 44KB 2-CTA/SM persistent SMEM WMMA (1 launch!) or fallback N_c cuBLAS loop!
        Y_c = torch.empty((N_c, BH, C_CHUNK, D), device=dev, dtype=chunk_dt)
        if native_bf16 and D == 128 and hasattr(lib, "drakeyr_v2_gdn_interchunk_fwd_bf16"):
            S_ckpts = torch.empty((N_c, BH, D, D), device=dev, dtype=torch.bfloat16) if need_bwd else None
            U_eff   = torch.empty((N_c, BH, C_CHUNK, D), device=dev, dtype=torch.bfloat16) if need_bwd else None
            S       = torch.empty((BH, D, D), device=dev, dtype=torch.bfloat16) if return_final_state else None
            s0_bf   = s_init.contiguous().to(torch.bfloat16).view(BH, D, D) if s_init is not None else None
            err = lib.drakeyr_v2_gdn_interchunk_fwd_bf16(
                W0.data_ptr(), U0.data_ptr(), M_v.data_ptr(), q_dec_v.data_ptr(), k_end_v.data_ptr(),
                g_end.data_ptr(), s0_bf.data_ptr() if s0_bf is not None else 0,
                Y_c.data_ptr(),
                U_eff.data_ptr() if U_eff is not None else 0,
                S_ckpts.data_ptr() if S_ckpts is not None else 0,
                S.data_ptr() if S is not None else 0,
                N_c, BH, st,
            )
            if err != 0:
                raise RuntimeError(f"drakeyr_v2_gdn_interchunk_fwd_bf16 err={err}")
        elif native_bf16:
            if need_bwd:
                S_all = torch.empty((N_c + 1, BH, D, D), device=dev, dtype=torch.bfloat16)
                if s_init is not None:
                    S_all[0].copy_(s_init.contiguous().to(torch.bfloat16).view(BH, D, D))
                else:
                    S_all[0].zero_()
                S_ckpts = S_all[:N_c]
                U_eff = torch.empty((N_c, BH, C_CHUNK, D), device=dev, dtype=torch.bfloat16)
                for c in range(N_c):
                    Sc = S_all[c]
                    Uc = U_eff[c]
                    torch.baddbmm(U0[c], W0[c], Sc, beta=1.0, alpha=-1.0, out=Uc)
                    torch.bmm(q_dec_v[c], Sc, out=Y_c[c])
                    Y_c[c].baddbmm_(M_v[c], Uc)
                    torch.mul(Sc, g_end_v[c], out=S_all[c + 1])
                    S_all[c + 1].baddbmm_(k_end_v[c].transpose(1, 2), Uc)
                S = S_all[N_c]
            else:
                S_ckpts = None
                U_eff = None
                S = s_init.contiguous().to(torch.bfloat16).view(BH, D, D).clone() if s_init is not None else torch.zeros((BH, D, D), device=dev, dtype=torch.bfloat16)
                S_next = torch.empty_like(S)
                U_c = torch.empty((BH, C_CHUNK, D), device=dev, dtype=torch.bfloat16)
                for c in range(N_c):
                    torch.baddbmm(U0[c], W0[c], S, beta=1.0, alpha=-1.0, out=U_c)
                    torch.bmm(q_dec_v[c], S, out=Y_c[c])
                    Y_c[c].baddbmm_(M_v[c], U_c)
                    torch.mul(S, g_end_v[c], out=S_next)
                    S_next.baddbmm_(k_end_v[c].transpose(1, 2), U_c)
                    S, S_next = S_next, S
        else:
            S = s_init.contiguous().to(chunk_dt).view(BH, D, D).clone() if s_init is not None else torch.zeros((BH, D, D), device=dev, dtype=chunk_dt)
            S_ckpts = torch.empty((N_c, BH, D, D), device=dev, dtype=chunk_dt) if need_bwd else None
            U_eff   = torch.empty((N_c, BH, C_CHUNK, D), device=dev, dtype=chunk_dt) if need_bwd else None
            for c in range(N_c):
                if need_bwd:
                    S_ckpts[c].copy_(S)
                U_c = U0[c] - _bmm(W0[c], S)
                if need_bwd:
                    U_eff[c].copy_(U_c)
                Y_c[c] = _bmm(q_dec_v[c], S) + _bmm(M_v[c], U_c)
                S = S * g_end_v[c] + _bmm(k_end_v[c].transpose(1, 2), U_c)

        y_out = torch.empty((B, T, H_v, D), device=dev, dtype=q.dtype)
        if native_bf16:
            err = lib.drakeyr_v2_unpack_fwd_bf16(Y_c.data_ptr(), y_out.data_ptr(), B, T, H_v, D, N_c, st)
        else:
            err = lib.drakeyr_v2_unpack_fwd(Y_c.data_ptr(), y_out.data_ptr(), B, T, H_v, D, N_c, is_bf16, st)
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_unpack_fwd err={err}")

        if need_bwd:
            save_kt = None if (native_bf16 and D == 128 and hasattr(lib, "drakeyr_v2_bwd_dots_slim_bf16")) else k_tilde
            ctx.meta = (B, T, H_qk, H_v, D, N_c, tile_gqa, is_bf16, scale, s_init is not None, bf16_tc, native_bf16)
            ctx.save_for_backward(q_c, k_c, v_c, save_kt, q_dec, k_end, gamma_c, g_end, beta_c, kk, qk, L_inv, M, W0, U_eff, S_ckpts, rm)

        if return_final_state:
            return y_out, S.float().view(B, H_v, D, D)
        return y_out

    @staticmethod
    def backward(ctx, *grad_outs):
        dy = grad_outs[0]
        B, T, H_qk, H_v, D, N_c, tile_gqa, is_bf16, scale, has_s_init, bf16_tc, native_bf16 = ctx.meta
        q_c, k_c, v_c, k_tilde, q_dec, k_end, gamma_c, g_end, beta_c, kk, qk, L_inv, M, W0, U_eff, S_ckpts, rm = ctx.saved_tensors
        ds_final = grad_outs[1] if len(grad_outs) > 1 and grad_outs[1] is not None else None
        chunk_dt = torch.bfloat16 if native_bf16 else torch.float32

        def _bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            if native_bf16:
                return torch.bmm(a, b)
            if bf16_tc:
                return torch.bmm(a.to(torch.bfloat16), b.to(torch.bfloat16)).float()
            return torch.bmm(a, b)

        lib = _load_v2()
        dev = dy.device
        st = torch.cuda.current_stream(dev).cuda_stream
        BH = B * H_v
        BHN = N_c * BH

        dy = dy.contiguous()
        dy_c = torch.empty((N_c, BH, C_CHUNK, D), device=dev, dtype=chunk_dt)
        if native_bf16:
            dy_bf = dy if dy.dtype == torch.bfloat16 else dy.to(torch.bfloat16)
            err = lib.drakeyr_v2_pack_dy_bf16(dy_bf.data_ptr(), dy_c.data_ptr(), B, T, H_v, D, N_c, st)
        else:
            err = lib.drakeyr_v2_pack_dy(dy.data_ptr(), dy_c.data_ptr(), B, T, H_v, D, N_c, 1 if dy.dtype == torch.bfloat16 else 0, st)
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_pack_dy err={err}")

        M_v = M.view(N_c, BH, C_CHUNK, C_CHUNK)
        q_dec_v = q_dec.view(N_c, BH, C_CHUNK, D)
        k_end_v = k_end.view(N_c, BH, C_CHUNK, D)
        g_end_f = g_end.view(N_c, BH)
        g_end_v = (g_end.to(chunk_dt) if native_bf16 else g_end).view(N_c, BH, 1, 1)

        dU0     = torch.empty((N_c, BH, C_CHUNK, D), device=dev, dtype=chunk_dt)
        dg_end_s = torch.empty((N_c, BH), device=dev, dtype=torch.float32)

        if native_bf16 and D == 128 and hasattr(lib, "drakeyr_v2_gdn_interchunk_bwd_bf16"):
            dy_flat = dy_c.view(BHN, C_CHUNK, D)
            ue_flat = U_eff.view(BHN, C_CHUNK, D)
            sc_flat = S_ckpts.view(BHN, D, D)
            dM      = torch.bmm(dy_flat, ue_flat.transpose(1, 2)).view(N_c, BH, C_CHUNK, C_CHUNK)
            dQ_dec  = torch.bmm(dy_flat, sc_flat.transpose(1, 2)).view(N_c, BH, C_CHUNK, D)
            M_T_dY  = torch.bmm(M.transpose(1, 2), dy_flat)
            qT_dY   = torch.bmm(q_dec.transpose(1, 2), dy_flat)
            dS_all  = torch.empty((N_c, BH, D, D), device=dev, dtype=torch.bfloat16)
            ds_fin  = ds_final.contiguous().to(torch.bfloat16).view(BH, D, D) if ds_final is not None else None
            ds_ini  = torch.empty((BH, D, D), device=dev, dtype=torch.bfloat16) if has_s_init else None
            err = lib.drakeyr_v2_gdn_interchunk_bwd_bf16(
                W0.data_ptr(), k_end.data_ptr(), S_ckpts.data_ptr(), M_T_dY.data_ptr(), qT_dY.data_ptr(),
                g_end.data_ptr(), ds_fin.data_ptr() if ds_fin is not None else 0,
                dU0.data_ptr(), dS_all.data_ptr(), dg_end_s.data_ptr(),
                ds_ini.data_ptr() if ds_ini is not None else 0,
                N_c, BH, st,
            )
            if err != 0:
                raise RuntimeError(f"drakeyr_v2_gdn_interchunk_bwd_bf16 err={err}")
            dW0    = torch.bmm(dU0.view(BHN, C_CHUNK, D), sc_flat.transpose(1, 2)).neg_().view(N_c, BH, C_CHUNK, D)
            dK_end = torch.bmm(ue_flat, dS_all.view(BHN, D, D).transpose(1, 2)).view(N_c, BH, C_CHUNK, D)
            ds_init_out = ds_ini.float().view(B, H_v, D, D) if has_s_init else None
        else:
            dW0     = torch.empty_like(dU0)
            dQ_dec  = torch.empty_like(dU0)
            dK_end  = torch.empty_like(dU0)
            dM      = torch.empty((N_c, BH, C_CHUNK, C_CHUNK), device=dev, dtype=chunk_dt)
            dS = ds_final.contiguous().to(chunk_dt).view(BH, D, D).clone() if ds_final is not None else torch.zeros((BH, D, D), device=dev, dtype=chunk_dt)

            # Fallback N_c = T/64 Blackwell Tensor-Core backward chunk steps
            if native_bf16:
                dS_tmp = torch.empty_like(dS)
                for c in range(N_c - 1, -1, -1):
                    Sc = S_ckpts[c]
                    Uc = U_eff[c]
                    dYc = dy_c[c]
                    dUc = dU0[c]
                    torch.bmm(M_v[c].transpose(1, 2), dYc, out=dUc)
                    dUc.baddbmm_(k_end_v[c], dS)
                    torch.bmm(dYc, Uc.transpose(1, 2), out=dM[c])
                    torch.bmm(dYc, Sc.transpose(1, 2), out=dQ_dec[c])
                    torch.bmm(Uc, dS.transpose(1, 2), out=dK_end[c])
                    torch.bmm(dUc, Sc.transpose(1, 2), out=dW0[c])
                    dW0[c].neg_()
                    dg_end_s[c] = (dS * Sc).sum(dim=(1, 2), dtype=torch.float32) * g_end_f[c]
                    torch.mul(dS, g_end_v[c], out=dS_tmp)
                    dS_tmp.baddbmm_(q_dec_v[c].transpose(1, 2), dYc)
                    dS_tmp.baddbmm_(W0[c].transpose(1, 2), dUc, beta=1.0, alpha=-1.0)
                    dS, dS_tmp = dS_tmp, dS
            else:
                for c in range(N_c - 1, -1, -1):
                    Sc = S_ckpts[c]
                    Uc = U_eff[c]
                    dYc = dy_c[c]
                    dUc = _bmm(M_v[c].transpose(1, 2), dYc) + _bmm(k_end_v[c], dS)
                    dU0[c] = dUc
                    dM[c] = _bmm(dYc, Uc.transpose(1, 2))
                    dQ_dec[c] = _bmm(dYc, Sc.transpose(1, 2))
                    dK_end[c] = _bmm(Uc, dS.transpose(1, 2))
                    dW0[c] = -_bmm(dUc, Sc.transpose(1, 2))
                    dg_end_s[c] = (dS * Sc).sum(dim=(1, 2), dtype=torch.float32) * g_end_f[c]
                    dS = dS * g_end_v[c] + _bmm(q_dec_v[c].transpose(1, 2), dYc) - _bmm(W0[c].transpose(1, 2), dUc)

            ds_init_out = dS.float().view(B, H_v, D, D) if has_s_init else None

        # Parallel all-chunk WY backward solves on Tensor Cores (zero-alloc in-place dA & U0_rec!)
        L_inv_T = L_inv.transpose(1, 2)
        W0_flat = W0.view(BHN, C_CHUNK, D)
        dk_tilde = _bmm(L_inv_T, dW0.view(BHN, C_CHUNK, D))
        dv_tilde = _bmm(L_inv_T, dU0.view(BHN, C_CHUNK, D))
        if native_bf16:
            U0_rec = torch.baddbmm(U_eff.view(BHN, C_CHUNK, D), W0_flat, S_ckpts.view(BHN, D, D))
            dA = torch.bmm(dk_tilde, W0_flat.transpose(1, 2))
            dA.baddbmm_(dv_tilde, U0_rec.transpose(1, 2))
            dA.neg_()
        else:
            U0_rec = (U_eff + _bmm(W0_flat, S_ckpts.view(BHN, D, D)).view(N_c, BH, C_CHUNK, D)).view(BHN, C_CHUNK, D)
            dA = -(_bmm(dk_tilde, W0_flat.transpose(1, 2)) + _bmm(dv_tilde, U0_rec.transpose(1, 2)))

        use_slim_dots = bool(native_bf16 and D == 128 and hasattr(lib, "drakeyr_v2_bwd_dots_slim_bf16"))
        use_coal_red  = bool(native_bf16 and hasattr(lib, "drakeyr_v2_bwd_reduce_coalesced_bf16"))
        use_fused_bwd = bool(native_bf16 and (use_slim_dots or hasattr(lib, "drakeyr_v2_bwd_dots_bf16")) and hasattr(lib, "drakeyr_v2_scatter_bwd_fused_bf16"))
        rm_ptr = rm.data_ptr() if rm is not None else 0
        if use_slim_dots:
            dg_qdec = torch.empty((BHN, C_CHUNK), device=dev, dtype=torch.float32)
            dg_ktil = torch.empty_like(dg_qdec)
            dg_kend = torch.empty_like(dg_qdec)
            db_vec  = torch.empty_like(dg_qdec)
            err = lib.drakeyr_v2_bwd_dots_slim_bf16(
                dQ_dec.data_ptr(), q_c.data_ptr(),
                dk_tilde.data_ptr(), dK_end.data_ptr(),
                dv_tilde.data_ptr(), v_c.data_ptr(), k_c.data_ptr(),
                gamma_c.data_ptr(), beta_c.data_ptr(), rm_ptr,
                dg_qdec.data_ptr(), dg_ktil.data_ptr(), dg_kend.data_ptr(), db_vec.data_ptr(),
                BHN * C_CHUNK, B, T, H_v, ctypes.c_float(scale), st,
            )
            if err != 0:
                raise RuntimeError(f"drakeyr_v2_bwd_dots_slim_bf16 err={err}")
        elif use_fused_bwd:
            dg_qdec = torch.empty((BHN, C_CHUNK), device=dev, dtype=torch.float32)
            dg_ktil = torch.empty_like(dg_qdec)
            dg_kend = torch.empty_like(dg_qdec)
            db_vec  = torch.empty_like(dg_qdec)
            err = lib.drakeyr_v2_bwd_dots_bf16(
                dQ_dec.data_ptr(), q_dec.data_ptr(),
                dk_tilde.data_ptr(), k_tilde.data_ptr(),
                dK_end.data_ptr(), k_end.data_ptr(),
                dv_tilde.data_ptr(), v_c.data_ptr(), k_c.data_ptr(),
                gamma_c.data_ptr(), rm_ptr,
                dg_qdec.data_ptr(), dg_ktil.data_ptr(), dg_kend.data_ptr(), db_vec.data_ptr(),
                BHN * C_CHUNK, B, T, H_v, D, st,
            )
            if err != 0:
                raise RuntimeError(f"drakeyr_v2_bwd_dots_bf16 err={err}")
        else:
            eg_c = torch.exp(gamma_c)
            eg_end_c = torch.exp(gamma_c[:, -1:] - gamma_c)
            if rm is not None:
                rm_pad = torch.zeros((B, N_c * C_CHUNK), device=dev, dtype=torch.int32)
                rm_pad[:, :T] = rm.to(torch.int32)
                doc_c = rm_pad.view(B, N_c, C_CHUNK).cumsum(dim=-1).permute(1, 0, 2).unsqueeze(2).expand(N_c, B, H_v, C_CHUNK).reshape(BHN, C_CHUNK)
                eg_c = torch.where(doc_c == 0, eg_c, torch.zeros_like(eg_c))
                eg_end_c = torch.where(doc_c == doc_c[:, -1:], eg_end_c, torch.zeros_like(eg_end_c))
            dg_qdec = (dQ_dec.view(BHN, C_CHUNK, D) * q_dec).sum(dim=-1, dtype=torch.float32)
            dg_ktil = (dk_tilde * k_tilde).sum(dim=-1, dtype=torch.float32)
            dg_kend = (dK_end.view(BHN, C_CHUNK, D) * k_end).sum(dim=-1, dtype=torch.float32)
            db_vec  = (dv_tilde * v_c).sum(dim=-1, dtype=torch.float32) + eg_c * (dk_tilde * k_c).sum(dim=-1, dtype=torch.float32)

        PM = torch.empty((BHN, C_CHUNK, C_CHUNK), device=dev, dtype=chunk_dt)
        PA = torch.empty_like(PM)
        dg_out = torch.empty((B, T, H_v), device=dev, dtype=torch.float32)
        db_out = torch.empty((B, T, H_v), device=dev, dtype=torch.float32)

        if use_coal_red:
            err = lib.drakeyr_v2_bwd_reduce_coalesced_bf16(
                dA.data_ptr(), dM.view(BHN, C_CHUNK, C_CHUNK).data_ptr(), kk.data_ptr(), qk.data_ptr(),
                gamma_c.data_ptr(), beta_c.data_ptr(), rm.data_ptr() if rm is not None else 0,
                dg_end_s.view(BHN).data_ptr(), dg_qdec.data_ptr(), dg_ktil.data_ptr(), dg_kend.data_ptr(), db_vec.data_ptr(),
                PM.data_ptr(), PA.data_ptr(), dg_out.data_ptr(), db_out.data_ptr(),
                B, T, H_v, N_c, ctypes.c_float(scale), st,
            )
        elif native_bf16:
            err = lib.drakeyr_v2_bwd_reduce_bf16(
                dA.data_ptr(), dM.view(BHN, C_CHUNK, C_CHUNK).data_ptr(), kk.data_ptr(), qk.data_ptr(),
                gamma_c.data_ptr(), beta_c.data_ptr(), rm.data_ptr() if rm is not None else 0,
                dg_end_s.view(BHN).data_ptr(), dg_qdec.data_ptr(), dg_ktil.data_ptr(), dg_kend.data_ptr(), db_vec.data_ptr(),
                PM.data_ptr(), PA.data_ptr(), dg_out.data_ptr(), db_out.data_ptr(),
                B, T, H_v, N_c, ctypes.c_float(scale), st,
            )
        else:
            err = lib.drakeyr_v2_bwd_reduce(
                dA.data_ptr(), dM.view(BHN, C_CHUNK, C_CHUNK).data_ptr(), kk.data_ptr(), qk.data_ptr(),
                gamma_c.data_ptr(), beta_c.data_ptr(), rm.data_ptr() if rm is not None else 0,
                dg_end_s.view(BHN).data_ptr(), dg_qdec.data_ptr(), dg_ktil.data_ptr(), dg_kend.data_ptr(), db_vec.data_ptr(),
                PM.data_ptr(), PA.data_ptr(), dg_out.data_ptr(), db_out.data_ptr(),
                B, T, H_v, N_c, ctypes.c_float(scale), st,
            )
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_bwd_reduce err={err}")

        out_dt = torch.bfloat16 if is_bf16 else torch.float32
        dq_out = torch.empty((B, T, H_qk, D), device=dev, dtype=out_dt)
        dk_out = torch.empty((B, T, H_qk, D), device=dev, dtype=out_dt)
        dv_out = torch.empty((B, T, H_v,  D), device=dev, dtype=out_dt)

        if use_fused_bwd:
            pm_k  = torch.bmm(PM, k_c)
            pmt_q = torch.bmm(PM.transpose(1, 2), q_c)
            pa_k  = torch.bmm(PA if use_coal_red else (PA + PA.transpose(1, 2)), k_c)
            err = lib.drakeyr_v2_scatter_bwd_fused_bf16(
                dQ_dec.data_ptr(), pm_k.data_ptr(),
                dk_tilde.data_ptr(), dK_end.data_ptr(),
                pmt_q.data_ptr(), pa_k.data_ptr(), dv_tilde.data_ptr(),
                gamma_c.data_ptr(), beta_c.data_ptr(), rm_ptr,
                dq_out.data_ptr(), dk_out.data_ptr(), dv_out.data_ptr(),
                B, T, H_qk, H_v, D, N_c, 1 if tile_gqa else 0, ctypes.c_float(scale), st,
            )
        else:
            eg_s = (eg_c.to(chunk_dt) if native_bf16 else eg_c).unsqueeze(-1)
            eg_end_s = (eg_end_c.to(chunk_dt) if native_bf16 else eg_end_c).unsqueeze(-1)
            beta_s = (beta_c.to(chunk_dt) if native_bf16 else beta_c).unsqueeze(-1)
            dq_c = (scale * eg_s) * dQ_dec.view(BHN, C_CHUNK, D) + _bmm(PM, k_c)
            dk_c = (
                (beta_s * eg_s) * dk_tilde
                + eg_end_s * dK_end.view(BHN, C_CHUNK, D)
                + _bmm(PM.transpose(1, 2), q_c)
                + _bmm(PA + PA.transpose(1, 2), k_c)
            )
            dv_c = beta_s * dv_tilde
            if native_bf16:
                err = lib.drakeyr_v2_scatter_bwd_bf16(
                    dq_c.data_ptr(), dk_c.data_ptr(), dv_c.data_ptr(),
                    dq_out.data_ptr(), dk_out.data_ptr(), dv_out.data_ptr(),
                    B, T, H_qk, H_v, D, N_c, 1 if tile_gqa else 0, st,
                )
            else:
                err = lib.drakeyr_v2_scatter_bwd(
                    dq_c.data_ptr(), dk_c.data_ptr(), dv_c.data_ptr(),
                    dq_out.data_ptr(), dk_out.data_ptr(), dv_out.data_ptr(),
                    B, T, H_qk, H_v, D, N_c, 1 if tile_gqa else 0, is_bf16, st,
                )
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_scatter_bwd err={err}")

        return dq_out, dk_out, dv_out, dg_out, db_out, ds_init_out, None, None, None, None


class Sm120NormSiluGateFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float):
        assert y.is_cuda and z.is_cuda and w.is_cuda and y.shape[-1] == 128
        yb = y.contiguous().to(torch.bfloat16)
        zb = z.contiguous().to(torch.bfloat16)
        wf = w.contiguous().float()
        N = yb.numel() // 128
        out = torch.empty_like(yb)
        rstd = torch.empty((N,), device=yb.device, dtype=torch.float32)
        lib = _load_v2()
        st = torch.cuda.current_stream(yb.device).cuda_stream
        err = lib.drakeyr_v2_norm_silu_gate_fwd(
            yb.data_ptr(), zb.data_ptr(), wf.data_ptr(), out.data_ptr(), rstd.data_ptr(), N, ctypes.c_float(eps), st
        )
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_norm_silu_gate_fwd err={err}")
        ctx.save_for_backward(yb, zb, wf, rstd)
        ctx.orig_w_dtype = w.dtype
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        yb, zb, wf, rstd = ctx.saved_tensors
        dob = dout.contiguous().to(torch.bfloat16)
        N = yb.numel() // 128
        dy = torch.empty_like(yb)
        dz = torch.empty_like(zb)
        dw = torch.zeros_like(wf)
        lib = _load_v2()
        st = torch.cuda.current_stream(yb.device).cuda_stream
        err = lib.drakeyr_v2_norm_silu_gate_bwd(
            yb.data_ptr(), zb.data_ptr(), wf.data_ptr(), rstd.data_ptr(), dob.data_ptr(),
            dy.data_ptr(), dz.data_ptr(), dw.data_ptr(), N, st,
        )
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_norm_silu_gate_bwd err={err}")
        return dy, dz, dw.to(ctx.orig_w_dtype), None


def gdn_sm120_v2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    s_init: torch.Tensor | None = None,
    reset_mask: torch.Tensor | None = None,
    tile_gqa: bool = True,
    return_final_state: bool = False,
    bf16_tc: bool = False,
):
    """Zero-loss Chunked WY (C=64) Blackwell sm_120 GDN v2A with native BF16/GQA, s_init/s_final & optional BF16-TC."""
    return Sm120GDNV2Function.apply(q, k, v, g, beta, s_init, reset_mask, tile_gqa, return_final_state, bf16_tc)


def norm_silu_gate_sm120(y: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused native-BF16 RMSNorm(y, w) * SiLU(z) forward + contention-free backward (D=128)."""
    return Sm120NormSiluGateFunction.apply(y, z, w, eps)


def fused_lm_ce_backward_sm120(
    rn: torch.Tensor,
    lm_head_bf16: torch.Tensor,
    tgt: torch.Tensor,
    weight: float = 1.0,
    chunk: int = 256,
    return_loss: bool = False,
) -> float:
    """Zero-sync in-place BF16 online-softmax LM-head CE + backward (4x less HBM traffic on 248K vocab!)."""
    lib = _load_v2()
    rn_det = rn[:, :-1, :].detach()
    B, Tm1, D = rn_det.shape
    flat_h = rn_det.reshape(B * Tm1, D).contiguous().to(torch.bfloat16)
    flat_t = tgt.reshape(B * Tm1).contiguous().to(torch.int64)
    grad_h = torch.empty_like(flat_h)
    N, V = B * Tm1, lm_head_bf16.shape[0]
    w_bf = lm_head_bf16 if lm_head_bf16.dtype == torch.bfloat16 else lm_head_bf16.to(torch.bfloat16)
    st = torch.cuda.current_stream(rn.device).cuda_stream
    tot_loss_t = torch.zeros((), device=rn.device, dtype=torch.float32) if return_loss else None
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        n_c = e - s
        logits_bf = torch.nn.functional.linear(flat_h[s:e], w_bf)
        losses = torch.empty((n_c,), device=rn.device, dtype=torch.float32)
        err = lib.drakeyr_v2_online_ce_inplace_bf16(
            logits_bf.data_ptr(), flat_t[s:e].data_ptr(), losses.data_ptr(),
            n_c, V, ctypes.c_float(weight / N), st,
        )
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_online_ce_inplace_bf16 err={err}")
        if return_loss:
            tot_loss_t = tot_loss_t + losses.sum()
        torch.matmul(logits_bf, w_bf, out=grad_h[s:e])
    torch.autograd.backward([rn[:, :-1, :]], [grad_h.view(B, Tm1, D).to(rn.dtype)])
    return float(tot_loss_t.item()) / max(N, 1) if return_loss else 0.0


class Sm120RMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, eps: float):
        xb = x.contiguous().to(torch.bfloat16)
        wf = w.contiguous().float()
        D = xb.shape[-1]
        N = xb.numel() // D
        out = torch.empty_like(xb)
        rstd = torch.empty((N,), device=xb.device, dtype=torch.float32)
        lib = _load_v2()
        st = torch.cuda.current_stream(xb.device).cuda_stream
        err = lib.drakeyr_v2_rmsnorm_fwd(xb.data_ptr(), wf.data_ptr(), out.data_ptr(), rstd.data_ptr(), N, D, ctypes.c_float(eps), st)
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_rmsnorm_fwd err={err}")
        ctx.save_for_backward(xb, wf, rstd)
        ctx.orig_w_dtype = w.dtype
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        xb, wf, rstd = ctx.saved_tensors
        dob = dout.contiguous().to(torch.bfloat16)
        D = xb.shape[-1]
        N = xb.numel() // D
        dx = torch.empty_like(xb)
        dw = torch.zeros_like(wf)
        lib = _load_v2()
        st = torch.cuda.current_stream(xb.device).cuda_stream
        err = lib.drakeyr_v2_rmsnorm_bwd(xb.data_ptr(), wf.data_ptr(), rstd.data_ptr(), dob.data_ptr(), dx.data_ptr(), dw.data_ptr(), N, D, st)
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_rmsnorm_bwd err={err}")
        return dx, dw.to(ctx.orig_w_dtype), None


class Sm120SwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor):
        gb = gate.contiguous().to(torch.bfloat16)
        ub = up.contiguous().to(torch.bfloat16)
        out = torch.empty_like(gb)
        lib = _load_v2()
        st = torch.cuda.current_stream(gb.device).cuda_stream
        err = lib.drakeyr_v2_swiglu_fwd(gb.data_ptr(), ub.data_ptr(), out.data_ptr(), gb.numel(), st)
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_swiglu_fwd err={err}")
        ctx.save_for_backward(gb, ub)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        gb, ub = ctx.saved_tensors
        dob = dout.contiguous().to(torch.bfloat16)
        dg = torch.empty_like(gb)
        du = torch.empty_like(ub)
        lib = _load_v2()
        st = torch.cuda.current_stream(gb.device).cuda_stream
        err = lib.drakeyr_v2_swiglu_bwd(gb.data_ptr(), ub.data_ptr(), dob.data_ptr(), dg.data_ptr(), du.data_ptr(), gb.numel(), st)
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_swiglu_bwd err={err}")
        return dg, du


class Sm120Conv4SiluL2NormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv: torch.Tensor, w: torch.Tensor, h_qk: int, h_v: int, eps: float, reset_mask: torch.Tensor | None):
        qb = qkv.contiguous().to(torch.bfloat16)
        wf = w.contiguous().float()
        rm_u8 = reset_mask.contiguous().to(torch.uint8) if reset_mask is not None else None
        B, T, C = qb.shape
        assert C == (2 * h_qk + h_v) * 128 and wf.shape == (C, 4)
        q_out = torch.empty((B, T, h_qk, 128), device=qb.device, dtype=torch.bfloat16)
        k_out = torch.empty((B, T, h_qk, 128), device=qb.device, dtype=torch.bfloat16)
        v_out = torch.empty((B, T, h_v, 128), device=qb.device, dtype=torch.bfloat16)
        rstd = torch.empty((B, T, 2 * h_qk), device=qb.device, dtype=torch.float32)
        lib = _load_v2()
        st = torch.cuda.current_stream(qb.device).cuda_stream
        rm_ptr = rm_u8.data_ptr() if rm_u8 is not None else 0
        err = lib.drakeyr_v2_conv4_silu_l2norm_fwd(
            qb.data_ptr(), wf.data_ptr(), rm_ptr, q_out.data_ptr(), k_out.data_ptr(), v_out.data_ptr(),
            rstd.data_ptr(), B, T, h_qk, h_v, ctypes.c_float(eps), st,
        )
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_conv4_silu_l2norm_fwd err={err}")
        ctx.save_for_backward(qb, wf, rstd, rm_u8 if rm_u8 is not None else torch.empty(0, device=qb.device, dtype=torch.uint8))
        ctx.has_rm = rm_u8 is not None
        ctx.dims = (B, T, h_qk, h_v)
        ctx.orig_w_dtype = w.dtype
        return q_out, k_out, v_out

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        qb, wf, rstd, rm_u8 = ctx.saved_tensors
        B, T, h_qk, h_v = ctx.dims
        C = (2 * h_qk + h_v) * 128
        dqb = dq.contiguous().to(torch.bfloat16)
        dkb = dk.contiguous().to(torch.bfloat16)
        dvb = dv.contiguous().to(torch.bfloat16)
        du_scratch = torch.empty((B, T, C), device=qb.device, dtype=torch.float32)
        dqkv = torch.empty_like(qb)
        dw = torch.zeros_like(wf)
        lib = _load_v2()
        st = torch.cuda.current_stream(qb.device).cuda_stream
        rm_ptr = rm_u8.data_ptr() if ctx.has_rm else 0
        err = lib.drakeyr_v2_conv4_silu_l2norm_bwd(
            qb.data_ptr(), wf.data_ptr(), rstd.data_ptr(), rm_ptr,
            dqb.data_ptr(), dkb.data_ptr(), dvb.data_ptr(),
            du_scratch.data_ptr(), dqkv.data_ptr(), dw.data_ptr(),
            B, T, h_qk, h_v, st,
        )
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_conv4_silu_l2norm_bwd err={err}")
        return dqkv, dw.to(ctx.orig_w_dtype), None, None, None, None


def rmsnorm_sm120(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Single-pass native-BF16 RMSNorm forward + contention-free backward."""
    return Sm120RMSNormFunction.apply(x, w, eps)


def swiglu_sm120(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused native-BF16 SwiGLU = SiLU(gate) * up forward + backward."""
    return Sm120SwiGLUFunction.apply(gate, up)


def conv4_silu_l2norm_sm120(
    qkv: torch.Tensor, w: torch.Tensor, h_qk: int = 16, h_v: int = 48, eps: float = 1e-6,
    reset_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused native-BF16 doc-isolated causal depthwise Conv1D(K=4) + SiLU + Q/K L2-norm -> (q, k, v)."""
    return Sm120Conv4SiluL2NormFunction.apply(qkv, w, h_qk, h_v, eps, reset_mask)


def quant_fp8_e4m3_sm120(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Blackwell sm_120 BF16 -> float8_e4m3fn + per-tensor dynamic scale."""
    xb = x.contiguous().to(torch.bfloat16)
    out = torch.empty(xb.shape, device=xb.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((1,), device=xb.device, dtype=torch.float32)
    lib = _load_v2()
    st = torch.cuda.current_stream(xb.device).cuda_stream
    err = lib.drakeyr_v2_quant_fp8_e4m3(xb.data_ptr(), out.data_ptr(), scale.data_ptr(), xb.numel(), st)
    if err != 0:
        raise RuntimeError(f"drakeyr_v2_quant_fp8_e4m3 err={err}")
    return out, scale


def quant_fp8_dual_t_sm120(
    x2d: torch.Tensor, need_row: bool = True, need_t: bool = True
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Kernel 21: 1-pass sm_120 BF16 [M, K] -> FP8 row-major [M, K] and/or transposed [K, M] + dynamic scale."""
    xb = x2d.contiguous().to(torch.bfloat16)
    M, K = xb.shape
    out_row = torch.empty((M, K), device=xb.device, dtype=torch.float8_e4m3fn) if need_row else None
    out_t = torch.empty((K, M), device=xb.device, dtype=torch.float8_e4m3fn) if need_t else None
    scale = torch.empty((1,), device=xb.device, dtype=torch.float32)
    lib = _load_v2()
    st = torch.cuda.current_stream(xb.device).cuda_stream
    err = lib.drakeyr_v2_quant_fp8_dual_t(
        xb.data_ptr(),
        out_row.data_ptr() if out_row is not None else 0,
        out_t.data_ptr() if out_t is not None else 0,
        scale.data_ptr(),
        M, K, st,
    )
    if err != 0:
        raise RuntimeError(f"drakeyr_v2_quant_fp8_dual_t err={err}")
    return out_row, out_t, scale


class Sm120FP8LinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, w_cache: list | None):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        need_w = w.requires_grad
        if need_w:
            x8, x8_t, sx = quant_fp8_dual_t_sm120(x2d, need_row=True, need_t=True)
        else:
            x8, sx = quant_fp8_e4m3_sm120(x2d)
            x8_t = None
        if w_cache is not None and len(w_cache) == 3:
            w8, w8_t_c, sw = w_cache
        elif w_cache is not None:
            w8, w8_t_c, sw = quant_fp8_dual_t_sm120(w, need_row=True, need_t=True)
            w_cache[:] = [w8, w8_t_c, sw]
        else:
            w8, sw = quant_fp8_e4m3_sm120(w)
            w8_t_c = None
        y = torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16, use_fast_accum=True)
        ctx.save_for_backward(x8_t, sx, w, w8_t_c, sw)
        ctx.orig_shape = orig_shape
        ctx.needs_w_grad = need_w
        return y.view(*orig_shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        x8_t, sx, w, w8_t_c, sw = ctx.saved_tensors
        dy2d = dout.reshape(-1, dout.shape[-1])
        dy8, dy8_t, sdy = quant_fp8_dual_t_sm120(dy2d, need_row=True, need_t=ctx.needs_w_grad)
        if w8_t_c is None:
            _, w8_t_c, sw = quant_fp8_dual_t_sm120(w, need_row=False, need_t=True)
        dx = torch._scaled_mm(dy8, w8_t_c.t(), scale_a=sdy, scale_b=sw, out_dtype=torch.bfloat16, use_fast_accum=True)
        dw = torch._scaled_mm(dy8_t, x8_t.t(), scale_a=sdy, scale_b=sx, out_dtype=torch.bfloat16, use_fast_accum=True) if ctx.needs_w_grad else None
        return dx.view(ctx.orig_shape), dw, None


class Sm120FP8LinearPairFunction(torch.autograd.Function):
    """Shared-input Blackwell FP8 dual-projection (e.g. ffn_gate+ffn_up or attn_qkv+attn_gate): 1x quant, 1x saved x8_t!"""
    @staticmethod
    def forward(ctx, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, wc1: list | None, wc2: list | None):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        nw1, nw2 = w1.requires_grad, w2.requires_grad
        if nw1 or nw2:
            x8, x8_t, sx = quant_fp8_dual_t_sm120(x2d, need_row=True, need_t=True)
        else:
            x8, sx = quant_fp8_e4m3_sm120(x2d)
            x8_t = None

        def _get_w8(w, wc):
            if wc is not None and len(wc) == 3:
                return wc[0], wc[1], wc[2]
            if wc is not None:
                w8, w8_t, sw = quant_fp8_dual_t_sm120(w, need_row=True, need_t=True)
                wc[:] = [w8, w8_t, sw]
                return w8, w8_t, sw
            w8, sw = quant_fp8_e4m3_sm120(w)
            return w8, None, sw

        w1_8, w1_8t, sw1 = _get_w8(w1, wc1)
        w2_8, w2_8t, sw2 = _get_w8(w2, wc2)
        y1 = torch._scaled_mm(x8, w1_8.t(), scale_a=sx, scale_b=sw1, out_dtype=torch.bfloat16, use_fast_accum=True)
        y2 = torch._scaled_mm(x8, w2_8.t(), scale_a=sx, scale_b=sw2, out_dtype=torch.bfloat16, use_fast_accum=True)
        ctx.save_for_backward(x8_t, sx, w1, w1_8t, sw1, w2, w2_8t, sw2)
        ctx.orig_shape = orig_shape
        ctx.needs_w = (nw1, nw2)
        return y1.view(*orig_shape[:-1], w1.shape[0]), y2.view(*orig_shape[:-1], w2.shape[0])

    @staticmethod
    def backward(ctx, dy1: torch.Tensor, dy2: torch.Tensor):
        x8_t, sx, w1, w1_8t, sw1, w2, w2_8t, sw2 = ctx.saved_tensors
        nw1, nw2 = ctx.needs_w
        dy1_2d = dy1.reshape(-1, dy1.shape[-1])
        dy2_2d = dy2.reshape(-1, dy2.shape[-1])
        dy1_8, dy1_8t, sdy1 = quant_fp8_dual_t_sm120(dy1_2d, need_row=True, need_t=nw1)
        dy2_8, dy2_8t, sdy2 = quant_fp8_dual_t_sm120(dy2_2d, need_row=True, need_t=nw2)
        if w1_8t is None:
            _, w1_8t, sw1 = quant_fp8_dual_t_sm120(w1, need_row=False, need_t=True)
        if w2_8t is None:
            _, w2_8t, sw2 = quant_fp8_dual_t_sm120(w2, need_row=False, need_t=True)
        dx = torch._scaled_mm(dy1_8, w1_8t.t(), scale_a=sdy1, scale_b=sw1, out_dtype=torch.bfloat16, use_fast_accum=True)
        dx.add_(torch._scaled_mm(dy2_8, w2_8t.t(), scale_a=sdy2, scale_b=sw2, out_dtype=torch.bfloat16, use_fast_accum=True))
        dw1 = torch._scaled_mm(dy1_8t, x8_t.t(), scale_a=sdy1, scale_b=sx, out_dtype=torch.bfloat16, use_fast_accum=True) if nw1 else None
        dw2 = torch._scaled_mm(dy2_8t, x8_t.t(), scale_a=sdy2, scale_b=sx, out_dtype=torch.bfloat16, use_fast_accum=True) if nw2 else None
        return dx.view(ctx.orig_shape), dw1, dw2, None, None


def fp8_linear_sm120(x: torch.Tensor, w: torch.Tensor, w_cache: list | None = None) -> torch.Tensor:
    """Blackwell sm_120 native FP8 E4M3 Tensor-Core linear (full fwd+dgrad+wgrad, 1B/elem saved act)."""
    n_rows = x.numel() // x.shape[-1]
    if n_rows < 256 or (n_rows & 15) != 0:
        return torch.nn.functional.linear(x, w)
    return Sm120FP8LinearFunction.apply(x, w, w_cache)


def fp8_linear_pair_sm120(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, wc1: list | None = None, wc2: list | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared-input Blackwell FP8 dual-linear (1x quant + 1x saved x8_t for ffn_gate+up or attn_qkv+gate)."""
    n_rows = x.numel() // x.shape[-1]
    if n_rows < 256 or (n_rows & 15) != 0:
        return torch.nn.functional.linear(x, w1), torch.nn.functional.linear(x, w2)
    return Sm120FP8LinearPairFunction.apply(x, w1, w2, wc1, wc2)


_NVFP4_SR_CTR = [0x12345679]


def _next_sr_seed() -> int:
    _NVFP4_SR_CTR[0] = (_NVFP4_SR_CTR[0] + 0x9E3779B9) & 0xFFFFFFFF
    return _NVFP4_SR_CTR[0] | 1


def quant_nvfp4_sm120(x2d: torch.Tensor, sr_seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Kernel 22a: 1-pass sm_120 BF16 [M, K] -> packed float4_e2m1fn_x2 [M, K//2] + 128x4 swizzled E4M3 scales + g_scale."""
    xb = x2d.contiguous().to(torch.bfloat16)
    M, K = xb.shape
    assert (M & 127) == 0 and (K & 63) == 0, f"NVFP4 requires M%128==0, K%64==0, got {(M, K)}"
    out_u8 = torch.empty((M, K // 2), device=xb.device, dtype=torch.uint8)
    scales = torch.empty((M * (K // 16),), device=xb.device, dtype=torch.float8_e4m3fn)
    g_scale = torch.empty((1,), device=xb.device, dtype=torch.float32)
    lib = _load_v2()
    st = torch.cuda.current_stream(xb.device).cuda_stream
    err = lib.drakeyr_v2_quant_nvfp4(
        xb.data_ptr(), out_u8.data_ptr(), scales.data_ptr(), g_scale.data_ptr(),
        M, K, ctypes.c_uint32(sr_seed & 0xFFFFFFFF), st,
    )
    if err != 0:
        raise RuntimeError(f"drakeyr_v2_quant_nvfp4 err={err}")
    return out_u8.view(torch.float4_e2m1fn_x2), scales, g_scale


def quant_nvfp4_t_sm120(x2d: torch.Tensor, sr_seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Kernel 22b: 1-pass sm_120 transposed BF16 [M, K] -> packed float4_e2m1fn_x2 [K, M//2] + 128x4 swizzled E4M3 scales + g_scale."""
    xb = x2d.contiguous().to(torch.bfloat16)
    M, K = xb.shape
    assert (K & 127) == 0 and (M & 63) == 0, f"NVFP4_T requires K%128==0, M%64==0, got {(M, K)}"
    out_u8 = torch.empty((K, M // 2), device=xb.device, dtype=torch.uint8)
    scales = torch.empty((K * (M // 16),), device=xb.device, dtype=torch.float8_e4m3fn)
    g_scale = torch.empty((1,), device=xb.device, dtype=torch.float32)
    lib = _load_v2()
    st = torch.cuda.current_stream(xb.device).cuda_stream
    err = lib.drakeyr_v2_quant_nvfp4_t(
        xb.data_ptr(), out_u8.data_ptr(), scales.data_ptr(), g_scale.data_ptr(),
        M, K, ctypes.c_uint32(sr_seed & 0xFFFFFFFF), st,
    )
    if err != 0:
        raise RuntimeError(f"drakeyr_v2_quant_nvfp4_t err={err}")
    return out_u8.view(torch.float4_e2m1fn_x2), scales, g_scale


@torch.no_grad()
def refresh_fp8_wcache_sm120(w: torch.Tensor, cache: list | None = None, cache_t: bool = True) -> list:
    """In-place refresh of static CUDA-Graph-safe FP8 weight buffer (w8 + optional w8_t + sw) once per opt.step()!"""
    wb = w.contiguous()
    M, K = wb.shape
    lib = _load_v2()
    st = torch.cuda.current_stream(wb.device).cuda_stream
    if cache is None or len(cache) != 3 or (cache_t and cache[1] is None):
        w8 = torch.empty((M, K), device=wb.device, dtype=torch.float8_e4m3fn)
        w8_t = torch.empty((K, M), device=wb.device, dtype=torch.float8_e4m3fn) if cache_t else None
        sw = torch.empty((1,), device=wb.device, dtype=torch.float32)
        cache = [w8, w8_t, sw]
    if cache_t:
        err = lib.drakeyr_v2_quant_fp8_dual_t(wb.data_ptr(), cache[0].data_ptr(), cache[1].data_ptr(), cache[2].data_ptr(), M, K, st)
    else:
        err = lib.drakeyr_v2_quant_fp8_e4m3(wb.data_ptr(), cache[0].data_ptr(), cache[2].data_ptr(), wb.numel(), st)
    if err != 0:
        raise RuntimeError(f"refresh_fp8_wcache_sm120 err={err}")
    return cache


@torch.no_grad()
def refresh_nvfp4_wcache_sm120(w: torch.Tensor, cache: tuple | None = None, cache_t: bool = True) -> tuple:
    """In-place refresh of static CUDA-Graph-safe NVFP4 weight buffers (w4 + optional w4_t) once per opt.step()!"""
    wb = w.contiguous()
    N, K = wb.shape
    lib = _load_v2()
    st = torch.cuda.current_stream(wb.device).cuda_stream
    if cache is None:
        w4_u8 = torch.empty((N, K // 2), device=wb.device, dtype=torch.uint8)
        sw4 = torch.empty((N * (K // 16),), device=wb.device, dtype=torch.float8_e4m3fn)
        gw = torch.empty((1,), device=wb.device, dtype=torch.float32)
        if cache_t:
            w4t_u8 = torch.empty((K, N // 2), device=wb.device, dtype=torch.uint8)
            sw4t = torch.empty((K * (N // 16),), device=wb.device, dtype=torch.float8_e4m3fn)
            gwt = torch.empty((1,), device=wb.device, dtype=torch.float32)
        else:
            w4t_u8 = sw4t = gwt = None
        cache = (
            w4_u8.view(torch.float4_e2m1fn_x2), sw4, gw,
            w4t_u8.view(torch.float4_e2m1fn_x2) if w4t_u8 is not None else None, sw4t, gwt,
        )
    w4, sw4, gw, w4t, sw4t, gwt = cache
    err = lib.drakeyr_v2_quant_nvfp4(wb.data_ptr(), w4.data_ptr(), sw4.data_ptr(), gw.data_ptr(), N, K, ctypes.c_uint32(0), st)
    if err != 0:
        raise RuntimeError(f"drakeyr_v2_quant_nvfp4 err={err}")
    if w4t is not None:
        err = lib.drakeyr_v2_quant_nvfp4_t(wb.data_ptr(), w4t.data_ptr(), sw4t.data_ptr(), gwt.data_ptr(), N, K, ctypes.c_uint32(0), st)
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_quant_nvfp4_t err={err}")
    return cache


class Sm120NVFP4LinearFunction(torch.autograd.Function):
    """1,122-TFLOPS Blackwell sm_120 NVFP4 linear (RTN fwd + unbiased SR dgrad + FP8 or NVFP4-SR wgrad)."""
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, nvfp4_wgrad: bool, w_cache: tuple | None):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        need_w = w.requires_grad
        x4, sx4, gx = quant_nvfp4_sm120(x2d, sr_seed=0)
        if w_cache is not None:
            w4, sw4, gw, w4t, sw4t, gwt = w_cache
        else:
            w4, sw4, gw = quant_nvfp4_sm120(w, sr_seed=0)
            w4t = sw4t = gwt = None
        y = torch._scaled_mm(x4, w4.t(), scale_a=sx4, scale_b=sw4, out_dtype=torch.bfloat16)
        y.mul_((gx * gw).to(torch.bfloat16))
        if need_w:
            if nvfp4_wgrad:
                x_save, sx_save, gx_save = quant_nvfp4_t_sm120(x2d, sr_seed=0)
            else:
                _, x_save, sx_save = quant_fp8_dual_t_sm120(x2d, need_row=False, need_t=True)
                gx_save = None
        else:
            x_save = sx_save = gx_save = None
        ctx.save_for_backward(x_save, sx_save, gx_save, w, w4t, sw4t, gwt)
        ctx.orig_shape = orig_shape
        ctx.needs_w_grad = need_w
        ctx.nvfp4_wgrad = nvfp4_wgrad
        ctx.sr_d = _next_sr_seed()
        ctx.sr_w = _next_sr_seed()
        return y.view(*orig_shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        x_save, sx_save, gx_save, w, w4t, sw4t, gwt = ctx.saved_tensors
        dy2d = dout.reshape(-1, dout.shape[-1])
        dy4, sdy4, gdy = quant_nvfp4_sm120(dy2d, sr_seed=ctx.sr_d)
        if w4t is None:
            w4t, sw4t, gwt = quant_nvfp4_t_sm120(w, sr_seed=0)
        dx = torch._scaled_mm(dy4, w4t.t(), scale_a=sdy4, scale_b=sw4t, out_dtype=torch.bfloat16)
        dx.mul_((gdy * gwt).to(torch.bfloat16))
        if ctx.needs_w_grad:
            if ctx.nvfp4_wgrad:
                dy4t, sdy4t, gdyt = quant_nvfp4_t_sm120(dy2d, sr_seed=ctx.sr_w)
                dw = torch._scaled_mm(dy4t, x_save.t(), scale_a=sdy4t, scale_b=sx_save, out_dtype=torch.bfloat16)
                dw.mul_((gdyt * gx_save).to(torch.bfloat16))
            else:
                _, dy8t, sdy8 = quant_fp8_dual_t_sm120(dy2d, need_row=False, need_t=True)
                dw = torch._scaled_mm(dy8t, x_save.t(), scale_a=sdy8, scale_b=sx_save, out_dtype=torch.bfloat16, use_fast_accum=True)
        else:
            dw = None
        return dx.view(ctx.orig_shape), dw, None, None


class Sm120NVFP4LinearPairFunction(torch.autograd.Function):
    """Shared-input 1,122-TFLOPS Blackwell NVFP4 dual-linear (1x quant + 1x saved x_t!)."""
    @staticmethod
    def forward(ctx, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, nvfp4_wgrad: bool, wc1: tuple | None, wc2: tuple | None):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        nw1, nw2 = w1.requires_grad, w2.requires_grad
        x4, sx4, gx = quant_nvfp4_sm120(x2d, sr_seed=0)
        if wc1 is not None:
            w1_4, sw1, gw1, w1_4t, sw1t, gw1t = wc1
        else:
            w1_4, sw1, gw1 = quant_nvfp4_sm120(w1, sr_seed=0)
            w1_4t = sw1t = gw1t = None
        if wc2 is not None:
            w2_4, sw2, gw2, w2_4t, sw2t, gw2t = wc2
        else:
            w2_4, sw2, gw2 = quant_nvfp4_sm120(w2, sr_seed=0)
            w2_4t = sw2t = gw2t = None
        y1 = torch._scaled_mm(x4, w1_4.t(), scale_a=sx4, scale_b=sw1, out_dtype=torch.bfloat16)
        y1.mul_((gx * gw1).to(torch.bfloat16))
        y2 = torch._scaled_mm(x4, w2_4.t(), scale_a=sx4, scale_b=sw2, out_dtype=torch.bfloat16)
        y2.mul_((gx * gw2).to(torch.bfloat16))
        if nw1 or nw2:
            if nvfp4_wgrad:
                x_save, sx_save, gx_save = quant_nvfp4_t_sm120(x2d, sr_seed=0)
            else:
                _, x_save, sx_save = quant_fp8_dual_t_sm120(x2d, need_row=False, need_t=True)
                gx_save = None
        else:
            x_save = sx_save = gx_save = None
        ctx.save_for_backward(x_save, sx_save, gx_save, w1, w1_4t, sw1t, gw1t, w2, w2_4t, sw2t, gw2t)
        ctx.orig_shape = orig_shape
        ctx.needs_w = (nw1, nw2)
        ctx.nvfp4_wgrad = nvfp4_wgrad
        ctx.seeds = (_next_sr_seed(), _next_sr_seed(), _next_sr_seed(), _next_sr_seed())
        return y1.view(*orig_shape[:-1], w1.shape[0]), y2.view(*orig_shape[:-1], w2.shape[0])

    @staticmethod
    def backward(ctx, dy1: torch.Tensor, dy2: torch.Tensor):
        x_save, sx_save, gx_save, w1, w1_4t, sw1t, gw1t, w2, w2_4t, sw2t, gw2t = ctx.saved_tensors
        nw1, nw2 = ctx.needs_w
        sd1, sd2, sw1_s, sw2_s = ctx.seeds
        dy1_2d = dy1.reshape(-1, dy1.shape[-1])
        dy2_2d = dy2.reshape(-1, dy2.shape[-1])
        dy1_4, sdy1, gdy1 = quant_nvfp4_sm120(dy1_2d, sr_seed=sd1)
        dy2_4, sdy2, gdy2 = quant_nvfp4_sm120(dy2_2d, sr_seed=sd2)
        if w1_4t is None:
            w1_4t, sw1t, gw1t = quant_nvfp4_t_sm120(w1, sr_seed=0)
        if w2_4t is None:
            w2_4t, sw2t, gw2t = quant_nvfp4_t_sm120(w2, sr_seed=0)
        dx = torch._scaled_mm(dy1_4, w1_4t.t(), scale_a=sdy1, scale_b=sw1t, out_dtype=torch.bfloat16)
        dx.mul_((gdy1 * gw1t).to(torch.bfloat16))
        dx2 = torch._scaled_mm(dy2_4, w2_4t.t(), scale_a=sdy2, scale_b=sw2t, out_dtype=torch.bfloat16)
        dx2.mul_((gdy2 * gw2t).to(torch.bfloat16))
        dx.add_(dx2)
        if ctx.nvfp4_wgrad:
            if nw1:
                d1t, sd1t, gd1t = quant_nvfp4_t_sm120(dy1_2d, sr_seed=sw1_s)
                dw1 = torch._scaled_mm(d1t, x_save.t(), scale_a=sd1t, scale_b=sx_save, out_dtype=torch.bfloat16)
                dw1.mul_((gd1t * gx_save).to(torch.bfloat16))
            else:
                dw1 = None
            if nw2:
                d2t, sd2t, gd2t = quant_nvfp4_t_sm120(dy2_2d, sr_seed=sw2_s)
                dw2 = torch._scaled_mm(d2t, x_save.t(), scale_a=sd2t, scale_b=sx_save, out_dtype=torch.bfloat16)
                dw2.mul_((gd2t * gx_save).to(torch.bfloat16))
            else:
                dw2 = None
        else:
            if nw1:
                _, d1_8t, s1_8 = quant_fp8_dual_t_sm120(dy1_2d, need_row=False, need_t=True)
                dw1 = torch._scaled_mm(d1_8t, x_save.t(), scale_a=s1_8, scale_b=sx_save, out_dtype=torch.bfloat16, use_fast_accum=True)
            else:
                dw1 = None
            if nw2:
                _, d2_8t, s2_8 = quant_fp8_dual_t_sm120(dy2_2d, need_row=False, need_t=True)
                dw2 = torch._scaled_mm(d2_8t, x_save.t(), scale_a=s2_8, scale_b=sx_save, out_dtype=torch.bfloat16, use_fast_accum=True)
            else:
                dw2 = None
        return dx.view(ctx.orig_shape), dw1, dw2, None, None, None


def nvfp4_linear_sm120(x: torch.Tensor, w: torch.Tensor, nvfp4_wgrad: bool = False, w_cache: tuple | None = None) -> torch.Tensor:
    """Blackwell sm_120 1,122-TFLOPS NVFP4 linear (auto-falls back to FP8 on non-128-aligned shapes)."""
    n_rows = x.numel() // x.shape[-1]
    K, N = x.shape[-1], w.shape[0]
    if n_rows < 256 or (n_rows & 127) != 0 or (K & 127) != 0 or (N & 127) != 0:
        return fp8_linear_sm120(x, w, None)
    return Sm120NVFP4LinearFunction.apply(x, w, nvfp4_wgrad, w_cache)


def nvfp4_linear_pair_sm120(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, nvfp4_wgrad: bool = False,
    wc1: tuple | None = None, wc2: tuple | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blackwell sm_120 1,122-TFLOPS shared-input NVFP4 dual-linear."""
    n_rows = x.numel() // x.shape[-1]
    K, N1, N2 = x.shape[-1], w1.shape[0], w2.shape[0]
    if n_rows < 256 or (n_rows & 127) != 0 or (K & 127) != 0 or (N1 & 127) != 0 or (N2 & 127) != 0:
        return fp8_linear_pair_sm120(x, w1, w2, None, None)
    return Sm120NVFP4LinearPairFunction.apply(x, w1, w2, nvfp4_wgrad, wc1, wc2)


def fused_lm_ce_backward_nvfp4_sm120(
    rn: torch.Tensor,
    nvfp4_lm: tuple,
    tgt: torch.Tensor,
    weight: float = 1.0,
    chunk: int = 512,
    return_loss: bool = False,
) -> float:
    """1,010-TFLOPS Blackwell NVFP4 frozen 248K LM-head GEMM + bf16x8 online-softmax CE (zero BF16 tail!)."""
    w4_lm, sw4_lm, gw_lm, w4_lm_t, sw4_lm_t, gw_lm_t = nvfp4_lm
    lib = _load_v2()
    rn_det = rn[:, :-1, :].detach()
    B, Tm1, D = rn_det.shape
    N, V = B * Tm1, w4_lm.shape[0]
    flat_h = rn_det.reshape(N, D).contiguous().to(torch.bfloat16)
    flat_t = tgt.reshape(N).contiguous().to(torch.int64)
    rem = N & 127
    if rem != 0:
        pad = 128 - rem
        flat_h_p = torch.empty((N + pad, D), device=rn.device, dtype=torch.bfloat16)
        flat_h_p[:N].copy_(flat_h)
        flat_h_p[N:].zero_()
        flat_t_p = torch.full((N + pad,), -100, device=rn.device, dtype=torch.int64)
        flat_t_p[:N].copy_(flat_t)
        N_run = N + pad
    else:
        flat_h_p, flat_t_p, N_run = flat_h, flat_t, N
    grad_h = torch.empty((N_run, D), device=rn.device, dtype=torch.bfloat16)
    st = torch.cuda.current_stream(rn.device).cuda_stream
    tot_loss_t = torch.zeros((), device=rn.device, dtype=torch.float32) if return_loss else None
    chunk_a = max(128, (chunk // 128) * 128)
    sr_base = _next_sr_seed()
    for s in range(0, N_run, chunk_a):
        e = min(s + chunk_a, N_run)
        n_c = e - s
        h4, sh4, gh4 = quant_nvfp4_sm120(flat_h_p[s:e], sr_seed=0)
        logits_bf = torch._scaled_mm(h4, w4_lm.t(), scale_a=sh4, scale_b=sw4_lm, out_dtype=torch.bfloat16)
        logits_bf.mul_((gh4 * gw_lm).to(torch.bfloat16))
        losses = torch.empty((n_c,), device=rn.device, dtype=torch.float32)
        err = lib.drakeyr_v2_online_ce_inplace_bf16(
            logits_bf.data_ptr(), flat_t_p[s:e].data_ptr(), losses.data_ptr(),
            n_c, V, ctypes.c_float(weight / N), st,
        )
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_online_ce_inplace_bf16 err={err}")
        if return_loss:
            tot_loss_t = tot_loss_t + losses.sum()
        g4, sg4, gg4 = quant_nvfp4_sm120(logits_bf, sr_seed=(sr_base ^ (s + 1)))
        gh_c = torch._scaled_mm(g4, w4_lm_t.t(), scale_a=sg4, scale_b=sw4_lm_t, out_dtype=torch.bfloat16)
        gh_c.mul_((gg4 * gw_lm_t).to(torch.bfloat16))
        grad_h[s:e] = gh_c
    torch.autograd.backward([rn[:, :-1, :]], [grad_h[:N].view(B, Tm1, D).to(rn.dtype)])
    return float(tot_loss_t.item()) / max(N, 1) if return_loss else 0.0


@torch.no_grad()
def fp8_linear_frozen_sm120(x: torch.Tensor, w: torch.Tensor, w_cache: list) -> torch.Tensor:
    """Blackwell sm_120 FP8 E4M3 frozen-layer forward linear (caches only w8+sw; safe fallback on odd shapes)."""
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    if x2d.shape[0] < 256 or (x2d.shape[0] & 15) != 0:
        return torch.nn.functional.linear(x, w)
    x8, sx = quant_fp8_e4m3_sm120(x2d)
    if len(w_cache) == 2:
        w8, sw = w_cache
    else:
        w8, sw = quant_fp8_e4m3_sm120(w)
        w_cache[:] = [w8, sw]
    return torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16).view(*orig_shape[:-1], w.shape[0])


def fused_lm_ce_backward_fp8_sm120(
    rn: torch.Tensor,
    w8_lm: torch.Tensor,
    w8_lm_t_c: torch.Tensor,
    sw_lm: torch.Tensor,
    tgt: torch.Tensor,
    weight: float = 1.0,
    chunk: int = 512,
    return_loss: bool = False,
    lm_head_bf16: torch.Tensor | None = None,
) -> float:
    """Zero-sync pre-quantized FP8 frozen 248K LM-head GEMM + 128-bit bf16x8 online-softmax CE (padded-to-16 zero BF16 tail!)."""
    lib = _load_v2()
    rn_det = rn[:, :-1, :].detach()
    B, Tm1, D = rn_det.shape
    N, V = B * Tm1, w8_lm.shape[0]
    flat_h = rn_det.reshape(N, D).contiguous().to(torch.bfloat16)
    flat_t = tgt.reshape(N).contiguous().to(torch.int64)
    rem = N & 15
    if rem != 0:
        pad = 16 - rem
        flat_h_p = torch.empty((N + pad, D), device=rn.device, dtype=torch.bfloat16)
        flat_h_p[:N].copy_(flat_h)
        flat_h_p[N:].zero_()
        flat_t_p = torch.full((N + pad,), -100, device=rn.device, dtype=torch.int64)
        flat_t_p[:N].copy_(flat_t)
        N_run = N + pad
    else:
        flat_h_p, flat_t_p, N_run = flat_h, flat_t, N
    grad_h = torch.empty((N_run, D), device=rn.device, dtype=torch.bfloat16)
    st = torch.cuda.current_stream(rn.device).cuda_stream
    tot_loss_t = torch.zeros((), device=rn.device, dtype=torch.float32) if return_loss else None
    chunk_a = max(16, (chunk // 16) * 16)
    for s in range(0, N_run, chunk_a):
        e = min(s + chunk_a, N_run)
        n_c = e - s
        h8, sh = quant_fp8_e4m3_sm120(flat_h_p[s:e])
        logits_bf = torch._scaled_mm(h8, w8_lm.t(), scale_a=sh, scale_b=sw_lm, out_dtype=torch.bfloat16)
        losses = torch.empty((n_c,), device=rn.device, dtype=torch.float32)
        err = lib.drakeyr_v2_online_ce_inplace_bf16(
            logits_bf.data_ptr(), flat_t_p[s:e].data_ptr(), losses.data_ptr(),
            n_c, V, ctypes.c_float(weight / N), st,
        )
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_online_ce_inplace_bf16 err={err}")
        if return_loss:
            tot_loss_t = tot_loss_t + losses.sum()
        g8, sg = quant_fp8_e4m3_sm120(logits_bf)
        grad_h[s:e] = torch._scaled_mm(g8, w8_lm_t_c.t(), scale_a=sg, scale_b=sw_lm, out_dtype=torch.bfloat16)
    torch.autograd.backward([rn[:, :-1, :]], [grad_h[:N].view(B, Tm1, D).to(rn.dtype)])
    return float(tot_loss_t.item()) / max(N, 1) if return_loss else 0.0


def fused_lm_ce_backward_fp8_sparse_sm120(
    rn: torch.Tensor,
    w8_lm: torch.Tensor,
    w8_lm_t_c: torch.Tensor,
    sw_lm: torch.Tensor,
    tgt: torch.Tensor,
    keep_ratio: float = 0.50,
    explore_frac: float = 0.20,
    weight: float = 1.0,
    chunk: int = 256,
    return_loss: bool = False,
    lm_head_bf16: torch.Tensor | None = None,
) -> float:
    """Zero-sync predictive-coding surprise-gated FP8 248K LM-head CE (zero FP32 copies, 0 .item() syncs!)."""
    lib = _load_v2()
    rn_det = rn[:, :-1, :].detach()
    B, Tm1, D = rn_det.shape
    N, V = B * Tm1, w8_lm.shape[0]
    K = max(16, (int(N * keep_ratio) // 16) * 16)
    if K >= N:
        return fused_lm_ce_backward_fp8_sm120(
            rn, w8_lm, w8_lm_t_c, sw_lm, tgt, weight=weight, chunk=chunk, return_loss=return_loss, lm_head_bf16=lm_head_bf16
        )

    flat_h = rn_det.reshape(N, D).contiguous().to(torch.bfloat16)
    flat_t = tgt.reshape(N).contiguous().to(torch.int64)
    with torch.no_grad():
        hp = torch.cat([rn_det[:, :1, :], rn_det[:, :-1, :]], dim=1)
        alpha = (rn_det * hp).sum(dim=-1, keepdim=True, dtype=torch.float32) / (hp.pow(2).sum(dim=-1, keepdim=True, dtype=torch.float32) + 1e-6)
        delta = rn_det - alpha.to(rn_det.dtype) * hp
        sur = delta.norm(dim=-1) / (rn_det.norm(dim=-1) + 1e-6)
        sur[:, 0] = 1.0
        sur_f = sur.reshape(N).float()
        boost = torch.where(torch.rand(N, device=rn.device) < (keep_ratio * explore_frac), 10.0, 0.0)
        _, sel = torch.topk(sur_f + boost, K, sorted=False)

    sub_h = flat_h.index_select(0, sel).contiguous()
    sub_t = flat_t.index_select(0, sel).contiguous()
    grad_sub = torch.empty_like(sub_h)
    st = torch.cuda.current_stream(rn.device).cuda_stream
    tot_loss_t = torch.zeros((), device=rn.device, dtype=torch.float32) if return_loss else None
    w_bf = lm_head_bf16.to(torch.bfloat16) if (lm_head_bf16 is not None and lm_head_bf16.dtype != torch.bfloat16) else lm_head_bf16
    for s in range(0, K, chunk):
        e = min(s + chunk, K)
        n_c = e - s
        use_fp8_c = (n_c >= 16 and (n_c & 15) == 0) or (w_bf is None)
        if use_fp8_c:
            h8, sh = quant_fp8_e4m3_sm120(sub_h[s:e])
            logits_bf = torch._scaled_mm(h8, w8_lm.t(), scale_a=sh, scale_b=sw_lm, out_dtype=torch.bfloat16)
        else:
            logits_bf = torch.nn.functional.linear(sub_h[s:e], w_bf)
        losses = torch.empty((n_c,), device=rn.device, dtype=torch.float32)
        err = lib.drakeyr_v2_online_ce_inplace_bf16(
            logits_bf.data_ptr(), sub_t[s:e].data_ptr(), losses.data_ptr(),
            n_c, V, ctypes.c_float(weight / K), st,
        )
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_online_ce_inplace_bf16 err={err}")
        if return_loss:
            tot_loss_t = tot_loss_t + losses.sum()
        if use_fp8_c:
            g8, sg = quant_fp8_e4m3_sm120(logits_bf)
            grad_sub[s:e] = torch._scaled_mm(g8, w8_lm_t_c.t(), scale_a=sg, scale_b=sw_lm, out_dtype=torch.bfloat16)
        else:
            torch.matmul(logits_bf, w_bf, out=grad_sub[s:e])

    grad_full = torch.zeros_like(flat_h)
    grad_full.index_copy_(0, sel, grad_sub)
    torch.autograd.backward([rn[:, :-1, :]], [grad_full.view(B, Tm1, D).to(rn.dtype)])
    return float(tot_loss_t.item()) / max(K, 1) if return_loss else 0.0


@torch.no_grad()
def fused_topk_kd_grad_h_sm120(
    h: torch.Tensor,          # [G, D] bf16
    w8_lm: torch.Tensor | None,
    w8_lm_t_c: torch.Tensor | None,
    sw_lm: torch.Tensor | None,
    lm_head_bf16: torch.Tensor,
    g_ids: torch.Tensor,      # [G] int64 (-100 => masked 0 grad!)
    t_ids: torch.Tensor,      # [G, K] int64
    t_lps: torch.Tensor,      # [G, K] float32
    kd_w: float,
    eos_id: int,
    tau: float = 1.5,
    alpha_kl: float = 0.70,
    eos_weight: float = 2.5,
    chunk: int = 256,
    stop_ids: tuple[int, ...] = (248046, 248069, 248059),
    denom: float = 0.0,
    rev_kl_frac: float = 0.0,
    full_vocab_tail: bool = False,
) -> torch.Tensor:
    """Zero-sync Kernel-23 fused FP8/BF16 248K Top-16 KD gradient wrt h (CUDA-Graph safe!)."""
    lib = _load_v2()
    G, D_h = h.shape
    V = lm_head_bf16.shape[0]
    hb = h.contiguous().to(torch.bfloat16)
    gi = g_ids.contiguous().to(torch.int64)
    ti = t_ids.contiguous().to(torch.int64)
    tl = t_lps.contiguous().to(torch.float32)
    w_bf = lm_head_bf16 if lm_head_bf16.dtype == torch.bfloat16 else lm_head_bf16.to(torch.bfloat16)
    rem = (G & 15) if w8_lm is not None else 0
    if rem != 0:
        pad = 16 - rem
        hb_p = torch.zeros((G + pad, D_h), device=hb.device, dtype=torch.bfloat16); hb_p[:G].copy_(hb)
        gi_p = torch.full((G + pad,), -100, device=hb.device, dtype=torch.int64); gi_p[:G].copy_(gi)
        ti_p = torch.zeros((G + pad, ti.shape[1]), device=hb.device, dtype=torch.int64); ti_p[:G].copy_(ti)
        tl_p = torch.zeros((G + pad, tl.shape[1]), device=hb.device, dtype=torch.float32); tl_p[:G].copy_(tl)
        G_run = G + pad
    else:
        hb_p, gi_p, ti_p, tl_p, G_run = hb, gi, ti, tl, G
    grad_h = torch.empty((G_run, D_h), device=hb.device, dtype=torch.bfloat16)
    st = torch.cuda.current_stream(hb.device).cuda_stream
    norm_d = float(denom) if denom > 0.0 else float(max(G, 1))
    ce_scale = float((1.0 - alpha_kl) * kd_w / norm_d)
    kl_scale = float((1.0 if full_vocab_tail else tau) * alpha_kl * kd_w / norm_d)
    use_k23b = bool(full_vocab_tail and hasattr(lib, "drakeyr_v2_online_topk_tail_kd_inplace_bf16") and ti.shape[-1] == 16 and (V & 7) == 0)
    use_k23 = bool((not full_vocab_tail) and rev_kl_frac <= 0.0 and hasattr(lib, "drakeyr_v2_online_topk_kd_inplace_bf16") and ti.shape[-1] == 16 and (V & 7) == 0)
    s1 = stop_ids[1] if len(stop_ids) > 1 else eos_id
    s2 = stop_ids[2] if len(stop_ids) > 2 else eos_id
    chunk_a = max(16, (chunk // 16) * 16) if w8_lm is not None else chunk

    for s in range(0, G_run, chunk_a):
        e = min(s + chunk_a, G_run)
        n_c = e - s
        use_fp8_c = (w8_lm is not None and n_c >= 16 and (n_c & 15) == 0)
        if use_fp8_c:
            h8, sh = quant_fp8_e4m3_sm120(hb_p[s:e])
            logits_bf = torch._scaled_mm(h8, w8_lm.t(), scale_a=sh, scale_b=sw_lm, out_dtype=torch.bfloat16)
        else:
            logits_bf = torch.nn.functional.linear(hb_p[s:e], w_bf)

        ti_c = ti_p[s:e]
        gi_c = gi_p[s:e]
        t_lp_f = tl_p[s:e]
        if use_k23b:
            err = lib.drakeyr_v2_online_topk_tail_kd_inplace_bf16(
                logits_bf.data_ptr(), gi_c.data_ptr(), ti_c.data_ptr(), t_lp_f.data_ptr(),
                n_c, V, ctypes.c_float(ce_scale), ctypes.c_float(kl_scale),
                ctypes.c_float(rev_kl_frac), ctypes.c_float(eos_weight),
                ctypes.c_int64(eos_id), ctypes.c_int64(s1), ctypes.c_int64(s2), st,
            )
            if err != 0:
                raise RuntimeError(f"drakeyr_v2_online_topk_tail_kd_inplace_bf16 err={err}")
        elif use_k23:
            err = lib.drakeyr_v2_online_topk_kd_inplace_bf16(
                logits_bf.data_ptr(), gi_c.data_ptr(), ti_c.data_ptr(), t_lp_f.data_ptr(),
                n_c, V, ctypes.c_float(ce_scale), ctypes.c_float(kl_scale),
                ctypes.c_float(1.0 / tau), ctypes.c_float(eos_weight),
                ctypes.c_int64(eos_id), ctypes.c_int64(s1), ctypes.c_int64(s2), st,
            )
            if err != 0:
                raise RuntimeError(f"drakeyr_v2_online_topk_kd_inplace_bf16 err={err}")
        else:
            valid_k = t_lp_f > -29.5
            valid_k[:, 0] = True
            s_cand = torch.gather(logits_bf, -1, ti_c).float().masked_fill(~valid_k, -1e9)
            log_pt = torch.log_softmax(t_lp_f.masked_fill(~valid_k, -1e9) / tau, dim=-1)
            log_ps = torch.log_softmax(s_cand / tau, dim=-1)
            p_t = log_pt.exp()
            p_s = log_ps.exp()
            g_fwd = p_s - p_t
            if rev_kl_frac > 0.0:
                r_kl = (log_ps - log_pt).clamp(-6.0, 6.0)
                r_bar = (p_s * r_kl).sum(dim=-1, keepdim=True)
                g_rev = p_s * (r_kl - r_bar)
                g_kl = (1.0 - rev_kl_frac) * g_fwd + rev_kl_frac * g_rev
            else:
                g_kl = g_fwd
            stop_mask = (gi_c == eos_id)
            for sid in stop_ids:
                if sid != eos_id:
                    stop_mask = stop_mask | (gi_c == sid)
            stop_w = torch.where(stop_mask, eos_weight, 1.0) * (gi_c >= 0).float()
            d_cand = (g_kl * (kl_scale * stop_w[:, None])).to(torch.bfloat16)
            losses = torch.empty((n_c,), device=hb.device, dtype=torch.float32)
            err = lib.drakeyr_v2_online_ce_inplace_bf16(
                logits_bf.data_ptr(), gi_c.data_ptr(), losses.data_ptr(), n_c, V, ctypes.c_float(ce_scale), st
            )
            if err != 0:
                raise RuntimeError(f"drakeyr_v2_online_ce_inplace_bf16 err={err}")
            logits_bf.mul_(stop_w.to(logits_bf.dtype).unsqueeze(1))
            logits_bf.scatter_add_(-1, ti_c, d_cand)
        if use_fp8_c:
            g8, sg = quant_fp8_e4m3_sm120(logits_bf)
            grad_h[s:e] = torch._scaled_mm(g8, w8_lm_t_c.t(), scale_a=sg, scale_b=sw_lm, out_dtype=torch.bfloat16)
        else:
            torch.matmul(logits_bf, w_bf, out=grad_h[s:e])
    return grad_h[:G]


@torch.no_grad()
def fused_topk_kd_grad_h_nvfp4_sm120(
    h: torch.Tensor,          # [G, D] bf16
    nvfp4_lm: tuple,          # (w4_lm, sw4_lm, gw_lm, w4_lm_t, sw4_lm_t, gw_lm_t)
    g_ids: torch.Tensor,      # [G] int64 (-100 => masked 0 grad!)
    t_ids: torch.Tensor,      # [G, 16] int64
    t_lps: torch.Tensor,      # [G, 16] float32
    kd_w: float,
    eos_id: int,
    tau: float = 1.5,
    alpha_kl: float = 0.70,
    eos_weight: float = 2.5,
    chunk: int = 512,
    stop_ids: tuple[int, ...] = (248046, 248069, 248059),
    denom: float = 0.0,
    rev_kl_frac: float = 0.0,
    full_vocab_tail: bool = False,
) -> torch.Tensor:
    """1,010-TFLOPS Blackwell NVFP4 full-248K LM-head + Kernel 23 1-pass exact CE+Top-16 KL (CUDA-Graph safe!)."""
    w4_lm, sw4_lm, gw_lm, w4_lm_t, sw4_lm_t, gw_lm_t = nvfp4_lm
    lib = _load_v2()
    G, D = h.shape
    V = w4_lm.shape[0]
    hb = h.contiguous().to(torch.bfloat16)
    gi = g_ids.contiguous().to(torch.int64)
    ti = t_ids.contiguous().to(torch.int64)
    tl = t_lps.contiguous().to(torch.float32)
    rem = G & 127
    if rem != 0:
        pad = 128 - rem
        hb_p = torch.zeros((G + pad, D), device=hb.device, dtype=torch.bfloat16)
        hb_p[:G].copy_(hb)
        gi_p = torch.full((G + pad,), -100, device=hb.device, dtype=torch.int64)
        gi_p[:G].copy_(gi)
        ti_p = torch.zeros((G + pad, 16), device=hb.device, dtype=torch.int64)
        ti_p[:G].copy_(ti)
        tl_p = torch.zeros((G + pad, 16), device=hb.device, dtype=torch.float32)
        tl_p[:G].copy_(tl)
        G_run = G + pad
    else:
        hb_p, gi_p, ti_p, tl_p, G_run = hb, gi, ti, tl, G
    grad_h = torch.empty((G_run, D), device=hb.device, dtype=torch.bfloat16)
    st = torch.cuda.current_stream(hb.device).cuda_stream
    norm_d = float(denom) if denom > 0.0 else float(max(G, 1))
    ce_scale = float((1.0 - alpha_kl) * kd_w / norm_d)
    kl_scale = float((1.0 if full_vocab_tail else tau) * alpha_kl * kd_w / norm_d)
    use_k23b = bool(full_vocab_tail and hasattr(lib, "drakeyr_v2_online_topk_tail_kd_inplace_bf16") and (V & 7) == 0)
    s1 = stop_ids[1] if len(stop_ids) > 1 else eos_id
    s2 = stop_ids[2] if len(stop_ids) > 2 else eos_id
    chunk_a = max(128, (chunk // 128) * 128)
    sr_base = _next_sr_seed()
    for s in range(0, G_run, chunk_a):
        e = min(s + chunk_a, G_run)
        n_c = e - s
        h4, sh4, gh4 = quant_nvfp4_sm120(hb_p[s:e], sr_seed=0)
        logits_bf = torch._scaled_mm(h4, w4_lm.t(), scale_a=sh4, scale_b=sw4_lm, out_dtype=torch.bfloat16)
        logits_bf.mul_((gh4 * gw_lm).to(torch.bfloat16))
        if use_k23b:
            err = lib.drakeyr_v2_online_topk_tail_kd_inplace_bf16(
                logits_bf.data_ptr(), gi_p[s:e].data_ptr(), ti_p[s:e].data_ptr(), tl_p[s:e].data_ptr(),
                n_c, V, ctypes.c_float(ce_scale), ctypes.c_float(kl_scale),
                ctypes.c_float(rev_kl_frac), ctypes.c_float(eos_weight),
                ctypes.c_int64(eos_id), ctypes.c_int64(s1), ctypes.c_int64(s2), st,
            )
            if err != 0:
                raise RuntimeError(f"drakeyr_v2_online_topk_tail_kd_inplace_bf16 err={err}")
        else:
            err = lib.drakeyr_v2_online_topk_kd_inplace_bf16(
                logits_bf.data_ptr(), gi_p[s:e].data_ptr(), ti_p[s:e].data_ptr(), tl_p[s:e].data_ptr(),
                n_c, V, ctypes.c_float(ce_scale), ctypes.c_float(kl_scale),
                ctypes.c_float(1.0 / tau), ctypes.c_float(eos_weight),
                ctypes.c_int64(eos_id), ctypes.c_int64(s1), ctypes.c_int64(s2), st,
            )
            if err != 0:
                raise RuntimeError(f"drakeyr_v2_online_topk_kd_inplace_bf16 err={err}")
        g4, sg4, gg4 = quant_nvfp4_sm120(logits_bf, sr_seed=(sr_base ^ (s + 1)))
        gh_c = torch._scaled_mm(g4, w4_lm_t.t(), scale_a=sg4, scale_b=sw4_lm_t, out_dtype=torch.bfloat16)
        gh_c.mul_((gg4 * gw_lm_t).to(torch.bfloat16))
        grad_h[s:e] = gh_c
    return grad_h[:G]


@torch.no_grad()
def trig_cone_sparse_attn_sm120(
    q_rot: torch.Tensor,    # [B, H, 1, 256] or [B, H, 256]
    k_pre: torch.Tensor,    # [B, H_kv, T_k, 256]
    v_cache: torch.Tensor,  # [B, H_kv, T_k, 256]
    cos_tok: torch.Tensor,  # [1, 1, T_k, 32] or [T_k, 32]
    sin_tok: torch.Tensor,  # [1, 1, T_k, 32] or [T_k, 32]
    blk_mask: torch.Tensor, # [B, H_kv, N_blk] bool/uint8
    blk_size: int = 64,
) -> torch.Tensor:
    """Zero-sync fused sm_120 CUDA Trig-Cone Sparse Decode Attention (D=256, R=64 partial RoPE)."""
    qb = q_rot.reshape(q_rot.shape[0], q_rot.shape[1], 256).contiguous().to(torch.bfloat16)
    kb = k_pre.contiguous().to(torch.bfloat16)
    vb = v_cache.contiguous().to(torch.bfloat16)
    cb = cos_tok.reshape(-1, 32).contiguous().to(torch.bfloat16)
    sb = sin_tok.reshape(-1, 32).contiguous().to(torch.bfloat16)
    mb = blk_mask.contiguous().to(torch.uint8)
    B, H, _ = qb.shape
    H_kv, T_k = kb.shape[1], kb.shape[2]
    N_blk = mb.shape[2]
    out = torch.empty((B, H, 256), device=qb.device, dtype=torch.bfloat16)
    lib = _load_v2()
    st = torch.cuda.current_stream(qb.device).cuda_stream
    err = lib.drakeyr_v2_trig_cone_sparse_attn(
        qb.data_ptr(), kb.data_ptr(), vb.data_ptr(), cb.data_ptr(), sb.data_ptr(), mb.data_ptr(), out.data_ptr(),
        B, H, H_kv, T_k, blk_size, N_blk, st,
    )
    if err != 0:
        raise RuntimeError(f"drakeyr_v2_trig_cone_sparse_attn err={err}")
    return out.unsqueeze(2)


class Sm120BF16AdamW:
    """Fused sm_120 BF16 AdamW: FP32-master+BF16 m/v, masterless SR, OR Kernel 15c Bit-Split Exact FP32 + 8-bit m/v."""
    def __init__(
        self,
        bf16_groups: list[dict],
        fp32_groups: list[dict],
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        masterless: bool = False,
        bitsplit_8bit: bool = False,
    ):
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.masterless = masterless
        self.bitsplit_8bit = bitsplit_8bit
        self.step_n = 0
        self.last_grad_norm = 0.0
        self.bf16_entries = []
        self.master_map: dict[int, torch.Tensor] = {}
        for g in bf16_groups:
            lr = float(g["lr"])
            wd = float(g.get("weight_decay", 0.01))
            for p in g["params"]:
                if bitsplit_8bit:
                    w_res = torch.zeros_like(p, dtype=torch.int16)
                    m = torch.zeros_like(p, dtype=torch.int8)
                    v = torch.zeros_like(p, dtype=torch.uint8)
                    n_blk = (p.numel() + 255) // 256
                    m_sc = torch.zeros(n_blk, device=p.device, dtype=torch.float32)
                    v_sc = torch.zeros(n_blk, device=p.device, dtype=torch.float32)
                    self.bf16_entries.append([p, w_res, m, v, lr, wd, lr, m_sc, v_sc])
                    self.master_map[id(p)] = w_res
                else:
                    master = None if masterless else p.detach().float().clone()
                    m = torch.zeros_like(p, dtype=torch.bfloat16)
                    v = torch.zeros_like(p, dtype=torch.bfloat16)
                    self.bf16_entries.append([p, master, m, v, lr, wd, lr, None, None])
                    if master is not None:
                        self.master_map[id(p)] = master
        self.fp32_opt = torch.optim.AdamW(fp32_groups, betas=betas, eps=eps) if fp32_groups else None
        if self.fp32_opt is not None:
            for g in self.fp32_opt.param_groups:
                g["base_lr"] = g["lr"]

    def set_lr_scale(self, scale: float):
        for ent in self.bf16_entries:
            ent[4] = ent[6] * scale
        if self.fp32_opt is not None:
            for g in self.fp32_opt.param_groups:
                g["lr"] = g["base_lr"] * scale

    @torch.no_grad()
    def step(self, max_grad_norm: float = 1.0, zero_grad_inplace: bool = False):
        grads = [p.grad for p, *_ in self.bf16_entries if p.grad is not None]
        if self.fp32_opt is not None:
            for g in self.fp32_opt.param_groups:
                grads.extend(p.grad for p in g["params"] if p.grad is not None)
        if grads:
            norms = torch._foreach_norm(grads, 2.0)
            tot_norm = float(torch.linalg.vector_norm(torch.stack([n.float() for n in norms])).item())
        else:
            tot_norm = 0.0
        self.last_grad_norm = tot_norm
        if not math.isfinite(tot_norm):
            raise FloatingPointError("Non-finite gradient norm. Skipping AdamW before any weight update.")
        self.step_n += 1
        g_scale = min(1.0, max_grad_norm / (tot_norm + 1e-6))

        inv_bc1 = 1.0 / (1.0 - (self.beta1 ** self.step_n))
        inv_bc2 = 1.0 / (1.0 - (self.beta2 ** self.step_n))
        lib = _load_v2()
        sr_seed = ctypes.c_uint32((self.step_n * 2654435761) & 0xFFFFFFFF)
        for p, master, m, v, lr, wd, _, m_sc, v_sc in self.bf16_entries:
            if p.grad is None:
                continue
            gb = p.grad.contiguous() if p.grad.dtype == torch.bfloat16 else p.grad.to(torch.bfloat16).contiguous()
            st = torch.cuda.current_stream(p.device).cuda_stream
            if self.bitsplit_8bit:
                err = lib.drakeyr_v2_adamw_bitsplit_8bit(
                    p.data.data_ptr(), master.data_ptr(), gb.data_ptr(),
                    m.data_ptr(), v.data_ptr(), m_sc.data_ptr(), v_sc.data_ptr(),
                    p.numel(), ctypes.c_float(lr), ctypes.c_float(wd),
                    ctypes.c_float(self.beta1), ctypes.c_float(self.beta2),
                    ctypes.c_float(inv_bc1), ctypes.c_float(inv_bc2),
                    ctypes.c_float(self.eps), ctypes.c_float(g_scale), st,
                )
                if err != 0:
                    raise RuntimeError(f"drakeyr_v2_adamw_bitsplit_8bit err={err}")
            else:
                err = lib.drakeyr_v2_adamw_bf16_state(
                    p.data.data_ptr(), master.data_ptr() if master is not None else 0, gb.data_ptr(), m.data_ptr(), v.data_ptr(),
                    p.numel(), ctypes.c_float(lr), ctypes.c_float(wd),
                    ctypes.c_float(self.beta1), ctypes.c_float(self.beta2),
                    ctypes.c_float(inv_bc1), ctypes.c_float(inv_bc2),
                    ctypes.c_float(self.eps), ctypes.c_float(g_scale), sr_seed, st,
                )
                if err != 0:
                    raise RuntimeError(f"drakeyr_v2_adamw_bf16_state err={err}")
            if zero_grad_inplace:
                p.grad.zero_()
            else:
                p.grad = None

        if self.fp32_opt is not None:
            if g_scale < 1.0:
                for g in self.fp32_opt.param_groups:
                    for p in g["params"]:
                        if p.grad is not None:
                            p.grad.mul_(g_scale)
            self.fp32_opt.step()
            self.fp32_opt.zero_grad(set_to_none=(not zero_grad_inplace))


@torch.no_grad()
def region_sparse_ffn_b1_sm120(
    x: torch.Tensor,            # [1, 2048] or [2048] bf16
    w_gate: torch.Tensor,       # [M, 2048] bf16
    w_up: torch.Tensor,         # [M, 2048] bf16
    w_down_t: torch.Tensor,     # [M, 2048] bf16 (ffn_down.t().contiguous())
    sel_regions: torch.Tensor,  # [K] int32
    region_size: int = 32,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-launch fused sm_120 Region-Sparse B=1 Decode FFN (gate + up + SwiGLU + down, D=2048)."""
    xb = x.reshape(-1).contiguous()
    sel = sel_regions.contiguous() if sel_regions.dtype == torch.int32 else sel_regions.to(torch.int32).contiguous()
    out = out_buf if out_buf is not None else torch.empty(2048, device=xb.device, dtype=torch.float32)
    lib = _load_v2()
    st = torch.cuda.current_stream(xb.device).cuda_stream
    err = lib.drakeyr_v2_region_sparse_ffn_fwd(
        xb.data_ptr(), w_gate.data_ptr(), w_up.data_ptr(), w_down_t.data_ptr(),
        sel.data_ptr(), out.data_ptr(), int(sel.numel()), int(region_size), st,
    )
    if err != 0:
        raise RuntimeError(f"drakeyr_v2_region_sparse_ffn_fwd err={err}")
    return out.to(xb.dtype).view(1, 2048)


@torch.no_grad()
def region_sparse_ffn_b6_sm120(
    x6: torch.Tensor,            # [6, 2048] bf16
    w_gate: torch.Tensor,        # [M, 2048] bf16
    w_up: torch.Tensor,          # [M, 2048] bf16
    w_down: torch.Tensor,        # [2048, M] bf16 (native row-major ffn_down!)
    sel_regions: torch.Tensor,   # [K] int32
    region_size: int = 16,
    act_buf: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Kernel 17 v2: Zero-atomic, zero-memset, direct-BF16 170-SM-saturated B=6 Region-Sparse FFN."""
    xb = x6.reshape(6, 2048).contiguous()
    sel = sel_regions.contiguous() if sel_regions.dtype == torch.int32 else sel_regions.to(torch.int32).contiguous()
    K = int(sel.numel())
    M = int(w_gate.shape[0])
    act = act_buf if act_buf is not None else torch.empty((6, K * region_size), device=xb.device, dtype=torch.float32)
    out = out_buf if out_buf is not None else torch.empty((6, 2048), device=xb.device, dtype=torch.bfloat16)
    lib = _load_v2()
    st = torch.cuda.current_stream(xb.device).cuda_stream
    err = lib.drakeyr_v2_region_sparse_ffn_b6_fwd(
        xb.data_ptr(), w_gate.data_ptr(), w_up.data_ptr(), w_down.data_ptr(),
        sel.data_ptr(), act.data_ptr(), out.data_ptr(), K, int(region_size), M, st,
    )
    if err != 0:
        raise RuntimeError(f"drakeyr_v2_region_sparse_ffn_b6_fwd err={err}")
    return out


@torch.no_grad()
def rot3_bf16_sm120(x3: torch.Tensor, R3, out: torch.Tensor | None = None) -> torch.Tensor:
    """Kernel 18: 128-bit coalesced GPU SO(3) rotation / inverse split on BF16 [3, ...]."""
    assert x3.is_cuda and x3.shape[0] == 3
    xb = x3.contiguous().to(torch.bfloat16)
    ob = out if out is not None else torch.empty_like(xb)
    M = xb.numel() // 3
    lib = _load_v2()
    st = torch.cuda.current_stream(xb.device).cuda_stream
    err = lib.drakeyr_v2_rot3_bf16(
        xb.data_ptr(), ob.data_ptr(),
        ctypes.c_float(float(R3[0][0])), ctypes.c_float(float(R3[0][1])), ctypes.c_float(float(R3[0][2])),
        ctypes.c_float(float(R3[1][0])), ctypes.c_float(float(R3[1][1])), ctypes.c_float(float(R3[1][2])),
        ctypes.c_float(float(R3[2][0])), ctypes.c_float(float(R3[2][1])), ctypes.c_float(float(R3[2][2])),
        M, st,
    )
    if err != 0:
        raise RuntimeError(f"drakeyr_v2_rot3_bf16 err={err}")
    return ob


class Sm120PartialRopeBF16Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        xb = x.contiguous()
        c = cos.contiguous().float()
        s = sin.contiguous().float()
        B, T, H, D = xb.shape
        assert D == 256 and xb.dtype == torch.bfloat16
        cos_batched = 1 if (c.numel() == B * T * 32 and B > 1) else 0
        out = torch.empty_like(xb)
        lib = _load_v2()
        st = torch.cuda.current_stream(xb.device).cuda_stream
        err = lib.drakeyr_v2_partial_rope_bf16(
            xb.data_ptr(), c.data_ptr(), s.data_ptr(), out.data_ptr(), B, T, H, 0, cos_batched, st
        )
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_partial_rope_bf16 fwd err={err}")
        ctx.save_for_backward(c, s)
        ctx.cos_batched = cos_batched
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        c, s = ctx.saved_tensors
        go = grad_out.contiguous().to(torch.bfloat16)
        B, T, H, _ = go.shape
        dx = torch.empty_like(go)
        lib = _load_v2()
        st = torch.cuda.current_stream(go.device).cuda_stream
        err = lib.drakeyr_v2_partial_rope_bf16(
            go.data_ptr(), c.data_ptr(), s.data_ptr(), dx.data_ptr(), B, T, H, 1, ctx.cos_batched, st
        )
        if err != 0:
            raise RuntimeError(f"drakeyr_v2_partial_rope_bf16 bwd err={err}")
        return dx, None, None


def partial_rope_sm120(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Kernel 19: Fused coalesced sm_120 BF16 NeoX Partial-RoPE (R=64 on D=256)."""
    return Sm120PartialRopeBF16Function.apply(x, cos, sin)
