"""Head-to-head parity & speed benchmarks for v2A++ online BF16 CE and v2B trig-cone sparse decode."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from sm120_gdn_v2 import (
    fused_lm_ce_backward_sm120,
    fused_lm_ce_backward_fp8_sm120,
    quant_fp8_e4m3_sm120,
    fp8_linear_sm120,
    rmsnorm_sm120,
    swiglu_sm120,
    conv4_silu_l2norm_sm120,
)
from v2b_rotational_pegging import (
    apply_rope_2d,
    trig_cone_sparse_decode_attn,
    dynamic_gdn_clutter_prune,
    dynamic_compressed_context_fold,
    MobiusRotationalTwist,
    BorrowedProjection,
)


def _ref_chunked_ce(rn: torch.Tensor, lm_head: torch.Tensor, tgt: torch.Tensor, weight: float = 1.0, chunk: int = 128) -> float:
    rn_det = rn[:, :-1, :].detach().requires_grad_(True)
    B, Tm1, D = rn_det.shape
    flat_h, flat_t = rn_det.reshape(B * Tm1, D), tgt.reshape(B * Tm1)
    N = B * Tm1
    tot = 0.0
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        l = F.cross_entropy(F.linear(flat_h[s:e], lm_head).float(), flat_t[s:e], reduction="sum")
        tot += float(l.item())
        (weight * l / N).backward()
    torch.autograd.backward([rn[:, :-1, :]], [rn_det.grad])
    return tot / N


def bench_online_ce(B: int = 4, T: int = 512, D: int = 2048, V: int = 248320, iters: int = 10):
    print(f"\n=== v2A++ Online BF16 CE vs PyTorch Chunked CE (B={B}, T={T}, D={D}, V={V}) ===")
    torch.manual_seed(42)
    rn0 = torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16) * 0.5
    lm_head = torch.randn(V, D, device="cuda", dtype=torch.bfloat16) * (D ** -0.5)
    tgt = torch.randint(0, V, (B, T - 1), device="cuda", dtype=torch.int64)

    r1 = rn0.clone().requires_grad_(True)
    l_ref = _ref_chunked_ce(r1, lm_head, tgt, chunk=128)
    g_ref = r1.grad.float().clone()

    r2 = rn0.clone().requires_grad_(True)
    l_v2 = fused_lm_ce_backward_sm120(r2, lm_head, tgt, chunk=256)
    g_v2 = r2.grad.float().clone()

    loss_diff = abs(l_ref - l_v2)
    grad_cos = F.cosine_similarity(g_ref.flatten(), g_v2.flatten(), dim=0).item()
    grad_max = (g_ref - g_v2).abs().max().item()
    print(f"  Parity: loss_ref={l_ref:.6f} vs v2={l_v2:.6f} (diff={loss_diff:.2e}) | grad_cos={grad_cos:.6f} | grad_max={grad_max:.2e}")

    def time_fn(fn):
        for _ in range(2):
            x = rn0.clone().requires_grad_(True)
            fn(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            x = rn0.clone().requires_grad_(True)
            fn(x)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

    ms_ref = time_fn(lambda x: _ref_chunked_ce(x, lm_head, tgt, chunk=128))
    ms_v2 = time_fn(lambda x: fused_lm_ce_backward_sm120(x, lm_head, tgt, chunk=256))
    w8_lm, sw_lm = quant_fp8_e4m3_sm120(lm_head)
    w8_lm_t_c = w8_lm.t().contiguous()
    r3 = rn0.clone().requires_grad_(True)
    l_fp8 = fused_lm_ce_backward_fp8_sm120(r3, w8_lm, w8_lm_t_c, sw_lm, tgt, chunk=256)
    g_fp8 = r3.grad.float().clone()
    ms_fp8 = time_fn(lambda x: fused_lm_ce_backward_fp8_sm120(x, w8_lm, w8_lm_t_c, sw_lm, tgt, chunk=256))
    fp8_gcos = F.cosine_similarity(g_ref.flatten(), g_fp8.flatten(), dim=0).item()
    print(f"  Speed:  PyTorch chunk=128 = {ms_ref:.2f} ms | v2A++ BF16 = {ms_v2:.2f} ms ({ms_ref/ms_v2:.2f}x) | v2A+++ FP8 = {ms_fp8:.2f} ms ({ms_ref/ms_fp8:.2f}x FASTER!, loss_diff={abs(l_ref-l_fp8):.2e}, grad_cos={fp8_gcos:.6f})")

    # Fused Blackwell FP8 Linear vs BF16 Linear (fwd+bwd with cached step weight)
    x_lin = torch.randn(B, T, 2048, device="cuda", dtype=torch.bfloat16)
    w_lin = torch.randn(6144, 2048, device="cuda", dtype=torch.bfloat16) * 0.02
    go_lin = torch.randn(B, T, 6144, device="cuda", dtype=torch.bfloat16)
    w_cache = []
    xl1, wl1 = x_lin.clone().requires_grad_(True), w_lin.clone().requires_grad_(True)
    (F.linear(xl1, wl1) * go_lin).sum().backward()
    xl2, wl2 = x_lin.clone().requires_grad_(True), w_lin.clone().requires_grad_(True)
    (fp8_linear_sm120(xl2, wl2, w_cache) * go_lin).sum().backward()
    print(f"  FP8 Linear parity: dx_cos={F.cosine_similarity(xl1.grad.float().flatten(), xl2.grad.float().flatten(), dim=0).item():.6f} | dw_cos={F.cosine_similarity(wl1.grad.float().flatten(), wl2.grad.float().flatten(), dim=0).item():.6f}")
    def _tlin(fn):
        for _ in range(3): fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(25): fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / 25
    ms_l_bf = _tlin(lambda: (F.linear(x_lin.clone().requires_grad_(True), w_lin) * go_lin).sum().backward())
    ms_l_f8 = _tlin(lambda: (fp8_linear_sm120(x_lin.clone().requires_grad_(True), w_lin, w_cache) * go_lin).sum().backward())
    print(f"  FP8 Linear (fwd+dx, 2048->6144): BF16={ms_l_bf:.3f}ms vs SM120-FP8={ms_l_f8:.3f}ms -> {ms_l_bf/ms_l_f8:.2f}x")


@torch.no_grad()
def bench_v2b_trig_cone(iters: int = 20):
    print("\n=== v2B Trig RoPE Cone Sparse Decode vs Dense Attention ===")
    B, H, H_kv, D, R = 1, 16, 4, 256, 64
    G = H // H_kv
    for T_k in (2048, 4096, 8192, 16384):
        torch.manual_seed(7)
        # Smooth block-coherent keys + 4 attention sink tokens (realistic long-ctx KV distribution)
        k_pre = torch.randn(B, H_kv, T_k, D, device="cuda", dtype=torch.bfloat16) * 0.25
        for blk in range(0, T_k, 64):
            topic = torch.randn(B, H_kv, 1, D, device="cuda", dtype=torch.bfloat16) * 0.7
            k_pre[:, :, blk : blk + 64] += topic
        k_pre[:, :, :4] *= 3.0
        v_cache = torch.randn(B, H_kv, T_k, D, device="cuda", dtype=torch.bfloat16)

        inv_freq = 1.0 / (10000000.0 ** (torch.arange(0, R, 2, device="cuda", dtype=torch.float32) / R))
        pos = torch.arange(T_k, device="cuda", dtype=torch.float32)
        ang = torch.outer(pos, inv_freq)
        cos_tok = ang.cos()[None, None].to(torch.bfloat16)
        sin_tok = ang.sin()[None, None].to(torch.bfloat16)

        q_pre = k_pre[:, :, 512:513].repeat_interleave(G, dim=1) + torch.randn(B, H, 1, D, device="cuda", dtype=torch.bfloat16) * 0.15
        q_rot = apply_rope_2d(q_pre, cos_tok[:, :, -1:], sin_tok[:, :, -1:])

        # Dense reference
        k_rot = apply_rope_2d(k_pre, cos_tok, sin_tok).repeat_interleave(G, dim=1)
        v_exp = v_cache.repeat_interleave(G, dim=1)
        out_dense = F.scaled_dot_product_attention(q_rot, k_rot, v_exp)

        out_sparse, kept = trig_cone_sparse_decode_attn(
            q_rot, k_pre, v_cache, cos_tok, sin_tok, blk_size=64, keep_top_k=8, pin_sink_blocks=1, pin_local_blocks=2,
        )
        cos_sim = F.cosine_similarity(out_dense.float().flatten(), out_sparse.float().flatten(), dim=0).item()
        max_err = (out_dense.float() - out_sparse.float()).abs().max().item()

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            kr = apply_rope_2d(k_pre, cos_tok, sin_tok).repeat_interleave(G, dim=1)
            _ = F.scaled_dot_product_attention(q_rot, kr, v_cache.repeat_interleave(G, dim=1))
        torch.cuda.synchronize()
        ms_dense = (time.perf_counter() - t0) * 1000.0 / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = trig_cone_sparse_decode_attn(q_rot, k_pre, v_cache, cos_tok, sin_tok, blk_size=64, keep_top_k=8)
        torch.cuda.synchronize()
        ms_sparse = (time.perf_counter() - t0) * 1000.0 / iters

        print(f"  T={T_k:4d} | kept={kept*100:5.1f}% | out_cos={cos_sim:.5f} | max_err={max_err:.4f} | dense={ms_dense:.3f}ms vs sparse={ms_sparse:.3f}ms")

    # Quick GDN volatile-head clutter prune sanity check
    S = torch.randn(1, 48, 128, 128, device="cuda") * 0.05
    S[:, 24:, :64, :] *= 1e-4
    S_pruned, pruned_frac = dynamic_gdn_clutter_prune(S, list(range(24, 48)), energy_eps=1e-3)
    pegged_diff = (S[:, :24] - S_pruned[:, :24]).abs().max().item()
    print(f"  GDN Clutter Prune: volatile_pruned={pruned_frac*100:.1f}% | pegged_head_drift={pegged_diff:.1e}")

    # Compressed context fold + Mobius twist + Borrowed projection checks
    k_f, v_f = dynamic_compressed_context_fold(k_pre, v_cache, torch.zeros((1, H_kv, T_k // 64), device="cuda", dtype=torch.bool), blk_size=64, fold_slots=4)
    mob = MobiusRotationalTwist(2048).cuda()
    bor = BorrowedProjection(2048).cuda()
    hx = torch.randn(4, 512, 2048, device="cuda", dtype=torch.bfloat16)
    hm = mob(hx)
    hb = bor(hx)
    print(f"  v2B Fold & Mobius: folded_kv={list(k_f.shape)} | mobius_norm_ratio={(hm.float().norm()/hx.float().norm()).item():.4f} | borrowed_ok={tuple(hb.shape)}")


def bench_fused_block_ops(B: int = 4, T: int = 512, iters: int = 20):
    print(f"\n=== v2A++ Fused Block Ops vs PyTorch (B={B}, T={T}) ===")
    torch.manual_seed(123)

    # 1) RMSNorm (D=2048)
    x0 = torch.randn(B, T, 2048, device="cuda", dtype=torch.bfloat16)
    w0 = torch.randn(2048, device="cuda", dtype=torch.float32) * 0.2 + 1.0
    g_out = torch.randn_like(x0)

    def ref_rms(x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * w).to(x.dtype)

    x1, w1 = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    y1 = ref_rms(x1, w1)
    (y1 * g_out).sum().backward()
    x2, w2 = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    y2 = rmsnorm_sm120(x2, w2, 1e-6)
    (y2 * g_out).sum().backward()
    print(f"  RMSNorm parity: fwd_max={(y1-y2).abs().max().item():.2e} | dx_cos={F.cosine_similarity(x1.grad.float().flatten(), x2.grad.float().flatten(), dim=0).item():.6f} | dw_cos={F.cosine_similarity(w1.grad.flatten(), w2.grad.flatten(), dim=0).item():.6f}")

    # 2) SwiGLU (6144)
    gt0 = torch.randn(B, T, 6144, device="cuda", dtype=torch.bfloat16)
    up0 = torch.randn(B, T, 6144, device="cuda", dtype=torch.bfloat16)
    gs = torch.randn_like(gt0)
    g1, u1 = gt0.clone().requires_grad_(True), up0.clone().requires_grad_(True)
    s1 = F.silu(g1.float()).to(g1.dtype) * u1
    (s1 * gs).sum().backward()
    g2, u2 = gt0.clone().requires_grad_(True), up0.clone().requires_grad_(True)
    s2 = swiglu_sm120(g2, u2)
    (s2 * gs).sum().backward()
    print(f"  SwiGLU parity:  fwd_max={(s1-s2).abs().max().item():.2e} | dg_cos={F.cosine_similarity(g1.grad.float().flatten(), g2.grad.float().flatten(), dim=0).item():.6f} | du_cos={F.cosine_similarity(u1.grad.float().flatten(), u2.grad.float().flatten(), dim=0).item():.6f}")

    # 3) Conv4 + SiLU + Q/K L2-norm (10240)
    qkv0 = torch.randn(B, T, 10240, device="cuda", dtype=torch.bfloat16) * 0.5
    cw0 = torch.randn(10240, 4, device="cuda", dtype=torch.float32) * 0.25
    dqo = torch.randn(B, T, 16, 128, device="cuda", dtype=torch.bfloat16)
    dko = torch.randn(B, T, 16, 128, device="cuda", dtype=torch.bfloat16)
    dvo = torch.randn(B, T, 48, 128, device="cuda", dtype=torch.bfloat16)

    def ref_conv(qkv, cw):
        qt = F.pad(qkv.float().transpose(1, 2), (3, 0))
        qc = F.silu(F.conv1d(qt, cw.unsqueeze(1), groups=10240).transpose(1, 2))
        q = qc[..., :2048].view(B, T, 16, 128)
        k = qc[..., 2048:4096].view(B, T, 16, 128)
        v = qc[..., 4096:].view(B, T, 48, 128)
        q = (q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
        k = (k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
        return q, k, v.to(torch.bfloat16)

    c1, w_c1 = qkv0.clone().requires_grad_(True), cw0.clone().requires_grad_(True)
    qr1, kr1, vr1 = ref_conv(c1, w_c1)
    (qr1 * dqo).sum().add((kr1 * dko).sum()).add((vr1 * dvo).sum()).backward()

    c2, w_c2 = qkv0.clone().requires_grad_(True), cw0.clone().requires_grad_(True)
    qr2, kr2, vr2 = conv4_silu_l2norm_sm120(c2, w_c2, 16, 48, 1e-6)
    (qr2 * dqo).sum().add((kr2 * dko).sum()).add((vr2 * dvo).sum()).backward()
    print(f"  Conv4L2 parity: q_max={(qr1-qr2).abs().max().item():.2e} v_max={(vr1-vr2).abs().max().item():.2e} | dqkv_cos={F.cosine_similarity(c1.grad.float().flatten(), c2.grad.float().flatten(), dim=0).item():.6f} | dw_cos={F.cosine_similarity(w_c1.grad.flatten(), w_c2.grad.flatten(), dim=0).item():.6f}")

    def tm(fn):
        for _ in range(3): fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters): fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

    def _run_pair(fn, args, grads):
        a = [t.clone().requires_grad_(True) for t in args]
        out = fn(*a)
        outs = out if isinstance(out, tuple) else (out,)
        loss = sum((o * g).sum() for o, g in zip(outs, grads))
        loss.backward()

    m_r1 = tm(lambda: _run_pair(ref_rms, (x0, w0), (g_out,)))
    m_r2 = tm(lambda: _run_pair(lambda x, w: rmsnorm_sm120(x, w, 1e-6), (x0, w0), (g_out,)))
    m_s1 = tm(lambda: _run_pair(lambda g, u: F.silu(g.float()).to(g.dtype) * u, (gt0, up0), (gs,)))
    m_s2 = tm(lambda: _run_pair(swiglu_sm120, (gt0, up0), (gs,)))
    m_c1 = tm(lambda: _run_pair(ref_conv, (qkv0, cw0), (dqo, dko, dvo)))
    m_c2 = tm(lambda: _run_pair(lambda q, w: conv4_silu_l2norm_sm120(q, w, 16, 48, 1e-6), (qkv0, cw0), (dqo, dko, dvo)))
    print(f"  Speed RMSNorm:  PyTorch={m_r1:.3f}ms vs SM120={m_r2:.3f}ms -> {m_r1/m_r2:.2f}x")
    print(f"  Speed SwiGLU:   PyTorch={m_s1:.3f}ms vs SM120={m_s2:.3f}ms -> {m_s1/m_s2:.2f}x")
    print(f"  Speed Conv4L2:  PyTorch={m_c1:.3f}ms vs SM120={m_c2:.3f}ms -> {m_c1/m_c2:.2f}x")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ce", action="store_true")
    ap.add_argument("--skip-ops", action="store_true")
    ap.add_argument("--skip-v2b", action="store_true")
    args = ap.parse_args()
    if not args.skip_ce:
        bench_online_ce()
    if not args.skip_ops:
        bench_fused_block_ops()
    if not args.skip_v2b:
        bench_v2b_trig_cone()
