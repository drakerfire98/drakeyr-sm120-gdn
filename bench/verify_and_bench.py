"""Standalone parity + latency benchmark for drakeyr_sm120 GDN v1 vs pure-PyTorch reference."""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from sm120_gdn import gdn_sm120


def gdn_reference_recurrent(q, k, v, g, beta):
    """Exact pure-PyTorch FP32 reference Gated DeltaNet (D=128)."""
    B, T, H, D = q.shape
    scale = D ** -0.5
    S = q.new_zeros((B, H, D, D), dtype=torch.float32)
    ys = []
    for t in range(T):
        qt = q[:, t] * scale
        kt = k[:, t]
        vt = v[:, t]
        dec = torch.exp(g[:, t])[..., None, None]
        bt = beta[:, t][..., None]
        S = S * dec
        kv_mem = torch.einsum("bhij,bhi->bhj", S, kt)
        delta = (vt - kv_mem) * bt
        S = S + torch.einsum("bhi,bhj->bhij", kt, delta)
        yt = torch.einsum("bhij,bhi->bhj", S, qt)
        ys.append(yt)
    return torch.stack(ys, dim=1)


def bench_case(B: int, T: int, H: int = 48, D: int = 128, iters: int = 10):
    torch.manual_seed(42)
    q0 = F.normalize(torch.randn(B, T, H, D, device="cuda"), dim=-1)
    k0 = F.normalize(torch.randn(B, T, H, D, device="cuda"), dim=-1)
    v0 = torch.randn(B, T, H, D, device="cuda") * 0.5
    g0 = -torch.rand(B, T, H, device="cuda") * 0.5
    b0 = torch.sigmoid(torch.randn(B, T, H, device="cuda"))

    # 1) Exactness check vs pure-PyTorch reference (run at min(T, 256) so ref finishes quickly)
    T_chk = min(T, 256)
    qr, kr, vr, gr, br = [x[:, :T_chk].detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, b0)]
    y_ref = gdn_reference_recurrent(qr, kr, vr, gr, br)
    grads_ref = torch.autograd.grad(y_ref.sum(), (qr, kr, vr, gr, br))

    qs, ks, vs, gs, bs = [x[:, :T_chk].detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, b0)]
    y_sm = gdn_sm120(qs, ks, vs, gs, bs)
    grads_sm = torch.autograd.grad(y_sm.sum(), (qs, ks, vs, gs, bs))

    fwd_diff = (y_ref - y_sm).abs().max().item()
    bwd_diff = max((a - b).abs().max().item() for a, b in zip(grads_ref, grads_sm))

    # 2) Latency timing (fwd-only and fwd+bwd)
    for _ in range(3):
        _ = gdn_sm120(q0, k0, v0, g0, b0)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = gdn_sm120(q0, k0, v0, g0, b0)
    torch.cuda.synchronize()
    fwd_ms = (time.perf_counter() - t0) * 1000.0 / iters

    q1, k1, v1, g1, b1 = [x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, b0)]
    for _ in range(2):
        y = gdn_sm120(q1, k1, v1, g1, b1)
        y.sum().backward()
        for x in (q1, k1, v1, g1, b1): x.grad = None
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        y = gdn_sm120(q1, k1, v1, g1, b1)
        y.sum().backward()
        for x in (q1, k1, v1, g1, b1): x.grad = None
    torch.cuda.synchronize()
    fb_ms = (time.perf_counter() - t0) * 1000.0 / iters

    print(
        f"B={B} T={T:4d} H={H} D={D} | fwd_diff={fwd_diff:.2e} bwd_diff={bwd_diff:.2e} | "
        f"fwd={fwd_ms:6.2f}ms | fwd+bwd={fb_ms:6.2f}ms"
    )


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA {torch.version.cuda} | PyTorch {torch.__version__}")
    for B, T in [(2, 128), (2, 512), (4, 512), (2, 1024), (1, 2048)]:
        bench_case(B, T)


if __name__ == "__main__":
    main()
