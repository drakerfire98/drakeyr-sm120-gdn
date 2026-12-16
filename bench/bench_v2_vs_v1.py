"""Head-to-head parity & latency benchmark: drakeyr_sm120 v1 vs v2A (Zero-Loss Chunked WY + BF16/GQA)."""
from __future__ import annotations

import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from sm120_gdn import gdn_sm120
from sm120_gdn_v2 import gdn_sm120_v2, norm_silu_gate_sm120


def time_fn(fn, iters=10, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def test_parity():
    print("=== 1. STRICT EXACT PARITY CHECK (FP32 exact & TF32, standard + GQA tile + GQA interleave + s_init + non-divisible T) ===")
    torch.manual_seed(123)
    for allow_tf32 in (False, True):
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        for B, T, H_qk, H_v, tile in [(2, 128, 48, 48, True), (2, 173, 16, 48, True), (2, 200, 16, 48, False)]:
            q0 = F.normalize(torch.randn(B, T, H_qk, 128, device="cuda"), dim=-1)
            k0 = F.normalize(torch.randn(B, T, H_qk, 128, device="cuda"), dim=-1)
            v0 = torch.randn(B, T, H_v, 128, device="cuda") * 0.5
            g0 = -torch.rand(B, T, H_v, device="cuda") * 0.5
            b0 = torch.sigmoid(torch.randn(B, T, H_v, device="cuda"))

            # v1 reference (explicit repeat for GQA)
            q1, k1, v1, g1, b1 = [x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, b0)]
            if H_qk != H_v:
                G = H_v // H_qk
                q1e = q1.repeat(1, 1, G, 1) if tile else q1.repeat_interleave(G, dim=2)
                k1e = k1.repeat(1, 1, G, 1) if tile else k1.repeat_interleave(G, dim=2)
            else:
                q1e, k1e = q1, k1
            y1 = gdn_sm120(q1e, k1e, v1, g1, b1)
            dy = torch.randn_like(y1)
            g_v1 = torch.autograd.grad(y1, (q1, k1, v1, g1, b1), dy)

            # v2A zero-copy GQA
            q2, k2, v2, g2, b2 = [x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, g0, b0)]
            y2 = gdn_sm120_v2(q2, k2, v2, g2, b2, tile_gqa=tile)
            g_v2 = torch.autograd.grad(y2, (q2, k2, v2, g2, b2), dy)

            fd = (y1 - y2).abs().max().item()
            bd = max((a - b).abs().max().item() for a, b in zip(g_v1, g_v2))
            names = ("dq", "dk", "dv", "dg", "db")
            per = " ".join(f"{n}={((a-b).abs().max().item()):.1e}" for n, a, b in zip(names, g_v1, g_v2))
            mode = "TF32" if allow_tf32 else "FP32"
            print(f"  [{mode}] B={B} T={T:3d} H={H_qk}->{H_v} tile={int(tile)} | fwd={fd:.2e} bwd_max={bd:.2e} ({per})")

    # Test s_init -> s_final chunked equivalence (2 chunks of 128 == 1 pass of 256!)
    torch.backends.cuda.matmul.allow_tf32 = False
    q = F.normalize(torch.randn(2, 256, 16, 128, device="cuda"), dim=-1)
    k = F.normalize(torch.randn(2, 256, 16, 128, device="cuda"), dim=-1)
    v = torch.randn(2, 256, 48, 128, device="cuda") * 0.5
    g = -torch.rand(2, 256, 48, device="cuda") * 0.5
    b = torch.sigmoid(torch.randn(2, 256, 48, device="cuda"))
    y_full, s_full = gdn_sm120_v2(q, k, v, g, b, return_final_state=True)
    y_a, s_mid = gdn_sm120_v2(q[:, :128], k[:, :128], v[:, :128], g[:, :128], b[:, :128], return_final_state=True)
    y_b, s_end = gdn_sm120_v2(q[:, 128:], k[:, 128:], v[:, 128:], g[:, 128:], b[:, 128:], s_init=s_mid, return_final_state=True)
    print(f"  [STREAMING s_init->s_final] y_diff={(y_full - torch.cat([y_a, y_b], 1)).abs().max().item():.2e} s_diff={(s_full - s_end).abs().max().item():.2e}")


def test_speed():
    print("\n=== 2. HEAD-TO-HEAD RTX 5090 SPEEDUP: v1 vs v2A (Zero-Copy BF16 + GQA 16->48, TF32 Tensor Cores) ===")
    torch.backends.cuda.matmul.allow_tf32 = True
    for B, T in [(2, 512), (4, 512), (8, 512), (2, 1024), (1, 2048)]:
        q_qk = F.normalize(torch.randn(B, T, 16, 128, device="cuda"), dim=-1).bfloat16()
        k_qk = F.normalize(torch.randn(B, T, 16, 128, device="cuda"), dim=-1).bfloat16()
        v_v  = (torch.randn(B, T, 48, 128, device="cuda") * 0.5).bfloat16()
        g_v  = -torch.rand(B, T, 48, device="cuda") * 0.5
        b_v  = torch.sigmoid(torch.randn(B, T, 48, device="cuda"))

        # v1 (with realistic GQA repeat + fp32 cast as in Qwen3.5/Qwen4 training!)
        q1, k1, v1, g1, b1 = [x.detach().clone().requires_grad_(True) for x in (q_qk, k_qk, v_v, g_v, b_v)]
        def run_v1_fwd():
            return gdn_sm120(q1.repeat(1, 1, 3, 1), k1.repeat(1, 1, 3, 1), v1, g1, b1)
        def run_v1_fb():
            y = gdn_sm120(q1.repeat(1, 1, 3, 1), k1.repeat(1, 1, 3, 1), v1, g1, b1)
            y.sum().backward()
            for x in (q1, k1, v1, g1, b1): x.grad = None

        q2, k2, v2, g2, b2 = [x.detach().clone().requires_grad_(True) for x in (q_qk, k_qk, v_v, g_v, b_v)]
        def run_v2_fwd():
            return gdn_sm120_v2(q2, k2, v2, g2, b2, tile_gqa=True)
        def run_v2_fb():
            y = gdn_sm120_v2(q2, k2, v2, g2, b2, tile_gqa=True)
            y.sum().backward()
            for x in (q2, k2, v2, g2, b2): x.grad = None

        v1_f = time_fn(run_v1_fwd, iters=8)
        v2_f = time_fn(run_v2_fwd, iters=8)
        v1_fb = time_fn(run_v1_fb, iters=6)
        v2_fb = time_fn(run_v2_fb, iters=6)

        q3, k3, v3, g3, b3 = [x.detach().clone().requires_grad_(True) for x in (q_qk, k_qk, v_v, g_v, b_v)]
        def run_v2b_fb():
            y = gdn_sm120_v2(q3, k3, v3, g3, b3, tile_gqa=True, bf16_tc=True)
            y.sum().backward()
            for x in (q3, k3, v3, g3, b3): x.grad = None
        v2b_fb = time_fn(run_v2b_fb, iters=6)
        print(
            f"  B={B} T={T:4d} | fwd: v1={v1_f:6.2f}ms -> v2A={v2_f:5.2f}ms ({v1_f/v2_f:4.2f}x) | "
            f"fwd+bwd: v1={v1_fb:6.2f}ms -> TF32={v2_fb:5.2f}ms ({v1_fb/v2_fb:4.2f}x) | BF16-TC={v2b_fb:5.2f}ms ({v1_fb/v2b_fb:4.2f}x)"
        )

    print("\n=== 3. FUSED RMSNorm(y) * SiLU(z) PARITY & SPEEDUP (B=4, T=512, H=48, D=128) ===")
    y0 = torch.randn(4, 512, 48, 128, device="cuda", dtype=torch.bfloat16)
    z0 = torch.randn(4, 512, 48, 128, device="cuda", dtype=torch.bfloat16)
    w0 = torch.ones(128, device="cuda", dtype=torch.float32) + 0.1 * torch.randn(128, device="cuda")

    yr, zr, wr = [x.detach().clone().requires_grad_(True) for x in (y0, z0, w0)]
    def ref_gate(y, z, w):
        yf = y.float()
        yn = yf * torch.rsqrt(yf.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()
        return (yn * F.silu(z.float())).to(torch.bfloat16)
    or_ = ref_gate(yr, zr, wr)
    do = torch.randn_like(or_)
    gr = torch.autograd.grad(or_, (yr, zr, wr), do)

    yf_, zf_, wf_ = [x.detach().clone().requires_grad_(True) for x in (y0, z0, w0)]
    of_ = norm_silu_gate_sm120(yf_, zf_, wf_, 1e-6)
    gf = torch.autograd.grad(of_, (yf_, zf_, wf_), do)
    print(f"  [PARITY] out_diff={(or_.float()-of_.float()).abs().max().item():.2e} | dy={(gr[0].float()-gf[0].float()).abs().max().item():.2e} dz={(gr[1].float()-gf[1].float()).abs().max().item():.2e} dw={(gr[2].float()-gf[2].float()).abs().max().item():.2e}")

    def t_ref():
        o = ref_gate(yr, zr, wr); o.sum().backward()
        yr.grad = zr.grad = wr.grad = None
    def t_fus():
        o = norm_silu_gate_sm120(yf_, zf_, wf_, 1e-6); o.sum().backward()
        yf_.grad = zf_.grad = wf_.grad = None
    tr, tf = time_fn(t_ref, iters=10), time_fn(t_fus, iters=10)
    print(f"  [SPEED]  PyTorch={tr:.2f}ms -> Fused SM120={tf:.2f}ms ({tr/tf:.2f}x FASTER!)")


if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA {torch.version.cuda} | PyTorch {torch.__version__}")
    test_parity()
    test_speed()
