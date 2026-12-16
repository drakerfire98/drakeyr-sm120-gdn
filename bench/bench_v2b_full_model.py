"""4-way live head-to-head RTX 5090 showdown: v2A+++ FP8 vs v2B-FastOpt (Multi-Peg + ckpt=half) vs v2B-Joint24 vs v2B-Borrow."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT.parents[1]))

from sm120_gdn_v2 import (
    gdn_sm120_v2, norm_silu_gate_sm120, fused_lm_ce_backward_fp8_sm120,
    quant_fp8_e4m3_sm120, fp8_linear_sm120, rmsnorm_sm120, swiglu_sm120,
    conv4_silu_l2norm_sm120, Sm120BF16AdamW,
)
from v2b_rotational_pegging import MultiPeggedPinManager, BorrowedQKAdapter
import ple_nonchoke_healer as nh

YURI_BF16 = Path(r"C:\Users\neoga\Desktop\Qwen4-35B-DIY\distill-2b\branches\yuri-3b\yuri-3b-ple-v2a-bf16")
YURI_PLE  = Path(r"C:\Users\neoga\Desktop\Qwen4-35B-DIY\distill-2b\branches\yuri-3b\yuri_ple_v2a_blk1.safetensors")
QWEN4_DIR = Path(r"C:\Users\neoga\Desktop\Qwen4-35B-DIY\branches\yuri\yuri-bf16")
HEAL_BIN  = Path(r"C:\Users\neoga\Desktop\Qwen4-35B-DIY\distill-2b\caches\heal_corpus_36m.bin")
VAL_BIN   = Path(r"C:\Users\neoga\Desktop\Qwen4-35B-DIY\distill-2b\caches\heal_val_256k.bin")
KD_PATH   = Path(r"C:\Users\neoga\Desktop\Qwen4-35B-DIY\distill-2b\caches\yuri_pilot.kd")
CHART_JS  = Path(r"C:\Users\neoga\Desktop\Qwen4-35B-DIY\distill-2b\caches\yuri_33m_v2b_chart.json")


def run_mode(
    name: str,
    model,
    ple_mod,
    ple_tbl,
    heal_train,
    heal_val,
    heal_val_rows,
    kd_train,
    kd_tr_rows,
    kd_val,
    kd_val_rows,
    chart: dict,
    *,
    active_blocks: list[int],
    batch_size: int = 8,
    n_heal_mb: int = 3,
    n_kd_mb: int = 2,
    ckpt_mode: str = "full",
    use_bf16_adamw: bool = True,
    use_multi_peg: bool = True,
    borrow_pairs: tuple[tuple[int, int], ...] = (),
    grad_from_override: int | None = None,
    steps: int = 16,
    lr: float = 1.5e-5,
):
    print(f"\n================ {name} ================", flush=True)
    torch.manual_seed(101)
    np.random.seed(101)
    fp8_cache: dict[int, list] = {}
    active_set = set(active_blocks)
    donor_to_recv = dict(borrow_pairs)
    recv_to_donor = {r: d for d, r in borrow_pairs}
    borrow_adapters = {r: BorrowedQKAdapter(16, 128).cuda() for r in recv_to_donor}
    reset_box = [None]
    attention_box = [None]

    def _lin(x: torch.Tensor, w: torch.Tensor, is_active: bool) -> torch.Tensor:
        if torch.is_grad_enabled():
            if is_active:
                return fp8_linear_sm120(x, w, fp8_cache.setdefault(id(w), []))
            # Lean FP8 on frozen layers: no persistent w8_t_c needed if no grad, or standard BF16 F.linear!
            return F.linear(x, w)
        return F.linear(x, w)

    def _gdn_fwd(blk, x: torch.Tensor, is_active: bool, donor_qk=None, adapter=None, want_qk: bool = False):
        B, T, _ = x.shape
        h = rmsnorm_sm120(x, blk.attn_norm, nh.cm_bf16.EPS)
        z = _lin(h, blk.attn_gate, is_active).view(B, T, 48, 128)
        beta = torch.sigmoid(F.linear(h, blk.ssm_beta).float())
        alpha = F.linear(h, blk.ssm_alpha).float()
        g = F.softplus(alpha + blk.ssm_dt_bias.float()) * blk.ssm_a.float()

        if donor_qk is not None and adapter is not None:
            # Borrowed Compute: skip Q/K projection + conv + L2-norm, compute V-only (40% less qkv!) + O(D) twist!
            v_lin = _lin(h, blk.attn_qkv[4096:], is_active)
            vt = F.pad(v_lin.float().transpose(1, 2), (3, 0))
            vc = F.silu(F.conv1d(vt, blk.ssm_conv1d[4096:].float().unsqueeze(1), groups=6144).transpose(1, 2))
            v = vc.view(B, T, 48, 128).to(torch.bfloat16)
            q, k = adapter(donor_qk[0], donor_qk[1])
        else:
            qkv = _lin(h, blk.attn_qkv, is_active)
            q, k, v = conv4_silu_l2norm_sm120(qkv, blk.ssm_conv1d, 16, 48, nh.cm_bf16.EPS)

        y = gdn_sm120_v2(q, k, v, g, beta, reset_mask=reset_box[0], tile_gqa=(blk.repeat_mode == "tile"))
        y_n = norm_silu_gate_sm120(y, z, blk.ssm_norm, nh.cm_bf16.EPS)
        x = x + _lin(y_n.reshape(B, T, 6144), blk.ssm_out, is_active)
        hf = rmsnorm_sm120(x, blk.post_attention_norm, nh.cm_bf16.EPS)
        ff_act = swiglu_sm120(_lin(hf, blk.ffn_gate, is_active), _lin(hf, blk.ffn_up, is_active))
        out = x + _lin(ff_act, blk.ffn_down, is_active)
        return (out, q, k) if want_qk else out

    def _qsa_fwd(blk, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, is_active: bool):
        B, T, _ = x.shape
        h = rmsnorm_sm120(x, blk.attn_norm, nh.cm_bf16.EPS)
        qg = _lin(h, blk.attn_q, is_active).view(B, T, 24, 2, 256)
        q = rmsnorm_sm120(qg[:, :, :, 0, :], blk.attn_q_norm, nh.cm_bf16.EPS)
        gate = qg[:, :, :, 1, :].reshape(B, T, 6144)
        k = rmsnorm_sm120(F.linear(h, blk.attn_k).view(B, T, 4, 256), blk.attn_k_norm, nh.cm_bf16.EPS)
        v = F.linear(h, blk.attn_v).view(B, T, 4, 256)
        q = nh.cm_bf16.apply_partial_rope(q, cos, sin, neox=blk.rope_neox)
        k = nh.cm_bf16.apply_partial_rope(k, cos, sin, neox=blk.rope_neox)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=attention_box[0], is_causal=attention_box[0] is None, enable_gqa=True, scale=256.0 ** -0.5,
        ).transpose(1, 2).reshape(B, T, 6144)
        x = x + _lin(out * torch.sigmoid(gate.float()).to(out.dtype), blk.attn_output, is_active)
        hf = rmsnorm_sm120(x, blk.post_attention_norm, nh.cm_bf16.EPS)
        ff_act = swiglu_sm120(_lin(hf, blk.ffn_gate, is_active), _lin(hf, blk.ffn_up, is_active))
        return x + _lin(ff_act, blk.ffn_down, is_active)

    def fwd(inp: torch.Tensor, ple_emb: torch.Tensor, grad_from: int, training: bool):
        _, T = inp.shape
        reset_box[0] = nh.build_doc_reset_mask(inp)
        pos, attention_box[0] = nh.build_doc_pos_and_mask(reset_box[0])
        freqs = pos.unsqueeze(-1) * model.inv_freq
        cos, sin = freqs.cos().unsqueeze(2), freqs.sin().unsqueeze(2)
        x = F.embedding(inp, model.token_embd)
        saved_qk: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for l in range(24):
            blk = model.blocks[l]
            is_act = l in active_set
            want_qk = l in donor_to_recv
            dqk = saved_qk.get(recv_to_donor[l]) if l in recv_to_donor else None
            adp = borrow_adapters.get(l)
            if l < grad_from or not training:
                with torch.no_grad():
                    if l % 4 == 3:
                        x = _qsa_fwd(blk, x, cos, sin, False)
                    else:
                        res = _gdn_fwd(blk, x, False, donor_qk=dqk, adapter=adp, want_qk=want_qk)
                        if want_qk:
                            x, qd, kd = res
                            saved_qk[l] = (qd, kd)
                        else:
                            x = res
                    if l == 1:
                        x = ple_mod(x, ple_emb)
                if training and l + 1 == grad_from:
                    x = x.detach().requires_grad_(True)
            else:
                use_ckpt = (
                    (ckpt_mode == "full")
                    or (ckpt_mode == "gdn_only" and (l % 4 != 3))
                    or (ckpt_mode == "half" and (l % 2 == 0))
                )
                if l % 4 == 3:
                    x = checkpoint(lambda t, c, s, b=blk, a=is_act: _qsa_fwd(b, t, c, s, a), x, cos, sin, use_reentrant=False) if use_ckpt else _qsa_fwd(blk, x, cos, sin, is_act)
                elif want_qk:
                    if use_ckpt:
                        x, qd, kd = checkpoint(lambda t, b=blk, a=is_act: _gdn_fwd(b, t, a, None, None, True), x, use_reentrant=False)
                    else:
                        x, qd, kd = _gdn_fwd(blk, x, is_act, None, None, True)
                    saved_qk[l] = (qd, kd)
                elif dqk is not None:
                    if use_ckpt:
                        x = checkpoint(lambda t, q0, k0, b=blk, a=is_act, ad=adp: _gdn_fwd(b, t, a, (q0, k0), ad, False), x, dqk[0], dqk[1], use_reentrant=False)
                    else:
                        x = _gdn_fwd(blk, x, is_act, dqk, adp, False)
                else:
                    x = checkpoint(lambda t, b=blk, a=is_act: _gdn_fwd(b, t, a, None, None, False), x, use_reentrant=False) if use_ckpt else _gdn_fwd(blk, x, is_act, None, None, False)
                if l == 1:
                    x = ple_mod(x, ple_emb)
        return rmsnorm_sm120(x, model.output_norm, nh.cm_bf16.EPS)

    @torch.no_grad()
    def quick_eval(tag: str):
        reset_box[0] = None
        h_ce, h_n = 0.0, 0
        for b0 in range(0, 32, 4):
            seq = torch.from_numpy(heal_val[b0 : b0 + 4].astype(np.int64)).to("cuda")
            pe = torch.cat([ple_tbl.gather_packed_gpu(heal_val_rows[b0 + j]) for j in range(4)], dim=0)
            rn = fwd(seq, pe, 24, False)
            fh, ft = rn[:, :-1, :].reshape(-1, 2048), nh._document_targets(seq).reshape(-1)
            for s in range(0, len(ft), 256):
                e = min(s + 256, len(ft))
                h_ce += F.cross_entropy(F.linear(fh[s:e], model.output).float(), ft[s:e], reduction="sum").item()
            h_n += int((ft != -100).sum().item())
        k_ce, k_n = 0.0, 0
        for rec, r_idx in zip(kd_val, kd_val_rows):
            _, _, p_ids, g_ids, _, _ = rec
            P, G = len(p_ids), len(g_ids)
            seq = np.concatenate([p_ids, g_ids[:-1]])
            rn = fwd(torch.from_numpy(seq).unsqueeze(0).to("cuda"), ple_tbl.gather_packed_gpu(r_idx[:len(seq)]), 24, False)
            h, gt = rn[0, P - 1 : P - 1 + G, :], torch.from_numpy(g_ids).to("cuda")
            for s in range(0, G, 256):
                e = min(s + 256, G)
                k_ce += F.cross_entropy(F.linear(h[s:e], model.output).float(), gt[s:e], reduction="sum").item()
                k_n += (e - s)
        hc, kc = h_ce / h_n, k_ce / k_n
        print(f"  [{tag}] heal_val={hc:.4f}(ppl={math.exp(hc):.2f}) | kd_val={kc:.4f}(ppl={math.exp(kc):.2f})", flush=True)
        return hc, kc

    # Build optimizer (BF16-state sm_120 AdamW vs standard FP32 AdamW)
    for p in model.parameters():
        p.requires_grad_(False)
    bf16_params, fp32_params = [], []
    for p in ple_mod.parameters():
        p.requires_grad_(True)
        (bf16_params if p.dtype == torch.bfloat16 else fp32_params).append(p)
    for ad in borrow_adapters.values():
        for p in ad.parameters():
            p.requires_grad_(True)
            fp32_params.append(p)
    if 23 in active_set:
        model.output_norm.requires_grad_(True)
        fp32_params.append(model.output_norm)
    for l in active_blocks:
        for p in model.blocks[l].parameters():
            p.requires_grad_(True)
            (bf16_params if p.dtype == torch.bfloat16 else fp32_params).append(p)

    if use_bf16_adamw:
        opt = Sm120BF16AdamW(
            [{"params": bf16_params, "lr": lr, "weight_decay": 0.01}],
            [{"params": fp32_params, "lr": lr * 0.6, "weight_decay": 0.0}],
        )
        master_map = opt.master_map
    else:
        masters = [(p, p.detach().float().clone().requires_grad_(True)) for p in bf16_params]
        opt = torch.optim.AdamW(
            [{"params": [m for _, m in masters], "lr": lr, "weight_decay": 0.01},
             {"params": fp32_params, "lr": lr * 0.6, "weight_decay": 0.0}],
            betas=(0.9, 0.95),
        )
        master_map = {id(p): m for p, m in masters}

    peg_mgr = MultiPeggedPinManager(model, chart, top_k_per_qsa=4, min_sink=0.20) if use_multi_peg else None
    if peg_mgr is not None:
        print(f"  [MULTI-PEG] Protected QSA peg heads across layers: {peg_mgr.summary}", flush=True)

    w8_lm, sw_lm = quant_fp8_e4m3_sm120(model.output)
    w8_lm_t_c = w8_lm.t().contiguous()

    h0, k0 = quick_eval("BEFORE")
    grad_from = grad_from_override if grad_from_override is not None else (0 if (0 in active_set) else 1)

    # Pre-warm 1 batch from pipe so step timing measures true steady-state GPU + pipe overlap
    pipe = nh.AsyncPLERingPipe(ple_tbl, heal_train, batch_size=batch_size, chunk_blocks=512, seed=101, mmap_gguf=None, num_workers=2)
    try:
        _ = pipe.next_batch("cuda")
    except BaseException:
        pipe.close()
        raise
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    tot_heal, tot_kd = 0, 0
    kd_idx = 0

    try:
        for step in range(1, steps + 1):
            for _ in range(n_heal_mb):
                b_seq, b_ple = pipe.next_batch("cuda")
                try:
                    rn = fwd(b_seq, b_ple, grad_from, True)
                    fused_lm_ce_backward_fp8_sm120(rn, w8_lm, w8_lm_t_c, sw_lm, nh._document_targets(b_seq), weight=1.0 / n_heal_mb, chunk=256)
                finally:
                    reset_box[0] = None
                tot_heal += int(b_seq.numel())

            if n_kd_mb > 0:
                kd_b, rows_b = [], []
                for _ in range(n_kd_mb):
                    ki = kd_idx % len(kd_train)
                    kd_idx += 1
                    kd_b.append(kd_train[ki])
                    rows_b.append(kd_tr_rows[ki])
                    tot_kd += len(kd_train[ki][2]) + len(kd_train[ki][3])
                seqs = [np.concatenate([r[2], r[3][:-1]]) for r in kd_b]
                T_max = max(len(s) for s in seqs)
                inp_k = torch.full((n_kd_mb, T_max), nh.PAD_EOS_PLE, dtype=torch.int64, device="cuda")
                ple_k = torch.zeros((n_kd_mb, T_max, 2048), dtype=torch.bfloat16, device="cuda")
                for i, (s, ri) in enumerate(zip(seqs, rows_b)):
                    L = len(s)
                    inp_k[i, :L] = torch.from_numpy(s).to("cuda", non_blocking=True)
                    ple_k[i, :L] = ple_tbl.gather_packed_gpu(ri[:L])[0]
                reset_box[0] = None
                rn_k = fwd(inp_k, ple_k, grad_from, True)
                rn_det = rn_k.detach().requires_grad_(True)
                kd_w = 0.85 / n_kd_mb
                for i, rec in enumerate(kd_b):
                    _, _, p_ids, g_ids, t_ids, t_lps = rec
                    P, G = len(p_ids), len(g_ids)
                    li = nh.topk_kd_loss(
                        rn_det[i, P - 1 : P - 1 + G, :], model.output,
                        torch.from_numpy(g_ids).to("cuda", non_blocking=True),
                        torch.from_numpy(t_ids).to("cuda", non_blocking=True),
                        torch.from_numpy(t_lps).to("cuda", non_blocking=True),
                    )
                    (kd_w * li).backward()
                torch.autograd.backward([rn_k], [rn_det.grad])

            if use_bf16_adamw:
                opt.step(max_grad_norm=1.0)
            else:
                for p, m in masters:
                    m.grad = p.grad.float() if p.grad is not None else None
                    p.grad = None
                torch.nn.utils.clip_grad_norm_([m for _, m in masters] + fp32_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for p, m in masters:
                        p.data.copy_(m.to(torch.bfloat16))
            if peg_mgr is not None:
                peg_mgr.restore_pins(master_map)
            fp8_cache.clear()

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        pk = torch.cuda.max_memory_allocated() / 1e9
        h1, k1 = quick_eval("AFTER")
        print(f"  >>> RESULT [{name}]: heal={tot_heal/dt:.0f} tok/s | TOTAL={(tot_heal+tot_kd)/dt:.0f} tok/s | peak={pk:.2f}GB | wall={dt:.1f}s | d_heal={h1-h0:+.4f} d_kd={k1-k0:+.4f}", flush=True)
    finally:
        pipe.close()
        fp8_cache.clear()
        borrow_adapters.clear()
        del opt, w8_lm, w8_lm_t_c
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Compare v2B training modes on a matched single-tap model")
    parser.add_argument("--model", type=Path, default=YURI_BF16)
    parser.add_argument("--ple1", type=Path, default=YURI_PLE)
    parser.add_argument("--qwen4", type=Path, default=QWEN4_DIR)
    parser.add_argument("--chart", type=Path, default=CHART_JS)
    parser.add_argument("--heal-bin", type=Path, default=HEAL_BIN)
    parser.add_argument("--val-bin", type=Path, default=VAL_BIN)
    parser.add_argument("--kd", type=Path, default=KD_PATH)
    args = parser.parse_args()
    missing = [f"--{name.replace('_','-')} {path}" for name, path in vars(args).items() if not path.exists()]
    if missing:
        parser.error("Supply matching benchmark inputs. Missing " + ", ".join(missing))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    chart = json.loads(args.chart.read_text(encoding="utf-8"))
    heal_train = np.fromfile(args.heal_bin, dtype=np.uint32).reshape(-1, 512)
    heal_val = np.fromfile(args.val_bin, dtype=np.uint32).reshape(-1, 512)
    _, all_kd, _ = nh.load_kd_filtered(str(args.kd), strip_asterisk=False)
    if len(all_kd) <= 32 or len(heal_val) < 32:
        parser.error("Need more than 32 KD records and at least 32 validation blocks")
    perm = np.random.RandomState(77).permutation(len(all_kd))
    kd_val = [all_kd[i] for i in perm[:32]]
    kd_train = [all_kd[i] for i in perm[32:]]

    ple_tbl = nh.CPUPLEHashTable(args.qwen4)
    heal_val_rows = [ple_tbl.hash_rows(heal_val[i]) for i in range(32)]
    kd_val_rows = [ple_tbl.hash_rows(np.concatenate([r[2], r[3][:-1]])) for r in kd_val]
    kd_tr_rows = [ple_tbl.hash_rows(np.concatenate([r[2], r[3][:-1]])) for r in kd_train]
    ple_tbl.build_packed_cache(heal_val_rows + kd_val_rows + kd_tr_rows)

    model = nh.cm_bf16.CloudModelBF16(args.model, device="cuda", repeat_mode="tile", gdn_mode="chunked", rope_neox=True, chunk_size=32, use_checkpoint=True)
    ple_mod = nh.NativeUnchokedPLE(args.qwen4, init_scale=0.50, device="cuda")
    ple_mod.load_state_dict({k: v.to("cuda") for k, v in load_file(str(args.ple1)).items()})
    base_snap = nh.snapshot_ple_all(model, {1: ple_mod})

    configs = [
        ("2_v2B_FastOpt_MultiPeg (B=8, 12-act, ckpt=gdn_only, BF16-AdamW!)",
         dict(active_blocks=list(range(12, 24)), batch_size=8, n_heal_mb=3, n_kd_mb=2, ckpt_mode="gdn_only", use_bf16_adamw=True, use_multi_peg=True, borrow_pairs=())),
        ("3_v2B_Joint24_MultiPeg (ALL 24 BLKS, B=8, ckpt=full, BF16-AdamW!)",
         dict(active_blocks=list(range(24)), batch_size=8, n_heal_mb=3, n_kd_mb=2, ckpt_mode="full", use_bf16_adamw=True, use_multi_peg=True, borrow_pairs=())),
        ("4_v2B_Borrow_MultiPeg (ckpt=gdn_only + Borrowed QK 12->13,16->17,20->21!)",
         dict(active_blocks=list(range(12, 24)), batch_size=8, n_heal_mb=3, n_kd_mb=2, ckpt_mode="gdn_only", use_bf16_adamw=True, use_multi_peg=True, borrow_pairs=((12, 13), (16, 17), (20, 21)))),
        ("5_v2B_Top12_NoFrozenBwd (grad_from=12, ckpt=gdn_only, MultiPeg + BF16-AdamW!)",
         dict(active_blocks=list(range(12, 24)), batch_size=8, n_heal_mb=3, n_kd_mb=2, ckpt_mode="gdn_only", use_bf16_adamw=True, use_multi_peg=True, borrow_pairs=(), grad_from_override=12)),
    ]
    for cname, kw in configs:
        nh.restore_ple_all(model, {1: ple_mod}, base_snap)
        run_mode(cname, model, ple_mod, ple_tbl, heal_train, heal_val, heal_val_rows, kd_train, kd_tr_rows, kd_val, kd_val_rows, chart, steps=16, **kw)


if __name__ == "__main__":
    main()
