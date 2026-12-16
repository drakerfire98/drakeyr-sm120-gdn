"""v2B: Charted Rotational Pegging + Trig RoPE Cone Prediction + Dynamic Clutter Eviction + Dual-Tap PLE."""
from __future__ import annotations

import json
import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def profile_persistence_map(
    model,
    sample_seqs: list[torch.Tensor],
    sink_thresh: float = 0.25,
    ple_mods: dict | None = None,
    ple_embs: list[torch.Tensor] | None = None,
) -> dict:
    """Chart per-layer persistent-peg heads vs volatile-turnover heads across all 24 blocks (PLE-aware!)."""
    model.eval()
    if ple_mods is not None:
        for m in ple_mods.values():
            m.eval()
    gdn_persist: dict[int, torch.Tensor] = {}
    qsa_sink: dict[int, torch.Tensor] = {}
    for idx_s, seq in enumerate(sample_seqs):
        inp = seq.unsqueeze(0).to("cuda")
        B, T = inp.shape
        cos, sin = model.rope_cos_sin(T, inp.device)
        x = F.embedding(inp, model.token_embd)
        for l, blk in enumerate(model.blocks):
            if l % 4 == 3:
                x, probs = blk(x, cos, sin, return_attn=True)
                sink_mass = probs[0, :, :, :4].sum(dim=-1).mean(dim=-1).cpu()
                qsa_sink[l] = qsa_sink.get(l, torch.zeros_like(sink_mass)) + sink_mass / len(sample_seqs)
            else:
                h = F.rms_norm(x.float(), (2048,), blk.attn_norm.float(), 1e-6).to(x.dtype)
                alpha = F.linear(h, blk.ssm_alpha).float()
                g = F.softplus(alpha + blk.ssm_dt_bias.float()) * blk.ssm_a.float()
                p_head = torch.exp(g[0]).mean(dim=0).cpu()
                gdn_persist[l] = gdn_persist.get(l, torch.zeros_like(p_head)) + p_head / len(sample_seqs)
                x = blk(x)
            if ple_mods is not None and ple_embs is not None and l in ple_mods:
                x = ple_mods[l](x, ple_embs[idx_s])

    chart = {"gdn": {}, "qsa": {}}
    for l, v in gdn_persist.items():
        pegged = (v >= 0.92).nonzero(as_tuple=False).flatten().tolist()
        volatile = (v < 0.75).nonzero(as_tuple=False).flatten().tolist()
        chart["gdn"][str(l)] = {
            "mean_dec": [round(float(z), 4) for z in v],
            "pegged_heads": pegged,
            "volatile_heads": volatile,
        }
    for l, v in qsa_sink.items():
        pegged = (v >= sink_thresh).nonzero(as_tuple=False).flatten().tolist()
        volatile = (v < sink_thresh).nonzero(as_tuple=False).flatten().tolist()
        chart["qsa"][str(l)] = {
            "sink_mass": [round(float(z), 4) for z in v],
            "pegged_heads": pegged,
            "volatile_heads": volatile,
        }
    return chart


def apply_rope_2d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Exact 2D trigonometric rotation on rotary dims (first r dims of head dim D)."""
    r = cos.shape[-1] * 2
    x1, x2, x_pass = x[..., : r // 2], x[..., r // 2 : r], x[..., r:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos, x_pass], dim=-1)


@torch.no_grad()
def trig_rope_cone_select_blocks(
    q_rot: torch.Tensor,       # [B, H, T_q, D] rotated query
    k_pre: torch.Tensor,       # [B, H_kv, T_k, D] canonical pre-rotation keys
    cos_blk: torch.Tensor,     # [1, 1, N_blk, r/2] block-center cos(theta * t_blk)
    sin_blk: torch.Tensor,     # [1, 1, N_blk, r/2] block-center sin(theta * t_blk)
    blk_size: int = 64,
    keep_top_k: int = 8,
    pin_sink_blocks: int = 1,
    pin_local_blocks: int = 2,
) -> torch.Tensor:
    """Predict post-rotation KV block landing scores via exact 2D RoPE trig on pre-rotation centroids.
    Always pins Pegged sink blocks + local active window; selects top-k cone blocks and evicts cold clutter."""
    B, H_kv, T_k, D = k_pre.shape
    N_blk = (T_k + blk_size - 1) // blk_size
    pad = N_blk * blk_size - T_k
    kp = F.pad(k_pre, (0, 0, 0, pad)) if pad > 0 else k_pre
    k_cent_pre = kp.view(B, H_kv, N_blk, blk_size, D).mean(dim=3)
    k_cent_rot = apply_rope_2d(k_cent_pre, cos_blk[:, :, :N_blk], sin_blk[:, :, :N_blk])

    G = q_rot.shape[1] // H_kv
    q_last = q_rot[:, :, -1:, :].view(B, H_kv, G, 1, D).mean(dim=2)
    scores = torch.matmul(q_last.float(), k_cent_rot.float().transpose(-2, -1)).squeeze(2) * (D ** -0.5)

    mask = torch.zeros((B, H_kv, N_blk), device=k_pre.device, dtype=torch.bool)
    mask[:, :, : min(pin_sink_blocks, N_blk)] = True
    mask[:, :, max(0, N_blk - pin_local_blocks) :] = True
    if keep_top_k > 0 and N_blk > (pin_sink_blocks + pin_local_blocks):
        scores = scores.masked_fill(mask, float("-inf"))
        k_eff = min(keep_top_k, N_blk)
        top_idx = scores.topk(k_eff, dim=-1).indices
        mask.scatter_(-1, top_idx, True)
    return mask


@torch.no_grad()
def trig_cone_sparse_decode_attn(
    q_rot: torch.Tensor,       # [B, H, 1, D]
    k_pre: torch.Tensor,       # [B, H_kv, T_k, D] pre-rotation KV cache
    v_cache: torch.Tensor,     # [B, H_kv, T_k, D]
    cos_tok: torch.Tensor,     # [1, 1, T_k, r/2]
    sin_tok: torch.Tensor,     # [1, 1, T_k, r/2]
    blk_size: int = 64,
    keep_top_k: int = 8,
    pin_sink_blocks: int = 1,
    pin_local_blocks: int = 2,
) -> tuple[torch.Tensor, float]:
    """Run trig-cone block-sparse decode attention on pre-rotation KV cache; returns (out, kept_ratio)."""
    B, H, _, D = q_rot.shape
    H_kv, T_k = k_pre.shape[1], k_pre.shape[2]
    G = H // H_kv
    N_blk = (T_k + blk_size - 1) // blk_size
    centers = torch.arange(N_blk, device=k_pre.device) * blk_size + (blk_size // 2)
    centers = centers.clamp(max=T_k - 1)
    cos_blk = cos_tok[:, :, centers, :]
    sin_blk = sin_tok[:, :, centers, :]

    blk_mask = trig_rope_cone_select_blocks(
        q_rot, k_pre, cos_blk, sin_blk,
        blk_size=blk_size, keep_top_k=keep_top_k,
        pin_sink_blocks=pin_sink_blocks, pin_local_blocks=pin_local_blocks,
    )
    kept_ratio = float(blk_mask.float().mean().item())
    if D == 256 and cos_tok.shape[-1] == 32 and k_pre.is_cuda:
        from sm120_gdn_v2 import trig_cone_sparse_attn_sm120
        out = trig_cone_sparse_attn_sm120(q_rot, k_pre, v_cache, cos_tok, sin_tok, blk_mask, blk_size=blk_size)
        return out.to(q_rot.dtype), kept_ratio

    tok_mask = blk_mask.repeat_interleave(blk_size, dim=-1)[:, :, :T_k]  # [B, H_kv, T_k]

    # Only rotate & score kept tokens per KV head (simulating dynamic eviction)
    outs = []
    for h_kv in range(H_kv):
        idx = tok_mask[0, h_kv].nonzero(as_tuple=False).flatten()
        ks = apply_rope_2d(k_pre[:, h_kv : h_kv + 1, idx, :], cos_tok[:, :, idx, :], sin_tok[:, :, idx, :])
        vs = v_cache[:, h_kv : h_kv + 1, idx, :]
        qh = q_rot[:, h_kv * G : (h_kv + 1) * G, :, :]
        logits = torch.matmul(qh.float(), ks.float().transpose(-2, -1)) * (D ** -0.5)
        probs = torch.softmax(logits, dim=-1)
        outs.append(torch.matmul(probs, vs.float()).to(q_rot.dtype))
    return torch.cat(outs, dim=1), kept_ratio


def dynamic_gdn_clutter_prune(
    state_S: torch.Tensor,          # [B, H, D, D] recurrent GDN state
    volatile_heads: list[int],      # charted volatile head indices
    energy_eps: float = 1e-3,
) -> tuple[torch.Tensor, float]:
    """Prune near-zero decayed clutter rows/cols on charted volatile GDN heads while leaving Pegged heads untouched."""
    if not volatile_heads:
        return state_S, 0.0
    out = state_S.clone()
    vh = torch.tensor(volatile_heads, device=state_S.device, dtype=torch.long)
    sub = out[:, vh]
    row_e = sub.float().pow(2).mean(dim=-1, keepdim=True).sqrt()
    dead = row_e < energy_eps
    sub = sub.masked_fill(dead, 0.0)
    out[:, vh] = sub
    return out, float(dead.float().mean().item())


@torch.no_grad()
def dynamic_compressed_context_fold(
    k_pre: torch.Tensor,       # [B, H_kv, T_k, D]
    v_cache: torch.Tensor,     # [B, H_kv, T_k, D]
    blk_mask: torch.Tensor,    # [B, H_kv, N_blk] bool (True=kept, False=evicted cold)
    blk_size: int = 64,
    fold_slots: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold evicted cold KV blocks into compact energy-weighted summary slots instead of dropping them."""
    B, H_kv, T_k, D = k_pre.shape
    N_blk = blk_mask.shape[-1]
    pad = N_blk * blk_size - T_k
    kp = F.pad(k_pre, (0, 0, 0, pad)) if pad > 0 else k_pre
    vp = F.pad(v_cache, (0, 0, 0, pad)) if pad > 0 else v_cache
    kb = kp.view(B, H_kv, N_blk, blk_size, D).float()
    vb = vp.view(B, H_kv, N_blk, blk_size, D).float()

    # Energy-weighted summary per block
    w = kb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    w = w / w.sum(dim=3, keepdim=True)
    k_sum = (kb * w).sum(dim=3)  # [B, H_kv, N_blk, D]
    v_sum = (vb * w).sum(dim=3)

    cold = (~blk_mask).float().unsqueeze(-1)  # [B, H_kv, N_blk, 1]
    k_cold = k_sum * cold
    v_cold = v_sum * cold

    # Fold evicted blocks into `fold_slots` contiguous strata
    pad_s = (fold_slots - (N_blk % fold_slots)) % fold_slots
    if pad_s > 0:
        k_cold = F.pad(k_cold, (0, 0, 0, pad_s))
        v_cold = F.pad(v_cold, (0, 0, 0, pad_s))
        cold = F.pad(cold, (0, 0, 0, pad_s))
    stride = k_cold.shape[2] // fold_slots
    denom = cold.view(B, H_kv, fold_slots, stride, 1).sum(dim=3).clamp_min(1.0)
    k_fold = (k_cold.view(B, H_kv, fold_slots, stride, D).sum(dim=3) / denom).to(k_pre.dtype)
    v_fold = (v_cold.view(B, H_kv, fold_slots, stride, D).sum(dim=3) / denom).to(v_cache.dtype)
    return k_fold, v_fold


class MobiusRotationalTwist(nn.Module):
    """Exact orthogonal 2D plane-pair twist + sign parity for orientation-flipped multi-pass Mobius weight reuse."""
    def __init__(self, dim: int, init_angle: float = math.pi / 2.0):
        super().__init__()
        assert dim % 2 == 0
        self.theta = nn.Parameter(torch.full((dim // 2,), init_angle, dtype=torch.float32))
        self.gate = nn.Parameter(torch.full((dim,), 0.10, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half].float(), x[..., half:].float()
        c, s = torch.cos(self.theta), torch.sin(self.theta)
        # Half-twist orthogonal rotation (preserves exact L2 norm!)
        y1 = x1 * c - x2 * s
        y2 = x1 * s + x2 * c
        twisted = torch.cat([y1, y2], dim=-1)
        return (x.float() + torch.tanh(self.gate) * (twisted - x.float())).to(x.dtype)


class BorrowedProjection(nn.Module):
    """O(D) rotational phase-shift + scale adapter borrowing a donor layer's pre-computed projection instead of O(D^2) GEMM."""
    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0
        self.theta = nn.Parameter(torch.zeros(dim // 2, dtype=torch.float32))
        self.scale = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, donor_proj: torch.Tensor) -> torch.Tensor:
        half = donor_proj.shape[-1] // 2
        p1, p2 = donor_proj[..., :half].float(), donor_proj[..., half:].float()
        c, s = torch.cos(self.theta), torch.sin(self.theta)
        rot = torch.cat([p1 * c - p2 * s, p1 * s + p2 * c], dim=-1)
        return (rot * self.scale).to(donor_proj.dtype)


class MultiPeggedPinManager:
    """Pins & protects charted persistent attention peg heads across ALL 6 QSA layers (blk.3,7,11,15,19,23)."""
    def __init__(self, model, chart: dict, top_k_per_qsa: int = 4, min_sink: float = 0.20, force_blk23_half: bool = False):
        self.pins = []
        self.summary = {}
        for l_str, info in sorted(chart.get("qsa", {}).items(), key=lambda kv: int(kv[0])):
            l = int(l_str)
            sinks = info["sink_mass"]
            pegs = [
                h for h in sorted(range(len(sinks)), key=lambda i: sinks[i], reverse=True)[:top_k_per_qsa]
                if sinks[h] >= min_sink
            ]
            if force_blk23_half and l == 23:
                pegs = sorted(set(pegs) | set(range(12, 24)))
            if not pegs:
                continue
            self.summary[l] = pegs
            blk = model.blocks[l]
            q_rows, o_cols = [], []
            for h in pegs:
                q_rows.extend(range(h * 512, (h + 1) * 512))
                o_cols.extend(range(h * 256, (h + 1) * 256))
            qi = torch.tensor(q_rows, device=blk.attn_q.device, dtype=torch.long)
            oi = torch.tensor(o_cols, device=blk.attn_output.device, dtype=torch.long)
            self.pins.append((
                l, pegs, blk.attn_q, qi, blk.attn_q.data[qi].detach().clone(),
                blk.attn_output, oi, blk.attn_output.data[:, oi].detach().clone(),
            ))

    @torch.no_grad()
    def zero_pin_grads(self):
        """Zero pinned-head grads BEFORE opt.step() so pinned rows burn 0 clip norm and 0 AdamW momentum!"""
        for _, _, pq, qi, _, po, oi, _ in self.pins:
            if pq.grad is not None:
                pq.grad[qi] = 0
            if po.grad is not None:
                po.grad[:, oi] = 0

    @torch.no_grad()
    def restore_pins(self, master_map: dict | None = None):
        for _, _, pq, qi, q0, po, oi, o0 in self.pins:
            pq.data[qi] = q0
            po.data[:, oi] = o0
            if master_map is not None:
                if id(pq) in master_map:
                    m = master_map[id(pq)]
                    m.data[qi] = 0 if m.dtype == torch.int16 else q0.float()
                if id(po) in master_map:
                    m = master_map[id(po)]
                    m.data[:, oi] = 0 if m.dtype == torch.int16 else o0.float()


class BorrowedQKAdapter(nn.Module):
    """O(D) rotational phase-twist adapter allowing receiver GDN layer to borrow donor layer's pre-computed (q, k)."""
    def __init__(self, h_qk: int = 16, d_head: int = 128):
        super().__init__()
        self.theta_q = nn.Parameter(torch.zeros(h_qk, d_head // 2, dtype=torch.float32))
        self.theta_k = nn.Parameter(torch.zeros(h_qk, d_head // 2, dtype=torch.float32))
        self.mix = nn.Parameter(torch.full((h_qk, 1), 0.15, dtype=torch.float32))

    def twist(self, x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half].float(), x[..., half:].float()
        c, s = torch.cos(theta)[None, None], torch.sin(theta)[None, None]
        rot = torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
        m = torch.sigmoid(self.mix)[None, None]
        y = (1.0 - m) * x.float() + m * rot
        return (y * torch.rsqrt(y.pow(2).sum(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)

    def forward(self, q_donor: torch.Tensor, k_donor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.twist(q_donor, self.theta_q), self.twist(k_donor, self.theta_k)
