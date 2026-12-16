"""v3-Looped-Cortex: Open-Channel v4 Recurrent Core (L8..15 + Dual-PLE blk.13) + LoopCD + Cortical Plasticity."""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from v2b_rotational_pegging import MobiusRotationalTwist, BorrowedQKAdapter
from v3_cortex_brain import CorticalRegionPool, MobiusVideoContextLoop, predictive_surprise

RMS_EPS = 1e-6


def rms_match(src: torch.Tensor, ref: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    """Match last-axis RMS of `src` to `ref.detach()` in FP32 (fixes v3 20x stream-RMS attenuation!)."""
    sf = src.float()
    rf = ref.detach().float()
    src_rms = torch.sqrt(torch.mean(sf * sf, dim=-1, keepdim=True) + eps)
    ref_rms = torch.sqrt(torch.mean(rf * rf, dim=-1, keepdim=True) + eps)
    return sf * (ref_rms / src_rms)


@dataclass
class LoopCortexConfig:
    hidden_size: int = 2048
    core_start: int = 8              # Prelude L0..7 (w/ PLE@blk.1), Core L8..15 (w/ PLE@blk.13!), Coda L16..23
    core_end: int = 16               # T=1->24L, T=2->32L, T=3->40L (Yuri-35B parity!), T=4->48L (DEEPER!)
    mixer_layers: tuple[int, ...] = (11, 15)   # QSA macro-block exit boundaries inside core
    entry_rank: int = 128
    mixer_rank: int = 128
    max_passes: int = 6
    max_trained_passes: int = 4
    delta_rms_match: bool = True     # Open-Channel v4 fix (20x stronger Step-0 grad, exact Step-0 identity)
    use_rotational_twist: bool = True  # Norm-preserving MobiusRotationalTwist next-pass orientation predictor
    use_borrowed_qk: bool = True       # O(D) rotational Q/K borrowing across sibling GDN layers on Pass >= 1
    loop_cd_omega: float = 0.15      # LoopCD-Hidden contrastive boost at core exit
    loop_cd_ref: str = "first"       # "first" (Pass 0) | "prev" (Pass T-2)
    adaptive_surprise_tau: float = 0.18  # Early-exit threshold on predictive surprise (0.0 = fixed T)
    # Mixture-of-Recursions (MoR, arXiv:2507.10524): Nested Expert-Choice Seats + Causal Aux BCE Router!
    use_mor_router: bool = False
    mor_capacities: tuple[float, ...] = (0.625, 0.3125)  # Pass 1=100%, Pass 2=62.5% (320/512), Pass 3=31.25% (160/512)
    mor_eval_thresh: float = 0.50                        # Local causal threshold at inference (zero future peeking!)
    mor_pack_gdn: bool = False                           # False = keep GDN Conv1d(k=4) contiguous, pack QSA layers only!

    @property
    def max_extra_passes(self) -> int:
        return self.max_passes - 1

    @property
    def max_trained_slot(self) -> int:
        return max(0, self.max_trained_passes - 2)

    def pass_indices(self, pass_idx: int, total_passes: int) -> tuple[int, int]:
        cap = min(self.max_extra_passes - 1, self.max_trained_slot)
        p_eff = max(0, min(pass_idx - 1, cap))
        r_eff = max(0, min(total_passes - 1 - pass_idx, cap))
        return p_eff, r_eff

    def to_dict(self) -> dict:
        d = asdict(self)
        d["mixer_layers"] = list(self.mixer_layers)
        d["mor_capacities"] = list(self.mor_capacities)
        return d


class UnitRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = RMS_EPS):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + self.eps) * (1.0 + self.weight)


class OpenChannelWorkspaceEntry(nn.Module):
    """Horizon-conditioned v4 recurrent entry gate at `core_start` + optional Mobius 4VCache episodic injection.

    At Step 0 (gs=gm=gmem=0), output is bit-for-bit identical to `anchor` (T=1), while entry_b init 1/sqrt(r)
    and rms_match eliminate both the v3 20x RMS attenuation and the second-order saddle point!
    """

    def __init__(self, cfg: LoopCortexConfig):
        super().__init__()
        D, r, E = cfg.hidden_size, cfg.entry_rank, cfg.max_extra_passes
        self.cfg = cfg
        self.norm_s = UnitRMSNorm(D)
        self.norm_a = UnitRMSNorm(D)
        self.entry_a = nn.Parameter(torch.randn(r, 2 * D, dtype=torch.float32) / math.sqrt(2 * D))
        self.entry_b = nn.Parameter(torch.randn(D, r, dtype=torch.float32) / math.sqrt(r))

        self.g_state_base = nn.Parameter(torch.zeros(D, dtype=torch.float32))
        self.g_state_pass = nn.Parameter(torch.zeros(E, D, dtype=torch.float32))
        self.g_state_rem  = nn.Parameter(torch.zeros(E, D, dtype=torch.float32))

        self.g_mix_base   = nn.Parameter(torch.zeros(D, dtype=torch.float32))
        self.g_mix_pass   = nn.Parameter(torch.zeros(E, D, dtype=torch.float32))
        self.g_mix_rem    = nn.Parameter(torch.zeros(E, D, dtype=torch.float32))

        # Optional MobiusVideoContextLoop episodic relevancy-return gate (zero at init -> zero drift!)
        self.g_mem_base   = nn.Parameter(torch.zeros(D, dtype=torch.float32))
        self.g_mem_pass   = nn.Parameter(torch.zeros(E, D, dtype=torch.float32))

        # Per-pass norm-preserving MobiusRotationalTwist predicting next-pass rotational orientation (Step-0 identity!)
        self.rot_twists   = nn.ModuleList([MobiusRotationalTwist(D, init_angle=math.pi / 4.0) for _ in range(E)])
        for tw in self.rot_twists:
            tw.gate.data.zero_()

    def effective_gates(self, p_eff: int, r_eff: int):
        gs = self.g_state_base + self.g_state_pass[p_eff] + self.g_state_rem[r_eff]
        gm = self.g_mix_base + self.g_mix_pass[p_eff] + self.g_mix_rem[r_eff]
        gmem = self.g_mem_base + self.g_mem_pass[p_eff]
        return gs, gm, gmem

    def forward(
        self,
        anchor: torch.Tensor,
        s_prev: torch.Tensor,
        p_eff: int,
        r_eff: int,
        *,
        anchor_only: bool = False,
        mem_vec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        af = anchor.float()
        na = self.norm_a(af)
        gs, gm, gmem = self.effective_gates(p_eff, r_eff)

        if anchor_only:
            # Exact ablation: zero s_prev to verify multi-pass state carry isn't a static shortcut!
            ns = torch.zeros_like(na)
            mixed = af
        else:
            s_rot = self.rot_twists[p_eff](s_prev) if self.cfg.use_rotational_twist else s_prev
            ns = self.norm_s(s_rot.float())
            s_hat = rms_match(ns, af)
            mixed = af + torch.tanh(gs) * (s_hat - af)

        raw_delta = F.linear(F.linear(torch.cat([ns, na], dim=-1), self.entry_a), self.entry_b)
        delta = rms_match(raw_delta, af) if self.cfg.delta_rms_match else raw_delta
        out = mixed + torch.tanh(gm) * delta

        if mem_vec is not None and not anchor_only:
            mf = mem_vec.float()
            m_rms = torch.sqrt(torch.mean(mf * mf, dim=-1, keepdim=True) + RMS_EPS)
            a_rms = torch.sqrt(torch.mean(af * af, dim=-1, keepdim=True) + RMS_EPS)
            out = out + torch.tanh(gmem) * mf * torch.clamp(a_rms / m_rms, max=1.0)
        return out.to(anchor.dtype)


class OpenChannelCrossPassMixer(nn.Module):
    """Macro-block QSA-boundary cross-pass residual mixer (L11 & L15) with v4 delta_rms_match."""

    def __init__(self, cfg: LoopCortexConfig):
        super().__init__()
        D, r, E = cfg.hidden_size, cfg.mixer_rank, cfg.max_extra_passes
        self.cfg = cfg
        self.norm_m = UnitRMSNorm(D)
        self.mix_a = nn.Parameter(torch.randn(r, D, dtype=torch.float32) / math.sqrt(D))
        self.mix_b = nn.Parameter(torch.randn(D, r, dtype=torch.float32) / math.sqrt(r))

        self.gamma_base  = nn.Parameter(torch.zeros(D, dtype=torch.float32))
        self.gamma_pass  = nn.Parameter(torch.zeros(E, D, dtype=torch.float32))
        self.gamma_rem   = nn.Parameter(torch.zeros(E, D, dtype=torch.float32))
        self.dkappa_base = nn.Parameter(torch.zeros(D, dtype=torch.float32))
        self.dkappa_pass = nn.Parameter(torch.zeros(E, D, dtype=torch.float32))
        self.dkappa_rem  = nn.Parameter(torch.zeros(E, D, dtype=torch.float32))

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor, p_eff: int, r_eff: int, *, anchor_only: bool = False) -> torch.Tensor:
        if anchor_only:
            return x
        xf = x.float()
        gamma  = self.gamma_base + self.gamma_pass[p_eff] + self.gamma_rem[r_eff]
        dkappa = self.dkappa_base + self.dkappa_pass[p_eff] + self.dkappa_rem[r_eff]
        raw_mix = F.linear(F.linear(self.norm_m(m_prev.float()), self.mix_a), self.mix_b)
        mix_d = rms_match(raw_mix, xf) if self.cfg.delta_rms_match else raw_mix
        out = (1.0 + torch.tanh(dkappa)) * xf + torch.tanh(gamma) * mix_d
        return out.to(x.dtype)


def apply_loop_cd_hidden(h_final: torch.Tensor, h_ref: torch.Tensor, omega: float = 0.15) -> torch.Tensor:
    """LoopCD-Hidden: RMS-matched contrastive amplification of multi-pass discovery over Pass 0."""
    if omega == 0.0:
        return h_final
    hf, hr = h_final.float(), h_ref.float()
    boosted = hf + omega * (hf - hr)
    return rms_match(boosted, hf).to(h_final.dtype)


def stop_hazard_kl_loss(
    logits_student: torch.Tensor,   # [N, V]
    logits_t1_ref: torch.Tensor,    # [N, V] detached T=1 logits
    stop_token_ids: tuple[int, ...],
) -> torch.Tensor:
    """Bernoulli stop-hazard KL(Bern(p_stop^{T=1}) || Bern(p_stop^{T})) — prevents xupremix's <think> loop stall!"""
    p_ref = F.softmax(logits_t1_ref.detach().float(), dim=-1)[:, list(stop_token_ids)].sum(dim=-1).clamp(1e-6, 1.0 - 1e-6)
    p_stu = F.softmax(logits_student.float(), dim=-1)[:, list(stop_token_ids)].sum(dim=-1).clamp(1e-6, 1.0 - 1e-6)
    kl = p_ref * torch.log(p_ref / p_stu) + (1.0 - p_ref) * torch.log((1.0 - p_ref) / (1.0 - p_stu))
    return kl.mean()


class MoRDepthRouter(nn.Module):
    """Mixture-of-Recursions (arXiv:2507.10524) per-recursion Expert-Choice router + causal aux BCE loss.

    Training: Nested fixed-capacity top-k seats (`100% -> 62.5% -> 31.25%`) aligned to multiples of 32
    for sm_120 GDN/Tensor Cores, plus a local causal BCE loss teaching each token to predict top-k
    membership from its own hidden state alone.
    Inference: Each token decides independently (`sigmoid(logit) >= eval_thresh`) with ZERO future peeking!
    """

    def __init__(self, dim: int, max_extra_passes: int):
        super().__init__()
        self.norms = nn.ModuleList([UnitRMSNorm(dim) for _ in range(max_extra_passes)])
        self.proj = nn.ModuleList([nn.Linear(dim, 1, bias=True) for _ in range(max_extra_passes)])
        for lin in self.proj:
            nn.init.normal_(lin.weight, std=0.02)
            nn.init.zeros_(lin.bias)
        self.mor_alpha = nn.Parameter(torch.full((max_extra_passes,), 0.05))

    def score_pass(self, h: torch.Tensor, p_eff: int) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.proj[p_eff](self.norms[p_eff](h.float())).squeeze(-1)  # [B, T]
        return logits, torch.sigmoid(logits)

    def route_step(
        self,
        h_prev: torch.Tensor,          # [B, T, D]
        p_eff: int,
        prev_active: torch.Tensor,     # [B, T] bool
        cap_ratio: float,
        *,
        training: bool,
        eval_thresh: float = 0.50,
    ) -> dict:
        B, T, _ = h_prev.shape
        logits, scores = self.score_pass(h_prev, p_eff)
        if training:
            min_avail = int(prev_active.sum(dim=-1).min().item())
            if min_avail <= 0:
                return {"skip": True, "chosen_mask": prev_active, "aux_bce": logits.new_zeros(()), "sep": 0.0, "frac": 0.0}
            raw_k = int(round(T * cap_ratio))
            k_seats = max(32, (raw_k // 32) * 32) if T >= 64 else max(1, raw_k)
            k_seats = max(1, min(k_seats, min_avail))
            masked = scores.masked_fill(~prev_active, -1e9)
            _, topk = torch.topk(masked, k_seats, dim=-1, sorted=False)
            active_idx, _ = torch.sort(topk, dim=-1)  # strictly ascending positions -> exact causal order!
            chosen_mask = torch.zeros_like(prev_active)
            chosen_mask.scatter_(1, active_idx, True)
            # Causal auxiliary BCE loss: teach router to predict top-k membership locally without peeking!
            aux_bce = F.binary_cross_entropy_with_logits(
                logits[prev_active], chosen_mask[prev_active].detach().float()
            )
            with torch.no_grad():
                unchosen = prev_active & (~chosen_mask)
                c_m = float(scores[chosen_mask].mean().item()) if chosen_mask.any() else 0.0
                u_m = float(scores[unchosen].mean().item()) if unchosen.any() else 0.0
                sep = c_m - u_m
            chosen_scores = torch.gather(scores, 1, active_idx)  # [B, K]
            return {
                "skip": False,
                "packed": True,
                "active_idx": active_idx,
                "chosen_mask": chosen_mask,
                "chosen_scores": chosen_scores,
                "aux_bce": aux_bce,
                "sep": sep,
                "frac": float(k_seats) / float(max(T, 1)),
            }

        # Causal inference / eval: each token decides strictly from its own hidden state (zero future peeking!)
        chosen_mask = prev_active & (scores >= eval_thresh)
        frac = float(chosen_mask.float().mean().item())
        if not chosen_mask.any():
            return {"skip": True, "chosen_mask": chosen_mask, "aux_bce": logits.new_zeros(()), "sep": 0.0, "frac": 0.0}
        if B == 1:
            active_idx = torch.nonzero(chosen_mask[0], as_tuple=False).squeeze(-1).unsqueeze(0)  # [1, K_act]
            chosen_scores = torch.gather(scores, 1, active_idx)
            return {
                "skip": False,
                "packed": True,
                "active_idx": active_idx,
                "chosen_mask": chosen_mask,
                "chosen_scores": chosen_scores,
                "aux_bce": logits.new_zeros(()),
                "sep": 0.0,
                "frac": frac,
            }
        # Batched eval (B > 1): keep exact per-token causal gating parity with B=1
        return {
            "skip": False,
            "packed": False,
            "active_idx": None,
            "chosen_mask": chosen_mask,
            "chosen_scores": scores * chosen_mask.float(),
            "aux_bce": logits.new_zeros(()),
            "sep": 0.0,
            "frac": frac,
        }


class LoopedPlasticCortex(nn.Module):
    """Unified Open-Channel v4 Looped Core + Mixture-of-Recursions (MoR) + CorticalRegionPool Plasticity."""

    def __init__(self, cfg: LoopCortexConfig | None = None):
        super().__init__()
        self.cfg = cfg or LoopCortexConfig()
        self.entry = OpenChannelWorkspaceEntry(self.cfg)
        self.mixers = nn.ModuleDict({str(l): OpenChannelCrossPassMixer(self.cfg) for l in self.cfg.mixer_layers})
        # Sibling GDN Q/K rotational phase-twist adapters (9,10 borrow from 8; 13,14 borrow from 12; Step-0 identity!)
        self.borrow_qk = nn.ModuleDict({str(l): BorrowedQKAdapter(h_qk=16, d_head=128) for l in (9, 10, 13, 14)})
        for bq in self.borrow_qk.values():
            bq.mix.data.fill_(-6.0)
        self.mor_router: Optional[MoRDepthRouter] = (
            MoRDepthRouter(self.cfg.hidden_size, self.cfg.max_extra_passes) if self.cfg.use_mor_router else None
        )
        # Optional live plastic cortical pools & Blackwell NVENC/NVDEC 4vcache video loop!
        self.plastic_pools: dict[int, CorticalRegionPool] = {}
        self.plastic_mu: dict[int, torch.Tensor] = {}
        self.video_loop: Optional[MobiusVideoContextLoop] = None
        self.video_surprise_thresh: float = 0.35
        self.last_video_info: dict = {}

    def attach_plastic_pool(self, layer_idx: int, pool: CorticalRegionPool, mu_ema: Optional[torch.Tensor] = None):
        self.plastic_pools[layer_idx] = pool
        if mu_ema is not None:
            self.plastic_mu[layer_idx] = mu_ema

    def attach_video_loop(self, video_loop: MobiusVideoContextLoop, surprise_thresh: float = 0.35):
        """Attach Blackwell NVENC/NVDEC MobiusVideoContextLoop (3-layer SO(3) slab -> decay -> relevancy return -> g_mem)."""
        self.video_loop = video_loop
        self.video_surprise_thresh = float(surprise_thresh)

    def gate_and_proj_param_groups(self, gate_lr: float = 5e-3, proj_lr: float = 5e-4) -> list[dict]:
        """Phase-A Pure-Recurrence optimizer groups (0 base/Coda LoRAs, high gate_lr to open the channel!)."""
        gates, projs = [], []
        for name, p in self.named_parameters():
            if any(k in name for k in ("g_state", "g_mix", "g_mem", "gamma", "dkappa", ".gate", ".mix", "mor_alpha")):
                gates.append(p)
            else:
                projs.append(p)
        return [
            {"params": gates, "lr": gate_lr, "weight_decay": 0.0},
            {"params": projs, "lr": proj_lr, "weight_decay": 0.01},
        ]

    def forward_core(
        self,
        anchor: torch.Tensor,
        run_layer_fn: Callable[[int, torch.Tensor, int], torch.Tensor],
        num_passes: int = 3,
        *,
        anchor_only: bool = False,
        apply_loop_cd: bool = False,
        adaptive_exit: bool = False,
        mem_vec: Optional[torch.Tensor] = None,
        return_all_passes: bool = False,
    ) -> dict:
        """Execute T recurrent passes over core [core_start..core_end-1] with optional plasticity & adaptive exit.

        `run_layer_fn(layer_idx, x, pass_idx)` runs frozen/active block `layer_idx` (and PLE@blk.13!) with
        independent per-pass GDN state & QSA KV cache indexed by `pass_idx`!
        """
        cfg = self.cfg
        pass_exits: list[torch.Tensor] = []
        surprises: list[float] = []
        s_prev = anchor
        passes_run = 0
        B_sz, T_sz, D_sz = anchor.shape
        prev_active = torch.ones((B_sz, T_sz), device=anchor.device, dtype=torch.bool)
        mor_aux_total = anchor.new_zeros((), dtype=torch.float32)
        mor_fracs: list[float] = []
        mor_seps: list[float] = []
        use_mor = bool(cfg.use_mor_router and self.mor_router is not None and not anchor_only)

        prev_mix_states: dict[str, torch.Tensor] = {}
        for p in range(num_passes):
            route_info = None
            active_idx = None
            pack_all = False
            pack_qsa = False
            if p == 0:
                x = anchor
            else:
                if p == 1 and mem_vec is None and self.video_loop is not None and not self.training:
                    h_mid = prev_mix_states.get(str(cfg.mixer_layers[0]), s_prev)
                    slab3 = torch.stack([anchor[0], h_mid[0], s_prev[0]], dim=0)  # [3, T, D]
                    _, sur_t = predictive_surprise(s_prev[0].detach(), anchor[0].detach())
                    s_mean = float(sur_t.mean().item())
                    if s_mean >= self.video_surprise_thresh:
                        top_i = int(sur_t.argmax().item())
                        self.video_loop.ingest_hot(
                            f"ctx_{self.video_loop.step}_{top_i}", slab3, s_prev[0, top_i], s_mean
                        )
                    h_ret, v_info = self.video_loop.tick_main_layer(s_prev[0, -1])
                    self.last_video_info = v_info
                    mem_vec = (h_ret - s_prev[0, -1]).view(1, 1, -1).expand_as(anchor)
                p_eff, r_eff = cfg.pass_indices(p, num_passes)
                if use_mor:
                    cap_r = cfg.mor_capacities[min(p - 1, len(cfg.mor_capacities) - 1)]
                    route_info = self.mor_router.route_step(
                        s_prev, p_eff, prev_active, cap_r,
                        training=self.training, eval_thresh=cfg.mor_eval_thresh,
                    )
                    prev_active = route_info["chosen_mask"]
                    mor_aux_total = mor_aux_total + route_info["aux_bce"]
                    mor_fracs.append(route_info["frac"])
                    mor_seps.append(route_info["sep"])
                    if route_info["skip"]:
                        passes_run = p + 1
                        pass_exits.append(s_prev)
                        continue
                    pack_all = bool(route_info["packed"] and cfg.mor_pack_gdn)
                    pack_qsa = bool(route_info["packed"] and not cfg.mor_pack_gdn)
                    active_idx = route_info["active_idx"] if route_info["packed"] else None
                    if pack_all:
                        idx_d = active_idx.unsqueeze(-1).expand(-1, -1, D_sz)
                        anc_sub = torch.gather(anchor, 1, idx_d)
                        sp_sub = torch.gather(s_prev, 1, idx_d)
                        mv_sub = torch.gather(mem_vec, 1, idx_d) if mem_vec is not None else None
                        x = self.entry(anc_sub, sp_sub, p_eff, r_eff, anchor_only=anchor_only, mem_vec=mv_sub)
                    else:
                        x = self.entry(anchor, s_prev, p_eff, r_eff, anchor_only=anchor_only, mem_vec=mem_vec)
                else:
                    x = self.entry(anchor, s_prev, p_eff, r_eff, anchor_only=anchor_only, mem_vec=mem_vec)

            cur_mix_states: dict[str, torch.Tensor] = {}
            for lid in range(cfg.core_start, cfg.core_end):
                if pack_all:
                    x = run_layer_fn(lid, x, p, active_idx)
                elif pack_qsa and (lid % 4 == 3):
                    idx_d = active_idx.unsqueeze(-1).expand(-1, -1, D_sz)
                    x_sub = torch.gather(x, 1, idx_d)
                    x_sub = run_layer_fn(lid, x_sub, p, active_idx)
                    x = x.scatter(1, idx_d, x_sub)
                else:
                    x = run_layer_fn(lid, x, p)
                key = str(lid)
                # Pass >= 1: inject per-layer CrossPassMixer using THIS layer's own previous-pass state!
                if key in self.mixers:
                    if p > 0:
                        p_eff, r_eff = cfg.pass_indices(p, num_passes)
                        m_prev_full = prev_mix_states.get(key, s_prev)
                        if pack_all:
                            idx_d = active_idx.unsqueeze(-1).expand(-1, -1, D_sz)
                            m_prev = torch.gather(m_prev_full, 1, idx_d)
                        else:
                            m_prev = m_prev_full
                        x = self.mixers[key](x, m_prev, p_eff, r_eff, anchor_only=anchor_only)
                    if pack_all:
                        idx_d = active_idx.unsqueeze(-1).expand(-1, -1, D_sz)
                        base_m = prev_mix_states.get(key, s_prev)
                        cur_mix_states[key] = base_m.scatter(1, idx_d, x)
                    else:
                        cur_mix_states[key] = x
                if p > 0 and lid in self.plastic_pools and not self.training:
                    pool = self.plastic_pools[lid]
                    plas_ids = pool.active_plastic_regions()
                    if plas_ids:
                        sel = torch.tensor(plas_ids, device=x.device, dtype=torch.int32)
                        x = x + pool.forward_sparse(x, sel, mu_ema=self.plastic_mu.get(lid))

            # MoR score-weighted residual scatter: exited tokens carry s_prev forward untouched!
            if route_info is not None:
                alpha_p = torch.tanh(self.mor_router.mor_alpha[min(p_eff, self.mor_router.mor_alpha.numel() - 1)]).float()
                if pack_all:
                    idx_d = active_idx.unsqueeze(-1).expand(-1, -1, D_sz)
                    sp_sub = torch.gather(s_prev, 1, idx_d)
                    sc_w = route_info["chosen_scores"].unsqueeze(-1).to(x.dtype)
                    upd_sub = (sp_sub.float() + (alpha_p * sc_w.float()) * (x.float() - sp_sub.float())).to(s_prev.dtype)
                    x = s_prev.scatter(1, idx_d, upd_sub)
                else:
                    if route_info["packed"]:
                        sc_full = torch.zeros((B_sz, T_sz), device=x.device, dtype=torch.float32)
                        sc_full.scatter_(1, active_idx, route_info["chosen_scores"].float())
                    else:
                        sc_full = route_info["chosen_scores"].float()
                    x = (s_prev.float() + (alpha_p * sc_full.unsqueeze(-1)) * (x.float() - s_prev.float())).to(s_prev.dtype)

            prev_mix_states = cur_mix_states
            passes_run = p + 1
            if p > 0 and ((not self.training) or adaptive_exit):
                _, sur = predictive_surprise(x.detach(), s_prev.detach())
                s_val = float(sur.mean().item())
                surprises.append(s_val)
                if adaptive_exit and not self.training and cfg.adaptive_surprise_tau > 0.0 and s_val < cfg.adaptive_surprise_tau:
                    pass_exits.append(x)
                    s_prev = x
                    break
            pass_exits.append(x)
            s_prev = x

        h_out = pass_exits[-1]
        if apply_loop_cd and len(pass_exits) >= 2 and not anchor_only:
            h_ref = pass_exits[0] if cfg.loop_cd_ref == "first" else pass_exits[-2]
            h_out = apply_loop_cd_hidden(h_out, h_ref, omega=cfg.loop_cd_omega)

        res = {
            "h_out": h_out,
            "passes_run": passes_run,
            "surprises": surprises,
            "mor_aux_loss": mor_aux_total,
            "mor_fracs": mor_fracs,
            "mor_seps": mor_seps,
        }
        if return_all_passes:
            res["pass_exits"] = pass_exits
            res["mix_states"] = prev_mix_states
        return res


class PlasticBrainHemisphere:
    """Brain 2: Mutable plastic hemisphere completely isolated from immutable Brain 1 (Firm Base Corpus)."""

    def __init__(
        self,
        dim: int = 2048,
        layers: tuple[int, ...] = (11, 15),
        max_regions: int = 64,
        region_size: int = 16,
        tau_inh: float = 0.45,
        device: str = "cpu",
    ):
        self.dim = dim
        self.layers = layers
        self.pools: dict[int, CorticalRegionPool] = {}
        self.mu_ema: dict[int, torch.Tensor] = {}
        self.mu_init: dict[int, bool] = {l: False for l in layers}
        self.region_conf: dict[int, dict[int, float]] = {l: {} for l in layers}
        self.layer_top_k: dict[int, int] = {}
        for l in layers:
            z = torch.zeros((region_size, dim), device=device, dtype=torch.bfloat16)
            self.pools[l] = CorticalRegionPool(
                z, z.clone(), z.t().contiguous(),
                max_plastic_regions=max_regions, region_size=region_size, tau_inh=tau_inh,
            )
            self.mu_ema[l] = torch.zeros(dim, device=device, dtype=torch.float32)

    @torch.no_grad()
    def update_mu(self, layer_idx: int, x: torch.Tensor, momentum: float = 0.05):
        xf = x.float().reshape(-1, self.dim)
        if xf.shape[0] < 2 and not self.mu_init[layer_idx]:
            return  # never initialize mu_ema to a single vector (would zero out x - mu!)
        m = xf.mean(dim=0)
        if not self.mu_init[layer_idx]:
            self.mu_ema[layer_idx].copy_(m)
            self.mu_init[layer_idx] = True
        else:
            self.mu_ema[layer_idx].mul_(1.0 - momentum).add_(m, alpha=momentum)

    @torch.no_grad()
    def learn_delta(
        self,
        layer_idx: int,
        x: torch.Tensor,
        target_delta: torch.Tensor,
        confidence: float = 0.95,
        rls_steps: int = 3,
        chunk_size: int = 4,
    ) -> int:
        """Closed-form joint micro-chunk RLS into Brain 2 ONLY (Brain 1 stays 100% immutable!)."""
        pool, mu = self.pools[layer_idx], self.mu_ema[layer_idx]
        xb = x.reshape(-1, self.dim)
        td = target_delta.reshape(-1, self.dim)
        N = xb.shape[0]
        qs: list[int] = []
        step_c = max(1, chunk_size)
        for s in range(0, N, step_c):
            q = pool.sprout_region(0, xb[s : min(s + step_c, N)], mu_ema=mu, sigma=0.05)
            self.region_conf[layer_idx][q] = float(max(0.0, min(1.0, confidence)))
            qs.append(q)
        sel_q = torch.tensor(qs, device=x.device, dtype=torch.int32)
        for _ in range(rls_steps):
            cur = pool.forward_sparse(xb, sel_q, mu_ema=mu)
            pool.local_rls_step(xb, cur - td, qs, mu_ema=mu, ridge=1e-2, lr_gate=1e-2)
        return qs[0]

    @torch.no_grad()
    def query_delta(self, layer_idx: int, x: torch.Tensor) -> tuple[torch.Tensor, float, float, list[int]]:
        """Returns (plastic_delta, max_gate, weighted_conf, fired_regions) with 0.000000 leak and ZERO mu drift."""
        pool, mu = self.pools[layer_idx], self.mu_ema[layer_idx]
        plas_ids = pool.active_plastic_regions()
        if not plas_ids:
            return torch.zeros_like(x), 0.0, 0.0, []
        xb = x.reshape(-1, self.dim)
        fired_scored: list[tuple[float, int]] = []
        for q in plas_ids:
            g = float(pool._lateral_gate(xb, q, mu).max().item())
            if g > 1e-6:
                fired_scored.append((g, q))
        if not fired_scored:
            return torch.zeros_like(x), 0.0, 0.0, []
        tk = self.layer_top_k.get(layer_idx, 0)
        if tk > 0 and xb.shape[0] > 1:
            out = torch.zeros_like(xb)
            fired_set: set[int] = set()
            g_max, w_sum, c_sum = 0.0, 0.0, 0.0
            for ti in range(xb.shape[0]):
                xi = xb[ti : ti + 1]
                sc_i = []
                for q in plas_ids:
                    gi = float(pool._lateral_gate(xi, q, mu).max().item())
                    if gi > 1e-6:
                        sc_i.append((gi, q))
                if sc_i:
                    sc_i.sort(key=lambda t: t[0], reverse=True)
                    sc_i = sc_i[:tk]
                    sel_i = torch.tensor([q for _, q in sc_i], device=x.device, dtype=torch.int32)
                    out[ti : ti + 1] = pool.forward_sparse(xi, sel_i, mu_ema=mu)
                    for gi, q in sc_i:
                        fired_set.add(q)
                        g_max = max(g_max, gi)
                        w_sum += gi
                        c_sum += gi * self.region_conf[layer_idx].get(q, 0.5)
            return out.view_as(x), g_max, c_sum / max(w_sum, 1e-6), sorted(fired_set)
        if tk > 0 and len(fired_scored) > tk:
            fired_scored.sort(key=lambda t: t[0], reverse=True)
            fired_scored = fired_scored[:tk]
        fired = [q for _, q in fired_scored]
        g_max = max(g for g, _ in fired_scored)
        w_sum = sum(g for g, _ in fired_scored)
        c_sum = sum(g * self.region_conf[layer_idx].get(q, 0.5) for g, q in fired_scored)
        sel = torch.tensor(fired, device=x.device, dtype=torch.int32)
        delta = pool.forward_sparse(x, sel, mu_ema=mu)
        return delta, g_max, c_sum / max(w_sum, 1e-6), fired

    @torch.no_grad()
    def penalize_and_prune(self, layer_idx: int, fired: list[int], decay: float = 0.85, min_conf: float = 0.10) -> list[int]:
        """Dynamic self-correction: when Firm Brain overrides a noisy plastic hunch, decay & prune bad regions!"""
        pruned = []
        for q in fired:
            c = self.region_conf[layer_idx].get(q, 0.5) * decay
            if c < min_conf:
                self.pools[layer_idx].prune_region(q)
                self.region_conf[layer_idx].pop(q, None)
                pruned.append(q)
            else:
                self.region_conf[layer_idx][q] = c
        return pruned

    @torch.no_grad()
    def reset_all(self):
        """Instant clean rollback of Brain 2 — Brain 1 remains 100% factory ground truth!"""
        for l in self.layers:
            for q in list(self.pools[l].active_plastic_regions()):
                self.pools[l].prune_region(q)
            self.region_conf[l].clear()


class BicameralDoubleThinkCortex:
    """Dual-Brain Arbitrator: Brain 1 (Immutable Firm Core) + Brain 2 (Plastic Hemisphere) + Double-Think Reconciliation."""

    def __init__(self, firm_brain: LoopedPlasticCortex, plastic_brain: PlasticBrainHemisphere, conflict_tau: float = 0.05):
        self.firm = firm_brain
        self.plastic = plastic_brain
        self.conflict_tau = conflict_tau

    @torch.no_grad()
    def think(
        self,
        anchor: torch.Tensor,
        run_layer_fn: Callable[[int, torch.Tensor, int], torch.Tensor],
        base_passes: int = 3,
        *,
        firm_uncertainty_override: Optional[float] = None,
        mem_vec: Optional[torch.Tensor] = None,
        apply_loop_cd: bool = True,
    ) -> dict:
        r_firm = self.firm.forward_core(
            anchor, run_layer_fn, num_passes=base_passes,
            apply_loop_cd=apply_loop_cd, mem_vec=mem_vec, return_all_passes=True,
        )
        h_firm = r_firm["h_out"]
        u_firm = float(firm_uncertainty_override) if firm_uncertainty_override is not None else (
            min(1.0, r_firm["surprises"][-1]) if r_firm["surprises"] else 0.10
        )

        exit_l = 15 if 15 in self.plastic.pools else self.plastic.layers[-1]
        p_delta, g_max, c_ver, fired = self.plastic.query_delta(exit_l, h_firm)
        if g_max <= 1e-6:
            return {
                "h_out": h_firm, "h_firm": h_firm, "mode": "firm_exact",
                "alpha_plas": 0.0, "conflict": 0.0, "double_thought": False, "pruned": [],
            }

        h_plas = h_firm + p_delta
        p_norm = p_delta.float().norm(dim=-1)
        f_mask = p_norm > 1e-4
        if bool(f_mask.any().item()):
            cos_fp = float(F.cosine_similarity(h_firm.float()[f_mask], h_plas.float()[f_mask], dim=-1).mean().item())
        else:
            cos_fp = 1.0
        conflict = max(0.0, 1.0 - cos_fp)
        conf_gate = float(torch.sigmoid(torch.tensor(6.0 * c_ver + 3.0 * u_firm - 3.5)).item())
        alpha_plas = float(g_max * conf_gate)

        if alpha_plas < 0.25 and conflict > self.conflict_tau:
            pruned = self.plastic.penalize_and_prune(exit_l, fired)
            return {
                "h_out": h_firm, "h_firm": h_firm, "mode": "firm_corrected_plastic",
                "alpha_plas": alpha_plas, "conflict": conflict, "double_thought": False, "pruned": pruned,
            }

        # p_delta is already gated per-token by g_inh(x); apply conf_gate once without double-attenuation!
        h_blend = (h_firm.float() + conf_gate * p_delta.float()).to(h_firm.dtype)
        double_thought = conflict > self.conflict_tau and alpha_plas >= 0.50
        if double_thought:
            p_eff, r_eff = self.firm.cfg.pass_indices(min(base_passes, self.firm.cfg.max_passes - 1), base_passes + 1)
            x = self.firm.entry(anchor, h_blend, p_eff, r_eff, mem_vec=mem_vec)
            prev_mix = r_firm.get("mix_states", {})
            for lid in range(self.firm.cfg.core_start, self.firm.cfg.core_end):
                x = run_layer_fn(lid, x, base_passes)
                key = str(lid)
                if key in self.firm.mixers:
                    m_ref = h_blend if lid == self.firm.cfg.core_end - 1 else prev_mix.get(key, h_blend)
                    x = self.firm.mixers[key](x, m_ref, p_eff, r_eff)
            h_out = rms_match((1.0 - 0.5 * alpha_plas) * x.float() + (0.5 * alpha_plas) * h_blend.float(), h_firm).to(h_firm.dtype)
            mode = "double_think_reconciled"
        else:
            h_out = h_blend
            mode = "plastic_assisted"

        return {
            "h_out": h_out, "h_firm": h_firm, "mode": mode,
            "alpha_plas": alpha_plas, "conflict": conflict, "double_thought": double_thought, "pruned": [],
        }
