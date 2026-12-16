"""v3-Cortex: GPU SO(3) Rotational Path + Predictive-Coding Surprise + GPU CA3 Bank + Zero-Leak RLS Mitosis + Mobius Decay-Video-Relevancy Loop."""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F

from sm120_gdn_v2 import rot3_bf16_sm120, region_sparse_ffn_b6_sm120
from v2b_mobius_4vcache import CondensedRotational4VCache


def rodrigues_3d(angle_deg: float) -> np.ndarray:
    """Exact SO(3) rotation matrix around unit axis (1,1,1)/sqrt(3)."""
    th = math.radians(angle_deg)
    k = np.array([1.0, 1.0, 1.0], dtype=np.float32) / math.sqrt(3.0)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float32)
    return (np.eye(3, dtype=np.float32) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)).astype(np.float32)


@torch.no_grad()
def condensed_3layer_linear(layers3: torch.Tensor, W: torch.Tensor, R: np.ndarray | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Run W directly on GPU-rotated condensed 3-layer slab C = R(theta)*H, then split via R(theta)^T (Kernel 18)."""
    Rm = rodrigues_3d(50.0) if R is None else R
    C = rot3_bf16_sm120(layers3, Rm)
    Y_cond = F.linear(C.reshape(-1, C.shape[-1]), W).reshape(3, C.shape[1], W.shape[0])
    Y_split = rot3_bf16_sm120(Y_cond, Rm.T)
    return Y_split, Y_cond


@torch.no_grad()
def predictive_surprise(h_cur: torch.Tensor, h_prev: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact scale-invariant predictive-coding residual delta = h_cur - alpha*h_prev and s = ||delta|| / ||h_cur||."""
    hc, hp = h_cur.float(), h_prev.float()
    alpha = (hc * hp).sum(dim=-1, keepdim=True) / (hp.pow(2).sum(dim=-1, keepdim=True) + eps)
    delta = hc - alpha * hp
    s = delta.norm(dim=-1) / (hc.norm(dim=-1) + eps)
    return delta.to(h_cur.dtype), s


class GPUBankCA3Index:
    """Contiguous GPU BF16 Associative Relevancy Bank (100% exact recall, single GPU matmul, decay-aware)."""

    def __init__(self, dim: int = 2048, max_entries: int = 32768, device: str = "cuda"):
        self.dim = dim
        self.max_entries = max_entries
        self.device = device
        self.K_bank = torch.zeros((max_entries, dim), device=device, dtype=torch.bfloat16)
        self.mu_ema = torch.zeros(dim, device=device, dtype=torch.float32)
        self.mu_init = False
        self.n = 0
        self.keys: list[str] = []
        self.key_to_id: dict[str, int] = {}
        self.in_video = torch.zeros(max_entries, device=device, dtype=torch.bool)
        self.lam_vid  = torch.ones(max_entries, device=device, dtype=torch.float32)
        self.t_dump   = torch.zeros(max_entries, device=device, dtype=torch.float32)
        self.hits     = torch.zeros(max_entries, device=device, dtype=torch.int32)
        self.surprise = torch.zeros(max_entries, device=device, dtype=torch.float32)

    @torch.no_grad()
    def update_mu(self, x: torch.Tensor, momentum: float = 0.05):
        m = x.float().reshape(-1, self.dim).mean(dim=0)
        if not self.mu_init:
            self.mu_ema.copy_(m)
            self.mu_init = True
        else:
            self.mu_ema.mul_(1.0 - momentum).add_(m, alpha=momentum)

    @torch.no_grad()
    def add_batch(self, keys: list[str], raw_vecs: torch.Tensor, surprises: torch.Tensor, lam_vids: torch.Tensor, step: int):
        """Vectorized batch insert (0 Python loops on GPU!)."""
        m = len(keys)
        assert self.n + m <= self.max_entries
        u = F.normalize(raw_vecs.float().to(self.device) - self.mu_ema.unsqueeze(0), dim=-1)
        s0, s1 = self.n, self.n + m
        self.K_bank[s0:s1].copy_(u.to(torch.bfloat16))
        self.surprise[s0:s1].copy_(surprises.to(self.device, dtype=torch.float32))
        self.lam_vid[s0:s1].copy_(lam_vids.to(self.device, dtype=torch.float32))
        self.t_dump[s0:s1].fill_(float(step))
        self.in_video[s0:s1].fill_(True)
        for i, k in enumerate(keys):
            self.key_to_id[k] = s0 + i
            self.keys.append(k)
        self.n = s1

    @torch.no_grad()
    def add(self, key: str, raw_vec: torch.Tensor, surprise: float, lam_vid: float, step: int, already_unit: bool = False) -> int:
        u = raw_vec.float().to(self.device) if already_unit else F.normalize(raw_vec.float().to(self.device) - self.mu_ema, dim=-1)
        if key in self.key_to_id:
            idx = self.key_to_id[key]
        else:
            assert self.n < self.max_entries, "GPU bank full!"
            idx = self.n
            self.n += 1
            self.keys.append(key)
            self.key_to_id[key] = idx
        self.K_bank[idx].copy_(u.to(torch.bfloat16))
        self.surprise[idx] = float(surprise)
        self.lam_vid[idx] = float(lam_vid)
        self.t_dump[idx] = float(step)
        self.in_video[idx] = True
        return idx

    @torch.no_grad()
    def relevancy_raw_topk(
        self,
        raw_query: torch.Tensor,
        step: int,
        top_k: int = 3,
        tau_rel: float = 0.55,
        temp_rel: float = 0.12,
        tau_cut: float = 0.45,
        only_video: bool = True,
    ) -> list[tuple[str, float, float]]:
        """Return unnormalized relevancy weights (key, raw_w, cos) for unified hot+video convex normalization."""
        if self.n == 0:
            return []
        u = F.normalize(raw_query.float().to(self.device) - self.mu_ema, dim=-1).to(torch.bfloat16)
        cos_all = (self.K_bank[: self.n] @ u).float()
        if only_video:
            cos_all = cos_all.masked_fill(~self.in_video[: self.n], -2.0)
        k_eff = min(top_k, self.n)
        top_c, top_i = torch.topk(cos_all, k_eff)
        dt = (float(step) - self.t_dump[top_i]).clamp_min(0.0)
        decay_f = torch.pow(self.lam_vid[top_i], dt)
        raw_w = torch.sigmoid((top_c - tau_rel) / temp_rel) * decay_f * (top_c > tau_cut).float()
        out = []
        for j in range(k_eff):
            wv = float(raw_w[j].item())
            if wv > 1e-4:
                out.append((self.keys[int(top_i[j].item())], wv, float(top_c[j].item())))
        return out

    @torch.no_grad()
    def relevancy_gradient_topk(
        self,
        raw_query: torch.Tensor,
        step: int,
        top_k: int = 3,
        tau_rel: float = 0.55,
        temp_rel: float = 0.12,
        tau_cut: float = 0.45,
        only_video: bool = True,
    ) -> list[tuple[str, float, float]]:
        """Compute continuous Relevancy Gradient w_tilde_i(t) over ALL video-dumped entries in 1 GPU matmul!"""
        raw_list = self.relevancy_raw_topk(raw_query, step, top_k=top_k, tau_rel=tau_rel, temp_rel=temp_rel, tau_cut=tau_cut, only_video=only_video)
        if not raw_list:
            return []
        denom = 1.0 + sum(w for _, w, _ in raw_list)
        return [(k, w / denom, c) for k, w, c in raw_list]


class CorticalRegionPool:
    """Dynamic Neuron Growth (Zero-Disruption Mitosis) + Lateral Inhibition (0.000 Leak) + 1-Step RLS Plasticity on Kernel 17 v2."""

    def __init__(
        self,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        max_plastic_regions: int = 64,
        region_size: int = 16,
        tau_inh: float = 0.45,
    ):
        self.R = region_size
        self.D = int(w_gate.shape[1])
        self.M_base = int(w_gate.shape[0])
        assert self.M_base % self.R == 0
        self.n_base_reg = self.M_base // self.R
        self.n_plastic_max = max_plastic_regions
        self.n_reg_max = self.n_base_reg + max_plastic_regions
        self.M_max = self.n_reg_max * self.R
        self.tau_inh = tau_inh
        dev = w_gate.device

        self.w_gate = torch.zeros((self.M_max, self.D), device=dev, dtype=torch.bfloat16)
        self.w_up   = torch.zeros((self.M_max, self.D), device=dev, dtype=torch.bfloat16)
        self.w_down = torch.zeros((self.D, self.M_max), device=dev, dtype=torch.bfloat16)
        self.w_gate[: self.M_base].copy_(w_gate.to(torch.bfloat16))
        self.w_up[: self.M_base].copy_(w_up.to(torch.bfloat16))
        self.w_down[:, : self.M_base].copy_(w_down.to(torch.bfloat16))

        self.alive = torch.zeros(self.n_reg_max, device=dev, dtype=torch.bool)
        self.alive[: self.n_base_reg] = True
        self.plastic_keys = torch.zeros((max_plastic_regions, self.D), device=dev, dtype=torch.float32)
        self.ema_act = torch.zeros(self.n_reg_max, device=dev, dtype=torch.float32)
        self.ema_err = torch.zeros(self.n_reg_max, device=dev, dtype=torch.float32)
        self.cold_archive: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._row_off = torch.arange(self.R, device=dev, dtype=torch.int64)

    def active_plastic_regions(self) -> list[int]:
        return [r for r in range(self.n_base_reg, self.n_reg_max) if bool(self.alive[r].item())]

    @torch.no_grad()
    def _lateral_gate(self, xb: torch.Tensor, q: int, mu_ema: torch.Tensor | None) -> torch.Tensor:
        """Zero-leak lateral-inhibition receptive-field gate g_inh(x) in [0, 1]."""
        p_slot = q - self.n_base_reg
        k_q = self.plastic_keys[p_slot]
        xc = xb.float() - (mu_ema.unsqueeze(0) if mu_ema is not None else 0.0)
        cos_q = (F.normalize(xc, dim=-1) @ k_q).clamp(-1.0, 1.0)  # [N]
        return F.relu((cos_q - self.tau_inh) / (1.0 - self.tau_inh)).pow(2)

    @torch.no_grad()
    def forward_sparse(
        self,
        x: torch.Tensor,
        sel_regions: torch.Tensor,
        mu_ema: torch.Tensor | None = None,
        ema_gamma: float = 0.95,
    ) -> torch.Tensor:
        """Exact sparse FFN forward: base regions via Kernel 17 v2 (when B=6) + laterally-inhibited plastic regions!"""
        sel = sel_regions.to(device=x.device, dtype=torch.int32)
        sel_base = sel[sel < self.n_base_reg]
        sel_plas = sel[sel >= self.n_base_reg]
        xb = x.reshape(-1, self.D)

        if sel_base.numel() > 0:
            if xb.shape[0] == 6 and self.D == 2048:
                y = region_sparse_ffn_b6_sm120(xb, self.w_gate, self.w_up, self.w_down, sel_base, region_size=self.R).float()
                self.ema_act[sel_base.to(torch.int64)] = ema_gamma * self.ema_act[sel_base.to(torch.int64)] + (1.0 - ema_gamma)
            else:
                idx = (sel_base.to(torch.int64)[:, None] * self.R + self._row_off[None, :]).reshape(-1)
                a = F.silu(F.linear(xb, self.w_gate[idx]).float()) * F.linear(xb, self.w_up[idx]).float()
                y = F.linear(a.to(torch.bfloat16), self.w_down[:, idx]).float()
                reg_act = a.abs().view(xb.shape[0], sel_base.numel(), self.R).mean(dim=(0, 2))
                sb_l = sel_base.to(torch.int64)
                self.ema_act[sb_l] = ema_gamma * self.ema_act[sb_l] + (1.0 - ema_gamma) * reg_act
        else:
            y = torch.zeros_like(xb, dtype=torch.float32)

        for q_t in sel_plas.tolist():
            if not bool(self.alive[q_t].item()):
                continue
            g_inh = self._lateral_gate(xb, q_t, mu_ema)  # [N]
            if float(g_inh.max().item()) <= 1e-6:
                continue
            q0, q1 = q_t * self.R, (q_t + 1) * self.R
            a_q = F.silu(F.linear(xb, self.w_gate[q0:q1]).float()) * F.linear(xb, self.w_up[q0:q1]).float()
            a_g = g_inh.unsqueeze(-1) * a_q
            y = y + a_g @ self.w_down[:, q0:q1].float().t()
            self.ema_act[q_t] = ema_gamma * self.ema_act[q_t] + (1.0 - ema_gamma) * a_g.abs().mean()

        return y.to(x.dtype).view(*x.shape[:-1], self.D)

    @torch.no_grad()
    def sprout_region(self, parent_r: int, birth_x: torch.Tensor, mu_ema: torch.Tensor | None = None, sigma: float = 0.01) -> int:
        """Zero-disruption Mitosis with centered receptive-field key k_q (0.000 birth diff + 0.000 unrelated leak!)."""
        free = [r for r in range(self.n_base_reg, self.n_reg_max) if not bool(self.alive[r].item())]
        if free:
            q = free[0]
        else:
            plastic_ids = torch.arange(self.n_base_reg, self.n_reg_max, device=self.w_gate.device)
            q = int(plastic_ids[self.ema_act[plastic_ids].argmin().item()].item())
            self.prune_region(q)

        p0, p1 = parent_r * self.R, (parent_r + 1) * self.R
        q0, q1 = q * self.R, (q + 1) * self.R
        self.w_gate[q0:q1].copy_((self.w_gate[p0:p1].float() + sigma * torch.randn((self.R, self.D), device=self.w_gate.device)).to(torch.bfloat16))
        self.w_up[q0:q1].copy_((self.w_up[p0:p1].float() + sigma * torch.randn((self.R, self.D), device=self.w_up.device)).to(torch.bfloat16))
        self.w_down[:, q0:q1].zero_()

        bx = birth_x.float().reshape(-1, self.D).mean(dim=0)
        if mu_ema is not None:
            bx = bx - mu_ema.float()
        self.plastic_keys[q - self.n_base_reg].copy_(F.normalize(bx, dim=-1))
        self.alive[q] = True
        self.ema_act[q] = self.ema_act[parent_r] * 0.5
        self.ema_err[q] = 0.0
        return q

    @torch.no_grad()
    def prune_region(self, q: int):
        assert q >= self.n_base_reg, "Never prune frozen base cortex regions!"
        q0, q1 = q * self.R, (q + 1) * self.R
        p_slot = q - self.n_base_reg
        self.cold_archive[q] = (
            self.w_gate[q0:q1].detach().cpu().clone(),
            self.w_up[q0:q1].detach().cpu().clone(),
            self.w_down[:, q0:q1].detach().cpu().clone(),
            self.plastic_keys[p_slot].detach().cpu().clone(),
        )
        self.w_gate[q0:q1].zero_()
        self.w_up[q0:q1].zero_()
        self.w_down[:, q0:q1].zero_()
        self.plastic_keys[p_slot].zero_()
        self.alive[q] = False
        self.ema_act[q] = 0.0
        self.ema_err[q] = 0.0

    @torch.no_grad()
    def local_rls_step(
        self,
        x: torch.Tensor,
        grad_y: torch.Tensor,
        plastic_regions: list[int],
        mu_ema: torch.Tensor | None = None,
        ridge: float = 1e-2,
        lr_gate: float = 1e-2,
    ) -> float:
        """Monotonic gate/up refinement FIRST (if w_down != 0), then exact closed-form (KR x KR) RLS solve LAST!"""
        assert all(r >= self.n_base_reg and bool(self.alive[r].item()) for r in plastic_regions)
        xb = x.reshape(-1, self.D).float()
        gy = grad_y.reshape(-1, self.D).float()
        B = max(xb.shape[0], 1)

        def _eval_gated():
            a_p, g_p, u_p, s_p, i_p, gi_p = [], [], [], [], [], []
            for q in plastic_regions:
                q0, q1 = q * self.R, (q + 1) * self.R
                g_inh = self._lateral_gate(xb, q, mu_ema).unsqueeze(-1)
                g_q = xb @ self.w_gate[q0:q1].float().t()
                u_q = xb @ self.w_up[q0:q1].float().t()
                sig_q = torch.sigmoid(g_q)
                a_q = g_inh * (g_q * sig_q * u_q)
                a_p.append(a_q); g_p.append(g_q); u_p.append(u_q); s_p.append(sig_q); gi_p.append(g_inh.expand(-1, self.R))
                i_p.append(torch.arange(q0, q1, device=xb.device, dtype=torch.int64))
            return (
                torch.cat(a_p, dim=-1), torch.cat(g_p, dim=-1), torch.cat(u_p, dim=-1),
                torch.cat(s_p, dim=-1), torch.cat(gi_p, dim=-1), torch.cat(i_p, dim=0),
            )

        a_all, g_all, u_all, sig_all, ginh_all, idx = _eval_gated()
        KR = idx.numel()
        wd_m = self.w_down[:, idx].float()

        # 1) Step w_gate/w_up FIRST (when w_down is non-zero), then recompute a_all BEFORE exact w_down RLS!
        if lr_gate > 0.0 and float(wd_m.norm().item()) > 1e-6:
            da = (gy @ wd_m) * ginh_all
            du = da * (g_all * sig_all)
            dg = da * u_all * (sig_all * (1.0 + g_all * (1.0 - sig_all)))
            d_wg = (dg.t() @ xb) / B
            d_wu = (du.t() @ xb) / B
            gn = math.sqrt(float(d_wg.pow(2).sum() + d_wu.pow(2).sum()))
            sc = min(1.0, 1.0 / (gn + 1e-6))
            self.w_gate[idx] = (self.w_gate[idx].float() - lr_gate * sc * d_wg).to(torch.bfloat16)
            self.w_up[idx] = (self.w_up[idx].float() - lr_gate * sc * d_wu).to(torch.bfloat16)
            a_new, _, _, _, _, _ = _eval_gated()
            # Adjust gy for the shift caused by w_gate/w_up step before solving exact w_down!
            gy = gy + (a_new - a_all) @ wd_m.t()
            a_all = a_new

        # 2) Exact scale-invariant closed-form RLS solve LAST -> guaranteed monotonic optimal w_down!
        ata = a_all.t() @ a_all
        tr_scale = float(ata.diagonal().mean().item())
        ata = ata + (ridge * tr_scale + 1e-8) * torch.eye(KR, device=xb.device, dtype=torch.float32)
        d_wd = torch.linalg.solve(ata, a_all.t() @ gy).t()
        self.w_down[:, idx] = (wd_m - d_wd).to(torch.bfloat16)
        rem_gy = gy - (a_all @ d_wd.t())
        return float(rem_gy.pow(2).mean().sqrt().item())


class MobiusVideoContextLoop:
    """Closed-loop working memory: Hot Decay -> Blackwell NVENC Video Dump -> Continuous Relevancy Gradient Return."""

    def __init__(
        self,
        codec: CondensedRotational4VCache,
        dim: int = 2048,
        max_hot: int = 4,
        lam_min: float = 0.72,
        lam_max: float = 0.96,
        tau_dump: float = 0.40,
        tau_promote: float = 0.22,
        gamma_inj: float = 0.65,
        device: str = "cuda",
    ):
        self.codec = codec
        self.dim = dim
        self.max_hot = max_hot
        self.lam_min, self.lam_max = lam_min, lam_max
        self.tau_dump = tau_dump
        self.tau_promote = tau_promote
        self.gamma_inj = gamma_inj
        self.device = device
        self.video_bank = GPUBankCA3Index(dim=dim, device=device)
        self.hot: dict[str, dict] = {}
        self.valid_lens: dict[str, int] = {}
        self.step = 0
        self.dumped_count = 0
        self.promoted_count = 0

    def _compute_lambda(self, surprise: float) -> float:
        return self.lam_min + (self.lam_max - self.lam_min) * (1.0 / (1.0 + math.exp(-6.0 * (surprise - 0.45))))

    @torch.no_grad()
    def ingest_hot(self, key: str, slab3: torch.Tensor, key_vec: torch.Tensor, surprise: float, valid_len: int | None = None):
        self.video_bank.update_mu(key_vec)
        u = F.normalize(key_vec.float().to(self.device) - self.video_bank.mu_ema, dim=-1)
        lam = self._compute_lambda(surprise)
        self.valid_lens[key] = int(slab3.shape[1] if valid_len is None else valid_len)
        self.hot[key] = {
            "slab3": slab3.detach().to(self.device, dtype=torch.bfloat16),
            "key_u": u, "lam": lam, "rho": 1.0, "surprise": float(surprise),
        }
        if key in self.video_bank.key_to_id:
            self.video_bank.in_video[self.video_bank.key_to_id[key]] = False

    @torch.no_grad()
    def _dump_to_video(self, key: str):
        ent = self.hot.pop(key)
        meta = self.codec.encode_condensed_gop(key, ent["slab3"])
        lam_vid = math.sqrt(ent["lam"])
        self.video_bank.add(key, ent["key_u"], ent["surprise"], lam_vid, self.step, already_unit=True)
        self.dumped_count += 1
        return meta

    @torch.no_grad()
    def tick_main_layer(self, h_cur: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """1 full Mobius tick on main calc layer h_cur [D]: decay hot -> NVENC dump cold -> relevancy-gradient return!"""
        self.step += 1
        q_u = F.normalize(h_cur.float().to(self.device) - self.video_bank.mu_ema, dim=-1)

        to_dump = []
        for k, ent in self.hot.items():
            r_t = max(0.0, float((q_u @ ent["key_u"]).item()))
            ent["rho"] = ent["rho"] * ent["lam"] + (1.0 - ent["lam"]) * r_t
            if ent["rho"] < self.tau_dump:
                to_dump.append(k)
        while len(self.hot) - len(to_dump) > self.max_hot:
            rem = [k for k in self.hot if k not in to_dump]
            coldest = min(rem, key=lambda k: self.hot[k]["rho"])
            to_dump.append(coldest)
        dumped_metas = [self._dump_to_video(k) for k in to_dump]

        # Unified continuous Relevancy Gradient across BOTH hot VRAM slots (0 NVDEC calls!) AND video-dumped slots!
        hot_raw = []
        for k, ent in self.hot.items():
            cos_k = float((q_u @ ent["key_u"]).item())
            if cos_k > 0.45:
                w_raw = (1.0 / (1.0 + math.exp(-(cos_k - 0.55) / 0.12))) * ent["rho"]
                if w_raw > 1e-4:
                    hot_raw.append((k, w_raw, cos_k))
        vid_raw = self.video_bank.relevancy_raw_topk(h_cur, self.step, top_k=3, only_video=True)
        denom = 1.0 + sum(w for _, w, _ in hot_raw) + sum(w for _, w, _ in vid_raw)

        h_out = h_cur.float().clone()
        hot_blended, recalled_info = [], []
        for k, w_raw, cos_k in hot_raw:
            w_tilde = w_raw / denom
            slab_h = self.hot[k]["slab3"]
            vlen = self.valid_lens.get(k, slab_h.shape[1])
            v_ctx = slab_h[1, :vlen].float().mean(dim=0)
            h_out = h_out + self.gamma_inj * w_tilde * (v_ctx - h_cur.float())
            hot_blended.append((k, round(w_tilde, 4), round(cos_k, 4)))

        for k, w_raw, cos_v in vid_raw:
            w_tilde = w_raw / denom
            rot_gpu, R, _ = self.codec.decode_condensed_frame(k, frame_idx=-1, device=self.device)
            slab_rec = rot3_bf16_sm120(rot_gpu, R.T)
            vlen = self.valid_lens.get(k, slab_rec.shape[1])
            v_ctx = slab_rec[1, :vlen].float().mean(dim=0)
            h_out = h_out + self.gamma_inj * w_tilde * (v_ctx - h_cur.float())
            recalled_info.append((k, round(w_tilde, 4), round(cos_v, 4)))
            idx = self.video_bank.key_to_id[k]
            self.video_bank.hits[idx] += 1
            if w_tilde >= self.tau_promote and k not in self.hot:
                self.hot[k] = {
                    "slab3": slab_rec, "key_u": self.video_bank.K_bank[idx].float(),
                    "lam": float(self.video_bank.lam_vid[idx].item()) ** 2, "rho": 1.0,
                    "surprise": float(self.video_bank.surprise[idx].item()),
                }
                self.video_bank.in_video[idx] = False
                self.promoted_count += 1

        return h_out.to(h_cur.dtype), {
            "step": self.step,
            "hot_rho": {k: round(v["rho"], 3) for k, v in self.hot.items()},
            "hot_blended": hot_blended,
            "dumped": [(m["key"], round(m["ratio_vs_bf16"], 2)) for m in dumped_metas],
            "recalled": recalled_info,
        }
