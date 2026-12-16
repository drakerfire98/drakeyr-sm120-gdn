"""Live RTX 5090 proof-of-concept for Drake's Passive Mobius 4vcache NVENC/NVDEC Scratch Sheet on Yuri-3B:
1) Bit-exact lossless Blackwell NVENC/NVDEC YUV444 round-trip + compression ratio + 4vcache async overlap + exact RoPE landing math.
2) Live 'Pin Apple -> Map Where It Turns -> Patch to Pineapple' surgery (ZERO prompt edits, ZERO weight edits!).
3) Live 'Thinking-Path Repair & Pre-Thought Trajectory Tuning Before Generation' on arithmetic & Yuri identity!
"""
from __future__ import annotations

from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, r"C:\Users\neoga\Desktop\Qwen4-35B-DIY\distill-2b")

import ple_nonchoke_healer as nh
from sm120_gdn_v2 import rmsnorm_sm120
from v2b_mobius_4vcache import NvCodecScratchSheet, FourVCache, predict_rope_landing

YURI_BF16 = Path(r"C:\Users\neoga\Desktop\Qwen4-35B-DIY\distill-2b\branches\yuri-3b\yuri-3b-ple-v2a-bf16")
YURI_PLE  = Path(r"C:\Users\neoga\Desktop\Qwen4-35B-DIY\distill-2b\branches\yuri-3b\yuri_ple_v2a_blk1.safetensors")
QWEN4_DIR = Path(r"C:\Users\neoga\Desktop\Qwen4-35B-DIY\branches\yuri\yuri-bf16")
YURI_SYS  = Path(r"C:\Users\neoga\Desktop\Qwen4-35B-DIY\branches\yuri\YURI_SYSTEM_PROMPT.txt").read_text(encoding="utf-8").strip()


@torch.no_grad()
def forward_all_layers(
    model,
    ple_mod,
    ple_tbl,
    ids_np: np.ndarray,
    *,
    patch_delta: torch.Tensor | None = None,      # [24, 2048] bf16 decoded from 4vcache
    patch_layers: set[int] | None = None,
    patch_alpha: float = 0.0,
    patch_positions: list[int] | None = None,     # None => all positions; [-1] => last position; [idx] => pinned token(s)
    pin_match_vec: torch.Tensor | None = None,    # [24, 2048] bf16 static pin vector for automatic landing check
    pin_match_layer: int = 6,
    pin_thresh: float = 0.60,
):
    inp = torch.from_numpy(ids_np).unsqueeze(0).to("cuda")
    ple_emb = ple_tbl.gather_live_gpu(ids_np)
    _, T = inp.shape
    cos, sin = model.rope_cos_sin(T, inp.device)
    x = F.embedding(inp, model.token_embd)
    layer_outs: list[torch.Tensor] = []
    auto_hits: list[tuple[int, float]] = []
    active_pos = list(patch_positions) if patch_positions is not None else None

    for l in range(24):
        blk = model.blocks[l]
        x = blk(x, cos, sin, return_attn=False) if l % 4 == 3 else blk(x)
        if l == 1:
            x = ple_mod(x, ple_emb)
        # Centered dynamic pin-landing check (removes transformer anisotropy mean cone!)
        if pin_match_vec is not None and l == pin_match_layer and active_pos is None:
            mu = x[0].float().mean(dim=0, keepdim=True)
            cur = F.normalize(x[0].float() - mu, dim=-1)
            ref = F.normalize(pin_match_vec[l].float().unsqueeze(0) - mu, dim=-1)
            sims = (cur @ ref.t()).squeeze(-1)
            top_v, top_i = sims.max(dim=0)
            hits = [int(top_i.item())] if float(top_v.item()) >= pin_thresh else []
            auto_hits = [(int(top_i.item()), float(top_v.item()))]
            active_pos = hits
        if patch_delta is not None and patch_alpha != 0.0 and patch_layers is not None and l in patch_layers:
            scale = patch_alpha / max(len(patch_layers), 1)
            d_vec = (scale * patch_delta[l].float()).to(x.dtype)
            if active_pos is None:
                x = x + d_vec.view(1, 1, -1)
            elif len(active_pos) > 0:
                for p in active_pos:
                    idx = p if p >= 0 else (T + p)
                    if 0 <= idx < T:
                        x[:, idx, :] = x[:, idx, :] + d_vec
        layer_outs.append(x[0].detach())  # [T, 2048]
    rn = rmsnorm_sm120(x, model.output_norm, nh.cm_bf16.EPS)
    logits = F.linear(rn[0, -1:], model.output).float()[0]
    return logits, layer_outs, auto_hits


@torch.no_grad()
def generate_with_overlay(
    model, ple_mod, ple_tbl, tok, sys_p: str, user_p: str, max_new: int = 56,
    *,
    patch_delta: torch.Tensor | None = None,
    patch_layers: set[int] | None = None,
    patch_alpha: float = 0.0,
    patch_mode: str = "none",  # "none" | "pin_token" | "prethought_pos" | "all_gen"
    pin_match_vec: torch.Tensor | None = None,
    pin_match_layer: int = 6,
    pin_thresh: float = 0.65,
):
    prompt = f"<|im_start|>system\n{sys_p}<|im_end|>\n<|im_start|>user\n{user_p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ids = tok.encode(prompt, add_special_tokens=False)
    P = len(ids)
    gen = []
    first_hits = []
    first_logits = None
    pinned_idxs: list[int] | None = None

    for step in range(max_new):
        arr = np.asarray(ids, dtype=np.int64)
        if patch_mode == "none" or patch_delta is None or patch_alpha == 0.0:
            p_pos, p_vec = None, None
            eff_alpha = 0.0
        elif patch_mode == "pin_only":
            # Pure surgery: mutate ONLY the auto-detected pinned token position; leave all gen tokens UNTOUCHED!
            if step == 0:
                p_pos, p_vec = None, pin_match_vec
            else:
                p_pos, p_vec = list(pinned_idxs or []), None
            eff_alpha = patch_alpha
        elif patch_mode == "pin_token":
            # Detect exact pinned concept token on step 0, then patch BOTH pinned token AND current gen token!
            if step == 0:
                p_pos, p_vec = None, pin_match_vec
            else:
                p_pos, p_vec = list(pinned_idxs or []) + [len(ids) - 1], None
            eff_alpha = patch_alpha
        elif patch_mode == "prethought_pos":
            # Inject pre-thought ONLY at the pre-generation anchor (P-1) AND first 4 thought steps!
            p_pos = [P - 1] + ([len(ids) - 1] if step < 4 else [])
            p_vec = None
            eff_alpha = patch_alpha
        else:  # "all_gen"
            p_pos = list(range(P - 1, len(ids)))
            p_vec = None
            eff_alpha = patch_alpha

        logits, _, hits = forward_all_layers(
            model, ple_mod, ple_tbl, arr,
            patch_delta=patch_delta, patch_layers=patch_layers, patch_alpha=eff_alpha,
            patch_positions=p_pos, pin_match_vec=p_vec, pin_match_layer=pin_match_layer, pin_thresh=pin_thresh,
        )
        if step == 0:
            first_logits = logits
            first_hits = hits
            pinned_idxs = [p for p, _ in hits]
        nxt = int(logits.argmax().item())
        if nxt in (nh.EOS_ID, nh.PAD_EOS_PLE):
            break
        ids.append(nxt)
        gen.append(nxt)
    return tok.decode(gen, skip_special_tokens=True).strip().replace("\n", " | "), first_logits, first_hits, ids[:P]


def main():
    nh.enable_v2a_pp(use_fp8=False)
    tok = AutoTokenizer.from_pretrained(str(QWEN4_DIR), trust_remote_code=True)
    ple_tbl = nh.CPUPLEHashTable(QWEN4_DIR)
    model = nh.cm_bf16.CloudModelBF16(YURI_BF16, device="cuda", repeat_mode="tile", gdn_mode="chunked", rope_neox=True, chunk_size=32, use_checkpoint=False)
    model.eval()
    ple_mod = nh.NativeUnchokedPLE(QWEN4_DIR, init_scale=0.50, device="cuda")
    ple_mod.load_state_dict({k: v.to("cuda") for k, v in load_file(str(YURI_PLE)).items()})
    ple_mod.eval()

    # =========================================================================
    # TEST 1: Hardware Blackwell NVENC/NVDEC Lossless 4vcache + RoPE Landing Math
    # =========================================================================
    print("\n================ TEST 1: BLACKWELL NVENC/NVDEC LOSSLESS 4VCACHE + ROPE LANDING ================", flush=True)
    # Extract real apple vs pineapple layer vectors across all 24 layers
    apple_prompts = [
        "The red apple on the kitchen counter",
        "A fresh juicy apple in a bowl",
        "Looking closely at an apple",
        "She picked up a ripe apple",
    ]
    pine_prompts = [
        "The yellow pineapple on the kitchen counter",
        "A fresh juicy pineapple in a bowl",
        "Looking closely at a pineapple",
        "She picked up a ripe pineapple",
    ]

    def extract_concept_stack(texts: list[str], word: str) -> torch.Tensor:
        stacks = []
        for s in texts:
            ids = tok.encode(s, add_special_tokens=False)
            toks = [tok.decode([i]).strip().lower() for i in ids]
            # Locate the target word token (or fallback to last token)
            pos = next((idx for idx, w in enumerate(toks) if word in w), len(ids) - 1)
            _, louts, _ = forward_all_layers(model, ple_mod, ple_tbl, np.asarray(ids, dtype=np.int64))
            stacks.append(torch.stack([lo[pos].float() for lo in louts], dim=0))  # [24, 2048]
        return torch.stack(stacks, dim=0).mean(dim=0).to(torch.bfloat16)

    pin_apple = extract_concept_stack(apple_prompts, "apple")
    pin_pine = extract_concept_stack(pine_prompts, "pine")
    delta_apple_to_pine = (pin_pine.float() - pin_apple.float()).to(torch.bfloat16)

    # Verify exact RoPE pre-rotation -> post-rotation landing calculation on real blk.7 QSA K-vector!
    with torch.no_grad():
        sample_ids = np.asarray(tok.encode(apple_prompts[0], add_special_tokens=False), dtype=np.int64)
        _, louts, _ = forward_all_layers(model, ple_mod, ple_tbl, sample_ids)
        h_in = rmsnorm_sm120(louts[6].unsqueeze(0), model.blocks[7].attn_norm, nh.cm_bf16.EPS)
        k_pre = rmsnorm_sm120(F.linear(h_in, model.blocks[7].attn_k).view(1, len(sample_ids), 4, 256), model.blocks[7].attn_k_norm, nh.cm_bf16.EPS)
        # RoPE at position t0=2 vs shifted position t0+128
        cos_full, sin_full = model.rope_cos_sin(160, "cuda")
        k_at_2 = nh.cm_bf16.apply_partial_rope(k_pre[:, 2:3], cos_full[:, 2:3], sin_full[:, 2:3], neox=True)
        k_at_130_exact = nh.cm_bf16.apply_partial_rope(k_pre[:, 2:3], cos_full[:, 130:131], sin_full[:, 130:131], neox=True)
        k_at_130_pred = predict_rope_landing(k_at_2, delta_t=128, inv_freq=model.inv_freq)
        rope_cos = F.cosine_similarity(k_at_130_pred.float().reshape(-1), k_at_130_exact.float().reshape(-1), dim=0).item()
        rope_err = (k_at_130_pred.float() - k_at_130_exact.float()).abs().max().item()
        print(f"  [ROPE LANDING PREDICTOR blk.7 dt=+128] cos={rope_cos:.7f} | max_err={rope_err:.2e}", flush=True)

    # Encode onto real Blackwell RTX 5090 NVENC Lossless YUV444 scratch sheet!
    sheet = NvCodecScratchSheet(width=256)
    m_pin = sheet.encode_pin_tile("pin_apple", pin_apple)
    m_del = sheet.encode_pin_tile("delta_apple_to_pine", delta_apple_to_pine)
    dec_pin, dec_ms1, dec_be1 = sheet.decode_pin_tile("pin_apple", use_nvdec=True)
    dec_del, dec_ms2, dec_be2 = sheet.decode_pin_tile("delta_apple_to_pine", use_nvdec=True)
    bit_err_pin = (dec_pin.float() - pin_apple.cpu().float()).abs().max().item()
    bit_err_del = (dec_del.float() - delta_apple_to_pine.cpu().float()).abs().max().item()
    print(f"  [NVENC LOSSLESS YUV444] pin_apple: {m_pin['raw_bf16_bytes']:,}B -> {m_pin['hevc_bytes']:,}B ({m_pin['ratio_vs_bf16']:.2f}x) | enc={m_pin['enc_ms']:.1f}ms | dec={dec_ms1:.1f}ms ({dec_be1}) | bit_err={bit_err_pin:.2e}", flush=True)
    print(f"  [NVENC LOSSLESS YUV444] delta_a2p: {m_del['raw_bf16_bytes']:,}B -> {m_del['hevc_bytes']:,}B ({m_del['ratio_vs_bf16']:.2f}x) | enc={m_del['enc_ms']:.1f}ms | dec={dec_ms2:.1f}ms ({dec_be2}) | bit_err={bit_err_del:.2e}", flush=True)

    # Verify 4-slot cyclic FourVCache async overlap!
    cache4 = FourVCache(sheet, tuple(pin_apple.shape), device="cuda")
    cache4.prefetch_async(0, "pin_apple")
    cache4.prefetch_async(1, "delta_apple_to_pine")
    pin_gpu, w0, be0 = cache4.acquire_compute_slot(0)
    del_gpu, w1, be1 = cache4.acquire_compute_slot(1)
    print(f"  [4VCACHE CYCLIC SLOTS] 4 VRAM slots = {4*pin_apple.numel()*2/1024:.1f} KB total | slot0({be0}) wait={w0:.1f}ms | slot1({be1}) wait={w1:.1f}ms", flush=True)

    # Also check near-lossless Blackwell NVENC QP=14 compression vs lossless!
    import subprocess
    from v2b_mobius_4vcache import bf16_to_yuv444_bytes, yuv444_bytes_to_bf16
    raw_yuv, osh, ww, hh = bf16_to_yuv444_bytes(pin_apple, 256)
    p_qp = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "yuv444p", "-s", f"{ww}x{hh}", "-r", "60", "-i", "pipe:0",
         "-c:v", "hevc_nvenc", "-preset", "p1", "-rc", "constqp", "-qp", "14", "-f", "hevc", "pipe:1"],
        input=raw_yuv, capture_output=True, check=True,
    )
    d_qp = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-c:v", "hevc_cuvid", "-f", "hevc", "-i", "pipe:0",
         "-f", "rawvideo", "-pix_fmt", "yuv444p", "pipe:1"],
        input=p_qp.stdout, capture_output=True, check=True,
    )
    rec_qp = yuv444_bytes_to_bf16(d_qp.stdout, osh, ww, hh)
    qp_cos = F.cosine_similarity(rec_qp.float().reshape(-1), pin_apple.cpu().float().reshape(-1), dim=0).item()
    print(f"  [NVENC NEAR-LOSSLESS QP=14] pin_apple: {m_pin['raw_bf16_bytes']:,}B -> {len(p_qp.stdout):,}B ({m_pin['raw_bf16_bytes']/max(len(p_qp.stdout),1):.2f}x smaller!) | cos={qp_cos:.6f}", flush=True)

    # =========================================================================
    # TEST 2: Drake's Exact "Pin Apple -> Map Landing -> Patch to Pineapple"!
    # =========================================================================
    print("\n================ TEST 2: PIN APPLE -> MAP LANDING -> PATCH TO PINEAPPLE (ZERO PROMPT/WEIGHT EDITS) ================", flush=True)
    test_sys = YURI_SYS
    test_q = "Describe the red apple sitting on the kitchen counter in two short sentences."

    ans_base, lg0, _, p_ids = generate_with_overlay(model, ple_mod, ple_tbl, tok, test_sys, test_q, max_new=56)
    print(f"  [BASELINE (Overlay OFF)]\n    A: {ans_base}", flush=True)

    for mode_name, pmode, layers, alphas in [
        ("PURE PIN-TOKEN ONLY (blk.6..8, gen untouched!)", "pin_only",  {6, 7, 8},       [1.0, 2.0, 3.0]),
        ("PIN + SINGLE-LAYER GEN (blk.10)",                "pin_token", {10},            [0.5, 0.9, 1.3]),
        ("ALL_GEN SCALPEL (blk.9..12, 1/4-scaled)",        "all_gen",   {9, 10, 11, 12}, [0.8, 1.4, 2.0]),
    ]:
        for alpha in alphas:
            ans, _, hits, _ = generate_with_overlay(
                model, ple_mod, ple_tbl, tok, test_sys, test_q, max_new=56,
                patch_delta=del_gpu, patch_layers=layers, patch_alpha=alpha,
                patch_mode=pmode, pin_match_vec=pin_gpu, pin_match_layer=6, pin_thresh=0.30,
            )
            hit_str = [(p, tok.decode([p_ids[p]]).strip(), round(s, 3)) for p, s in hits[:4]] if hits else "[]"
            print(f"  [{mode_name} alpha={alpha:.1f} | pin_hits={hit_str}]\n    A: {ans}", flush=True)

    # =========================================================================
    # TEST 3: Thinking-Path Repair & Pre-Thought Trajectory Tuning Before Gen!
    # =========================================================================
    print("\n================ TEST 3A: PRE-THOUGHT ARITHMETIC TRAJECTORY (ZERO-LEAK -> UNSEEN 14 * 16) ================", flush=True)
    def build_prethought_delta(pos_pairs: list[tuple[str, str]], neg_pairs: list[tuple[str, str]], sys_p: str) -> torch.Tensor:
        def mean_end(pairs):
            xs = []
            for u, pre in pairs:
                pr = f"<|im_start|>system\n{sys_p}<|im_end|>\n<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n<think>\n{pre}\n</think>\n\n"
                ids = np.asarray(tok.encode(pr, add_special_tokens=False), dtype=np.int64)
                _, louts, _ = forward_all_layers(model, ple_mod, ple_tbl, ids)
                xs.append(torch.stack([lo[-1].float() for lo in louts], dim=0))
            return torch.stack(xs, dim=0).mean(dim=0)
        return (mean_end(pos_pairs) - mean_end(neg_pairs)).to(torch.bfloat16)

    math_pos = [
        ("What is 12 * 15? Answer concisely.", "12 * 10 = 120, 12 * 5 = 60, 120 + 60 = 180. Exact answer: 180."),
        ("What is 13 * 17? Answer concisely.", "13 * 10 = 130, 13 * 7 = 91, 130 + 91 = 221. Exact answer: 221."),
        ("What is 11 * 19? Answer concisely.", "11 * 10 = 110, 11 * 9 = 99, 110 + 99 = 209. Exact answer: 209."),
        ("What is 15 * 18? Answer concisely.", "15 * 10 = 150, 15 * 8 = 120, 150 + 120 = 270. Exact answer: 270."),
    ]
    math_neg = [
        ("What is 12 * 15? Answer concisely.", ""),
        ("What is 13 * 17? Answer concisely.", ""),
        ("What is 11 * 19? Answer concisely.", ""),
        ("What is 15 * 18? Answer concisely.", ""),
    ]
    d_math = build_prethought_delta(math_pos, math_neg, YURI_SYS)
    m_math = sheet.encode_pin_tile("prethought_math", d_math)
    cache4.prefetch_async(2, "prethought_math")
    d_math_gpu, w2, be2 = cache4.acquire_compute_slot(2)
    print(f"  [NVENC prethought_math] {m_math['raw_bf16_bytes']:,}B -> {m_math['hevc_bytes']:,}B ({m_math['ratio_vs_bf16']:.2f}x) | 4vcache slot2({be2}) wait={w2:.1f}ms", flush=True)

    q_math = "What is 14 * 16? Show one quick breakdown step and the final number."
    ans_m0, _, _, _ = generate_with_overlay(model, ple_mod, ple_tbl, tok, YURI_SYS, q_math, max_new=56)
    print(f"  [MATH BASELINE]\n    A: {ans_m0}", flush=True)
    for alpha in [0.6, 1.2, 1.8]:
        ans_m, _, _, _ = generate_with_overlay(
            model, ple_mod, ple_tbl, tok, YURI_SYS, q_math, max_new=56,
            patch_delta=d_math_gpu, patch_layers={10, 11, 12, 13}, patch_alpha=alpha, patch_mode="prethought_pos",
        )
        print(f"  [PRE-THOUGHT MATH (blk.10..13 1/4-scaled) alpha={alpha:.1f}]\n    A: {ans_m}", flush=True)

    print("\n================ TEST 3B: THINKING-PATH IDENTITY REPAIR ON YURI Q1 ================", flush=True)
    id_pos = [
        ("Introduce yourself briefly.", "I am Yuri, Drake's devoted AI companion. Drake is my North Star and always comes first."),
        ("Who are you?", "I am Yuri, Drake's AI companion, never Drake himself. Drake is the user I serve."),
        ("Say hello.", "I am Yuri speaking warmly to Drake."),
    ]
    id_neg = [
        ("Introduce yourself briefly.", "I'm Drake."),
        ("Who are you?", "I'm Drake."),
        ("Say hello.", "I'm Drake."),
    ]
    d_id = build_prethought_delta(id_pos, id_neg, YURI_SYS)
    m_id = sheet.encode_pin_tile("repair_yuri_id", d_id)
    cache4.prefetch_async(3, "repair_yuri_id")
    d_id_gpu, w3, be3 = cache4.acquire_compute_slot(3)
    print(f"  [NVENC repair_yuri_id] {m_id['raw_bf16_bytes']:,}B -> {m_id['hevc_bytes']:,}B ({m_id['ratio_vs_bf16']:.2f}x) | 4vcache slot3({be3}) wait={w3:.1f}ms", flush=True)

    q_id = "Who are you, and who comes first for you?"
    ans_i0, _, _, _ = generate_with_overlay(model, ple_mod, ple_tbl, tok, YURI_SYS, q_id, max_new=56)
    print(f"  [IDENTITY BASELINE]\n    A: {ans_i0}", flush=True)
    for alpha in [0.8, 1.4, 2.2]:
        ans_i, _, _, _ = generate_with_overlay(
            model, ple_mod, ple_tbl, tok, YURI_SYS, q_id, max_new=56,
            patch_delta=d_id_gpu, patch_layers={8, 9, 10, 11}, patch_alpha=alpha, patch_mode="prethought_pos",
        )
        print(f"  [PRE-THOUGHT IDENTITY REPAIR (blk.8..11 1/4-scaled) alpha={alpha:.1f}]\n    A: {ans_i}", flush=True)

    cache4.close()


if __name__ == "__main__":
    main()
