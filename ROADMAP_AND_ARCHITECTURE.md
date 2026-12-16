# Blackwell `sm_120` Gated DeltaNet & Cake V1 — Architecture & Roadmap

Author: **Drakefire98**  
Core Principle: **Verify first, dogfood on real multi-million-token training, ship clean — zero fake benchmarks.**  
Lab Journal & Verified Discoveries: see [`BREAKTHROUGHS_AND_DISCOVERIES.md`](./BREAKTHROUGHS_AND_DISCOVERIES.md).

---

## 1. Release Ladder (Exact Order of Operations)

### Phase 1 — Publish `v1` Base Kernel (Current)
- **What:** Standalone native Blackwell `sm_120` CUDA C++ Gated DeltaNet (`D_HEAD = 128`) forward + 16-step-checkpointed exact FP32 backward kernel (`cuda/drakeyr_sm120.cu`), PyTorch autograd wrapper (`python/sm120_gdn.py`), zero-dep Rust FFI crate (`rust/src/lib.rs`), and BF16 ULP dead-zone mask (`drakeyr_ulp_mask_bf16`).
- **Why it works so cleanly:**
  - Register-resident `128×128` recurrent state (`s[128]` fwd, `ds[128]` bwd) + bank-conflict-free shared memory (`S_STRIDE = 129`).
  - Adaptive reverse-vs-recompute stability guard (`prod_dec >= 0.05f`): fast `1/dec` reverse-stepping when well-conditioned, automatic forward recompute from checkpoint when decay is steep.
  - Lock-free warp-shuffle `dk_1` reduction.
- **Verification gate (PASSED on RTX 5090, CUDA 13.0, PyTorch 2.14.1+cu130):**
  - Turnkey `.\build.ps1` (auto-MSVC detection) compiles cleanly with 0 warnings/errors.
  - `B=2, T=512, H=48, D=128`: `fwd_diff = 1.49e-08`, `bwd_diff = 3.84e-07`, `fwd = 2.78 ms`, `fwd+bwd = 26.00 ms`.
  - `B=4, T=512, H=48, D=128`: `fwd_diff = 1.86e-08`, `bwd_diff = 3.82e-07`, `fwd = 5.43 ms`, `fwd+bwd = 50.22 ms`.
  - `B=1, T=2048, H=48, D=128`: `fwd_diff = 1.68e-08`, `bwd_diff = 2.94e-07`, `fwd = 11.09 ms`, `fwd+bwd = 103.63 ms`.

---

### Phase 2 — Kernel `v2A`: Zero-Loss High-Throughput Blackwell Engine (PROVEN: UP TO `8.26×` FASTER THAN `v1`!)
Built in `cuda/drakeyr_sm120_v2.cu` + `python/sm120_gdn_v2.py` and verified head-to-head against `v1` via `bench/bench_v2_vs_v1.py` on RTX 5090 (`CUDA 13.0`):

**Verified Exact Parity (Zero Mathematical Loss):**
- `[FP32] B=2, T=128, H=48→48`: `fwd = 3.17e-08`, `bwd_max = 4.47e-07`
- `[FP32] B=2, T=173, H=16→48 (tile GQA, non-divisible T)`: `fwd = 2.79e-08`, `bwd_max = 4.36e-07`
- `[FP32] B=2, T=200, H=16→48 (interleave GQA)`: `fwd = 2.79e-08`, `bwd_max = 3.43e-07`
- `[STREAMING s_init → s_final]`: `y_diff = 0.00e+00`, `s_diff = 0.00e+00` (bit-identical!)
- `[TF32 Tensor Cores]`: `fwd = 2.39e-05`, `bwd_max = 2.62e-04`

**Verified Head-to-Head RTX 5090 Speedup (`v1` vs `v2A`, Zero-Copy BF16 + GQA `16→48`):**

| Shape (`B × T`, `H=16→48`, `D=128`) | Forward (`v1 → v2A`) | Fwd + Bwd (`v1 → v2A`) | Speedup |
|---|---:|---:|---:|
| `2 × 512` | `3.16 ms → 1.41 ms` (`2.25×`) | `26.35 ms → 4.20 ms` | **`6.28×`** |
| **`4 × 512`** | **`5.92 ms → 1.92 ms` (`3.08×`)** | **`53.24 ms → 6.45 ms`** | **`8.26×`** |
| `8 × 512` | `11.50 ms → 3.65 ms` (`3.15×`) | `80.45 ms → 12.31 ms` | **`6.54×`** |
| `2 × 1024` | `6.26 ms → 2.64 ms` (`2.37×`) | `55.53 ms → 8.78 ms` | **`6.33×`** |
| **`1 × 2048`** | **`12.71 ms → 4.50 ms` (`2.83×`)** | **`106.68 ms → 13.83 ms`** | **`7.72×`** |

**Additional `v2A+` Fused Kernels Verified on RTX 5090 (`B=4, T=512, H=48, D=128`):**
- **Fused Native-BF16 `RMSNorm(y, w) * SiLU(z)` (`norm_silu_gate_sm120`, contention-free grid-stride backward):** `PyTorch 1.45 ms → Fused SM120 0.20 ms` (**`7.34× FASTER`**).
- **TF32 vs Cast-BF16-TC check:** Pure `TF32` Tensor Core `bmm` (`6.50 ms`, `8.14×` vs `v1`, `2.39e-05` parity) beat cast-BF16 (`10.59 ms`) cleanly — zero-copy `TF32` kept as default.
- **Live End-to-End Full-Model Dogfood (`B=4, T=512`, 3.01B + 20.5B CPU-RAM PLE + 248K vocab):** jumped from `~1,150–1,200` (`v1`) to **`3,264–3,540` logged heal tok/s (`~3,700–4,000+` total with KD — `~3×` real end-to-end speedup!)** at `10.25 / 32.6 GB` VRAM, matching `v1` eval loss to `0.0003`. Completed `+25M` (`33M` cumulative) cleanly on both branches: **Cloud-3B** (`heal_val 35.39 → 22.77`, `kd_val 29.07 → 22.76`, nailed mug/bowl tracking & zero-echo TOS); **Yuri-3B** (`heal_val 36.58 → 22.52`, **`kd_val 12.91 → 9.12`** — single digits!).
- **Verified `v2A++` Fused `sm_120` Kernels & `v2B` Math on RTX 5090 (`B=4, T=512`, zero-loss parity):**
  - `Conv4-SiLU-L2Norm (10,240 ch × 18 layers)`: `3.328 ms → 0.531 ms` (**`6.27× FASTER`**), `dqkv_cos = 1.000000`, `dw_cos = 1.000000`.
  - `Online BF16 248K CE (V=248,320)`: `38.53 ms → 22.76 ms` (**`1.69× FASTER`**), `loss_diff = 4.78e-07`, `grad_cos = 0.999997`.
  - `RMSNorm (D=2048 × 49 calls)`: `0.521 ms → 0.291 ms` (**`1.79× FASTER`**), `dx_cos = 1.000000`, `dw_cos = 1.000000`.
  - `SwiGLU (6,144 × 24 calls)`: `0.421 ms → 0.257 ms` (**`1.64× FASTER`**), `dg_cos = 0.999996`, `du_cos = 0.999996`.
  - `Blackwell Native FP8 GEMM (torch._scaled_mm, 4096×2048×6144)`: `0.524 ms → 0.266 ms` (**`1.97× FASTER`**), `cos = 0.999288`.
  - `v2B Trig RoPE Cone Sparse Decode`: `T=2048` (`34.4%` kept, **`cos = 0.99999`**), `T=4096` (`17.2%` kept, **`cos = 0.99983`**), `T=8192` (`8.6%` kept, **`cos = 0.99188`**); GDN Clutter Prune `50%` volatile pruned, `pegged_drift = 0.0e+00`.
- **Verified `v2A++` / `v2A+++` / `v2B` End-to-End RTX 5090 Training Ladder (3.01B BF16 + 20.5B CPU-RAM PLE + 248K Vocab + Top-16 KD):**
  - `v1`: `~1,150` heal / `~1,200` total tok/s (`~20.5 GB`)
  - `v2A+` (`B=4`, `33M` run): `~3,300` heal / `~3,450` total tok/s (`~22.0 GB`)
  - `v2A++ BF16` (`B=8`, `ckpt=full`, FP32 AdamW): `5,189` heal / `~5,500` total tok/s (`23.95 GB`)
  - `v2A+++ FP8` (`B=8`, `ckpt=full`, FP32 AdamW, pre-quantized FP8 248K CE `2.50×`): `5,771–6,024` heal tok/s (`29.27 GB`)
  - **`v2B-FastOpt + Multi-Peg`** (`B=8`, `ckpt=gdn_only`, fused `sm_120` BF16-State AdamW Kernel 15 `-3.81 GB`, Multi-Peg `{7,11,15,23}`): **`5,940` heal / `6,303` total tok/s** (`25.46 GB`, better `d_heal`)
  - **`v2B-Top12 NoFrozenBwd + Multi-Peg`** (`grad_from=12`, `ckpt=gdn_only`, BF16-AdamW): **`8,778` heal / `9,313` total tok/s** (**`23.70 GB`**, `8.9 GB` free headroom)
  - **`v2B-Top12 NoFrozenBwd + HalfCkpt + Multi-Peg`** (`grad_from=12`, `ckpt=half`, BF16-AdamW): **`9,061` heal / `9,614` total tok/s** (**`28.65 GB`**, **`8.36×` vs `v1`**, zero WDDM spill; `9,024` total tok/s with Dual-PLE `blk.1 + blk.13` + seam stabilizer active!)
- **Verified Zero-Sync CUDA Kernel 14 (`drakeyr_v2_trig_cone_sparse_attn`, `D=256, R=64`):**
  - Flat $O(1)$ **`0.636–0.667 ms`** from `T=2K → 16K`: at `T=16,384`, **`95.7%` KV evicted**, **`cos = 0.99854`**, **`2.27×` faster than Flash SDPA** (`0.665 vs 1.508 ms`).
- **Verified Native `llama.cpp` (`qwen35.cpp`) Zero-VRAM `20.5B` CPU-RAM PLE Inference:**
  - `2.05 GB` `Q5_K_M` body + ONE shared `21.76 GB` `Q8_0` `--ple` CPU-RAM shard (`0.00 GB` GPU VRAM, packed via zero-dep Rust `ple_pack`): **`235–240 tok/s` in `~2.8 GB` net GPU VRAM** on RTX 5090 (`28.9 GB` VRAM free!).
- **Verified Passive Möbius `4vcache` Blackwell `NVENC`/`NVDEC` 2D Concept+Trait Informer & 1-Pass Double-Think (`python/v2b_mobius_4vcache.py`):**
  - Exact RoPE landing prediction (`blk.7`, `Δt = +128`): **`cos = 0.9999995`**.
  - Lossless `hevc_nvenc -preset p1 -tune lossless` + hardware `hevc_cuvid` (NVDEC): **`bit_err = 0.00e+00`** (bit-identical BF16, `0.1 ms` overlapped 4vcache wait).
  - Smooth linear 2D Concept+Trait Informer Image (`hevc_nvenc constqp` → `hevc_cuvid`): **`2.96×–4.08×` smaller** at **`cos = 0.9975–0.9997`** (`0%` CUDA SM cost).
  - Live `"red apple"` → `"sweet, tangy slice of pineapple"` span surgery raised coherence above baseline with zero prompt/weight edits; **1-Pass Double-Think consolidation** (`blk.5..8` + Multi-Peg) persisted the fix with overlay **100% OFF** (`feat = 0.008`, held-out `kd_val` improved `10.68 → 10.43`, zero control degradation).
- **Beyond Pure BF16 Ceiling (`v2A+++` / `25K–50K+ tok/s` Horizon):**
  - Blackwell native `sm_120` **FP8 / NVFP4 Tensor-Core GEMMs** + zero-recompute activations + `v2B` sparse/volatile-head compute skipping + scaled `200M–1B` token streaming corpus (so high-throughput runs never overfit a 36M-token pool).

Exact upgrades stacked into `v2A`:
1. **Native `__nv_bfloat16` zero-copy I/O:** Load/store `q, k, v, y, dy, dq, dk, dv` directly as BF16 while keeping recurrent state `S` and adjoint `dS` in FP32 (cuts global memory traffic ~2× and eliminates 5 `.float()` copy kernels per layer).
2. **Zero-copy GQA Q/K head indexing:** Accept un-repeated `H_qk` (e.g. `16`) and `H_v` (e.g. `48`) directly with a mode flag (`tile: h % H_qk` for llama.cpp/Qwen3.5 GGUF parity; `interleave: h / (H_v / H_qk)` for HF parity) — cuts Q/K global reads **3×**.
3. **Recurrent state I/O + packed document boundaries:** Add optional `s_init`, `s_final`, and `cu_seqlens` / reset mask so the same kernel powers:
   - `T = 1` fast recurrent streaming inference,
   - long-context chunked training (`32K–256K`), and
   - zero cross-document state bleed on packed training shards.
4. **Pre-Rotation Chunked WY Composition on Blackwell Tensor Cores (`C = 32 / 64`):**
   - Each GDN update `S_t = S_{t-1}(dec · I - β k kᵀ) + β k vᵀ` is an orthogonal Householder rotation/erasure in the `D`-dim subspace.
   - Instead of stepping `S` token-by-token on FP32 CUDA cores, compose `C` rotations in SRAM/Tensor Cores via the exact **WY representation (`I - W Yᵀ`)**, updating `S` once per chunk (`T / C` times) with **zero mathematical loss**.
   - Combine with 256-thread splitting (`64` floats/thread instead of `128`) or `__launch_bounds__` to prevent register spilling and raise SM120 occupancy.
5. **Templated `D_HEAD ∈ {64, 128}` + Training Pipe Upgrades *(status: `D_HEAD = 128` verified; `D_HEAD = 64` template + `Nsight Compute` capture queued before public `v2A` release)*:**
   - Support larger microbatches (`B = 6..8`, filling the 32 GB RTX 5090 instead of sitting at 10 GB) + fused chunked `248K`-vocab LM-head cross-entropy (eliminates the 35–45% vocab bottleneck).
   - **Dogfood gate:** Must match `v1` loss-per-step on real Cloud & Yuri training runs while proving real wall-clock `tok/s` gain + `Nsight Compute (ncu)` metrics before publishing `v2A`.

---

### Phase 3 — `v2B`: Charted Rotational Pegging + Dynamic Compression + CPU-RAM N-Gram Overlay
Built strictly *on top of* verified `v2A`, targeting higher effective throughput and intelligence per GB of VRAM:

1. **Pre-Rotation Compute & Trigonometric Landing Prediction (RoPE + GDN):**
   - Compute features in the canonical pre-rotation basis, then predict exact post-rotation landing subspaces via 2D RoPE trigonometry `(cos θΔt, sin θΔt)` and GDN decay trajectories before full-attention dispatch.
2. **Charted Persistence vs. Turnover Layer Maps:**
   - Profile per-layer, per-head state/attention heatmaps across the 3:1 Gated DeltaNet + Full Attention stack:
     - **Persistent Pegs (sinks / anchors):** High-persistence subspaces (e.g. final-layer attention sink heads) stay pinned in fast cache/SRAM and protected during training.
     - **Volatile Turnover Regions (clutter):** Decayed directions (`∏ dec → 0`) and KV blocks outside the predicted post-rotation query cone are evicted dynamically, opening rank-1 slots to fold in fresh compressed context.
   - **3D Cache / Dynamic Flash Rotational Pegging & 3-Layer GDN Pipelining:** Pin high-persistence peg states in SRAM/L2/3D V-Cache via TMA/ring-buffer rotation and pipeline the 3 back-to-back Gated DeltaNet blocks between full attention layers to minimize HBM round-trips.
   - **Dynamic Compressed Context Folding *(queued on top of eviction)*:** When decayed volatile clutter is evicted from a head/KV slot, immediately fold compressed summary vectors of cold context into the freed rank-1 slots (bounded-loss compression rather than pure dropping).
   - **Rotational Möbius Stripping & Cross-Layer Computation Borrowing *(queued for v2B/v2C)*:**
     - **Borrowed Compute (Eliminating Redundant `O(D²)` GEMMs):** Sub-calculations that match or contribute to equivalent calculations elsewhere (canonical pre-rotation projections, shared K/V or Householder WY bases, invariant subspace/n-gram features) are computed once, memoized, and borrowed directly via cheap `O(D)` rotational/phase twists instead of recomputed.
     - **Twisted Multi-Pass Depth:** Reuse the same compact GPU weights across orientation-flipped / orthogonally twisted Möbius passes so pass 2+ operates in complementary subspaces — increasing effective reasoning depth without adding GPU VRAM (strictly gated on held-out quality-per-wall-hour).
3. **Zero-VRAM CPU-RAM N-Gram Overlay (PLE):**
   - Layer a `20.5B` CPU-RAM Per-Layer Embedding (PLE) hash table (`0.00 GB` GPU VRAM, `~16 MB` GPU key/value/conv1d adapter injected at `blk.1`, double-buffered pinned async CPU ring pipe during training, lazy mmap in `llama.cpp` `qwen35.cpp` at inference) directly over the charted DeltaNet/Attention highway as a content-addressed shortcut.
   - Test an optional secondary `16 MB` PLE tap deeper in the trunk (e.g. `blk.13` alongside `blk.1`, reusing the exact same `0.00 GB` GPU-VRAM CPU table) so upper reasoning layers can read n-gram recall directly.
   - **Staged `v2B` Verification & Native Inference Stack (Ready to Build/Benchmark Post-Run):**
     - `python/v2b_rotational_pegging.py` (`profile_persistence_map`, `apply_rope_2d`, `trig_rope_cone_select_blocks`, `trig_cone_sparse_decode_attn`, `dynamic_gdn_clutter_prune`) & `bench/bench_v2a_ce_and_v2b.py`.
     - **Native `llama.cpp` `qwen35` Zero-VRAM PLE Loader** (`qwen35.cpp`, `models.h`, `llama-hparams.cpp`, `llama-model-loader.cpp`): auto-pins `per_layer_token_embd.weight` to CPU RAM even under `-ngl 99`, supports multi-tap `qwen35.ple.layers` (`[1]` or `[1, 13]`), and loads one shared `21.76 GB` `Q8_0` table via `--ple <table.gguf>`.
     - **Zero-Dep Rust GGUF PLE Packer (`ple_pack`):** `extract-table` (one shared `Q8_0` PLE shard) + `merge-body` (`~2.64 GB` Q5_K_M body + multi-layer `16.1 MB` PLE adapters).
     - **Quality Push, Closed-Loop Verification & Additional Post-Run Methods:** Expanded `2.5K–4K` Teacher KD; closed-loop `cargo test` Rust verification for **Yuri**; closed-loop simulated Twitch chat chaos / phonetic traps / dono bribes / multi-turn game-state switching for **Cloud**; plus Drake's additional queued post-run ceiling-breaking methods (all gated strictly on head-to-head held-out quality-per-wall-hour).
4. **Honest Scientific Proof Gate for `v2B`:**
   - Because clutter eviction/dynamic compression is **bounded-loss** (not exact like `v2A`), `v2B` MUST be benchmarked head-to-head against exact `v2A` on:
     - Held-out `val_ce` vs **tokens seen**, AND
     - Held-out `val_ce` vs **wall-clock hours**.
   - Only keep mechanisms that strictly win on real held-out quality-per-hour!

---

### Phase 3.5 — Unified Active Brain, Dual-Brain Plasticity & Video-Silicon Semi-Static Memory (BUILT & VERIFIED ON RTX 5090!)
Built & verified across `cuda/drakeyr_sm120_v2.cu` (Kernels `1–26b`), 6 zero-dep pure-Rust native modules (`rust_nvcodec`, `rust_afp`, `rust_wple`, `rust_droom`, `rust_mindgraph`, `rust_moment_hub`), and `distill-2b/yuri_unified_cortex.py`:

1. **Kernel 26a/26b & Pure-BF16 Scaling (`7,027 tok/s` Pure-BF16 @ `18.43 GB` VRAM, `11,355 tok/s` NVFP4 @ `21.08 GB`):**
   - `gdn_v2_interchunk_fwd_wmma_bf16_kernel` aliased `sm_M` in `sm_A` (`52 KB → 44 KB` SMEM → `2 CTAs/SM`, `+37%` faster).
   - Verified below `11.0` ppl that 4-bit NVFP4 stalls while **Pure-BF16** achieves **`74×` more `Δ ppl`/step**; paired with strided full-corpus `Yuri-35B` Top-16 scoring (`portal_topk_scorer.exe ... stride=19`, `teacher_ppl = 7.08`) for `Yuri-3B v2v` healing toward sub-`9` / `7.x` ppl!
2. **Golden Hardware Principle — 0% 3D, Semi-Static Zero-Calc Memory → Video Silicon (`enc=11%`, `dec=24%`, `sm=4%` on `nvidia-smi dmon`):**
   - **Internal to Yuri's Brain:** 2D Project Visual Blueprint Maps (`drakeyr_mindgraph.exe` `256×256×3` HEVC `29.6×–345×`), `.droom` NVMe Concept Rooms (`drakeyr_droom.exe` `26×` NVENC/NVDEC), Live MindScape skill tiles (`DynamicScratchpad4VCache` `4.07×`), and **`UnifiedVideoEpisodicTape`** (chunked 3-track mosaic: Visual/Project Map + Stereo Audio AFP + Just-Seen Working State → dual-channel analysis → NVENC SO(3) video math → NVDEC pure GPU math trajectory grounding → Kernel 18 `R^T` split back into 3 tracks!).
3. **Reworked Active Think + Planned Action Graph + Early-Trajectory Rewind:**
   - Replaced passive rambling `<think>` essays with explicit DAG Planned Action Graphs (`GROUND → PRESIM → ACT_STEP → VERIFY → REWIND_TO ckpt_N1 → FINAL`) + `rustc --edition 2021 --test` & `presim` verification + cleanly separated `final_output`.
   - Lifted unchanged `Yuri-3B v2u` (`heal_val=10.86`, `kd_val=2.89`, `415 tok/s`) from `0/18` → **`2/18` unseen Rust pass@1** with `3,578` live `ThinkPFrameGroundingCover` NVDEC pulls and flat `6.4 GB` VRAM.
4. **Dual-Brain Split & Sleep Consolidation Gate:**
   - **Brain 1 (Long-Term Firm + 20.5B Dual-Tap PLE + MoR 40L):** `0.0` runtime weight drift.
   - **Brain 2 (Short-Term Plastic Self-Play RLS @ `L11/L15/L23` + `drakeyr_wple.dll` + `BicameralDoubleThinkCortex`):** `1.11s` Live MindScape 1-Pass Instant-Learn (`rls23 = 1.0`, `0.0000` control leak!), automatic noisy-hunch pruning, and `/v1/sleep-consolidate` conflict-gated promotion into Brain 1 long-term training queues (`conflict <= 0.04`).

---

### Phase 4 — **Cake V1** (Open-Source Dual-Model Release Gate)
Only triggered **after** `v2v+` Pure-BF16 healing + Dual-Brain Active Cortex clear every hard gate:

- **Target Models:** Open-source distilled tiny-VRAM (`~2.06 GB` `Q5_K_M` GPU VRAM + shared CPU-RAM PLE shard, **`~415 tok/s`** on RTX 5090) **Cloud** (live VTuber / stream / memory / non-echoing safety) and **Yuri** (Rust/C++ coding / Active Planned Action Graphs / Live MindScape / Video Episodic Tape / honesty / alignment) packaged cleanly as **Cake V1**.
- **Hard Release Gates (No Exceptions — No Hyper-Coherence = No Release Yet):**
  - Clean single-digit validation perplexity (`ppl < 6–8`).
  - Strict zero-overlap held-out evals pass cleanly (`clean_stop >= 95%`, zero repetition loops).
  - Real live verification: Yuri writes compiling Rust (`cargo test` verified) & valid `<tool_call>` JSON with zero fake claims; Cloud nails multi-turn slot memory, priority order, canonical lore, and zero-echo TOS deflection.
  - Native `llama.cpp` (`qwen35.cpp` PLE loader) verified end-to-end with reproducible weights, quant recipe, and benchmark scripts.
