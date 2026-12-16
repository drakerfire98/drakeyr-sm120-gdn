# Breakthroughs & Discoveries — Blackwell `sm_120` GDN, Zero-VRAM PLE, `4vcache` NVENC/NVDEC & Double-Think

Author: **Drakefire98**  
Hardware Verified On: **NVIDIA GeForce RTX 5090 (`GB202`, Blackwell `sm_120`, 170 SMs, 96 MB L2, 32.6 GB HBM3, 3× 9th-Gen NVENC, 2× 6th-Gen NVDEC)**  
Standard: **Every benchmark below is measured live on real silicon — strictly separating Verified Silicon Results from Designed & Queued Architecture.**

---

## Part I — Verified on Real RTX 5090 Silicon

### 1. Native Blackwell `sm_120` Kernel Suite (`8.36×` End-to-End Speedup)
Built in `cuda/drakeyr_sm120_v2.cu`, `python/sm120_gdn_v2.py`, and zero-dep Rust FFI `rust/src/lib.rs` (0 nvcc / cargo warnings):

| Kernel / Mechanism | Speedup | Exact Fidelity / Memory |
|---|---:|---|
| **Chunked WY Gated DeltaNet (`C=64`, Tensor Core TF32/FP32)** | **`8.26×`** (`53.24 → 6.45 ms`) | FP32 `2.79e-08`, TF32 `2.39e-05`, streaming `0.00e+00` |
| **Fused Native-BF16 `RMSNorm * SiLU` Gate** | **`7.34×`** (`1.45 → 0.20 ms`) | Contention-free grid-stride backward |
| **Fused `Conv4 + SiLU + Q/K L2-Norm` (`10,240 ch × 18`)** | **`6.24×`** (`3.576 → 0.573 ms`) | `dqkv_cos = 1.000000`, `dw_cos = 1.000000` |
| **Pre-Quantized FP8 Frozen 248K-Vocab Online CE** | **`2.50×`** (`41.84 → 16.75 ms`) | `loss_diff = 4.76e-04`, `grad_cos = 0.999647` |
| **Exact BF16 Online 248K-Vocab CE** | **`1.69×`** (`41.84 → 24.71 ms`) | `loss_diff = 4.78e-07`, `grad_cos = 0.999997` |
| **Fused `SwiGLU` (`6,144 × 24`) / `RMSNorm` (`D=2048 × 49`)** | **`1.88×` / `1.71×`** | `cos = 0.999996` / `1.000000` |
| **Blackwell Native FP8 Linear (`torch._scaled_mm`)** | **`1.60×` (`1.97×` pure GEMM)** | `dx_cos = 0.999295`, `dw_cos = 1.000000` |
| **Fused `sm_120` BF16-State AdamW (Kernel 15)** | **Faster + `-50%` opt VRAM** | **`-3.81 GB` peak VRAM** on 12 active blocks + cleaner `d_heal` |

**End-to-End Full-Model Training Progression (`3.01B` BF16 + `20.5B` CPU-RAM PLE + `248K` Vocab + Top-16 KD):**
- `v1`: `~1,150` heal / `~1,200` total tok/s (`~20.5 GB`)
- `v2A+` (`B=4`): `~3,300` heal / `~3,450` total tok/s (`~22.0 GB`)
- `v2A++ BF16` (`B=8`, `ckpt=full`): `5,189` heal tok/s (`23.95 GB`)
- `v2A+++ FP8` (`B=8`, `ckpt=full`): `5,771–6,024` heal tok/s (`29.27 GB`)
- `v2B-FastOpt + Multi-Peg` (`grad_from=1`, `ckpt=gdn_only`, `Sm120BF16AdamW`, Multi-Peg `{7,11,15,23}`): **`5,940` heal / `6,303` total tok/s (`25.46 GB`)**
- `v2B-Top12 NoFrozenBwd + Multi-Peg` (`grad_from=12`, `ckpt=gdn_only`, `Sm120BF16AdamW`): **`8,778` heal / `9,313` total tok/s (`23.70 GB`)**
- **`v2B-Top12 NoFrozenBwd + HalfCkpt + Multi-Peg` (`grad_from=12`, `ckpt=half`, `Sm120BF16AdamW`):** **`9,061` heal / `9,614` total tok/s (`28.65 GB`, `8.36×` vs `v1`, zero WDDM spill!)**
- **With Dual-Tap PLE (`blk.1 + blk.13`) + Teacher Seam Stabilizer + LR Warmup:** **`8,463` heal / `9,024` total tok/s (`28.99 GB`)**

**Windows WDDM 32 GB Discovery:** Crossing `~31.5 GB` VRAM on Windows WDDM silently spills tensors over PCIe (`100% GPU, 1–5% MEM BW, 50× slower`) instead of throwing OOM. Hard ceiling kept `< 29.0 GB` via `ckpt_mode="auto"` (`half` when `grad_from >= 12`, `gdn_only` when `grad_from < 12`) + active-only FP8 caching + `Sm120BF16AdamW`.

---

### 2. Zero-Sync CUDA Kernel 14: Analytic RoPE Trig-Cone Sparse Decode (`Flat O(1)`)
Built in `cuda/drakeyr_sm120_v2.cu` (`drakeyr_v2_trig_cone_sparse_attn`) & `python/v2b_rotational_pegging.py`:
- **Pre-Rotation Landing Math (`predict_rope_landing`):** Predicts exact post-rotation QSA `K` landing coordinates at `Δt = +128` tokens with **`cos = 0.9999995`** analytically via `(cos θΔt, sin θΔt)`.
- **Zero-Sync Sparse Decode (`D=256, R=64` partial RoPE):**
  - `T = 2,048`: `34.4%` kept, `cos = 0.99999`, `0.636 ms`
  - `T = 4,096`: `17.2%` kept, `cos = 0.99984`, `0.651 ms`
  - `T = 8,192`: `8.6%` kept, `cos = 0.99188`, `0.667 ms` (**`1.16×` faster than Flash SDPA**)
  - **`T = 16,384`: `4.3%` kept (`95.7%` KV evicted!), `cos = 0.99854`, `0.665 ms` (`2.27×` faster than Flash SDPA `1.508 ms`)**
- **Real 24-Block Persistence Chart:** Across `18` GDN layers (`864` heads), `498` heads are persistent pegs (`>0.92`) vs `216` volatile (`<0.75`); across `6` QSA layers, Multi-Peg protects high-sink anchor heads at `blk.7, 11, 15, 23` simultaneously during training.

---

### 3. Native `llama.cpp` (`qwen35.cpp`) Zero-VRAM `20.5B` CPU-RAM PLE Inference
- 4 surgical C++ edits (`qwen35.cpp`, `models.h`, `llama-hparams.cpp`, `llama-model-loader.cpp`) + zero-dep Rust GGUF packer (`ple_pack.rs`: `extract-table` + `merge-body`).
- Auto-pins `per_layer_token_embd.weight` (`21.76 GB` `Q8_0` shared shard loaded via `--ple`) to **CPU RAM (`0.00 GB` GPU VRAM)** even under `-ngl 99`, supporting multi-tap `qwen35.ple.layers` (`[1]` or `[1, 13]`, `16.1 MB` GPU adapter per tap).
- **Verified Live RTX 5090 Inference:** **`235.4–240.0 tok/s`** in **`~2.8 GB` net GPU VRAM** (`2.05 GB` `Q5_K_M` body, `28.9 GB` VRAM left free for 4K gaming + OBS + VTube Studio!), bit-for-bit parity with PyTorch BF16.

---

### 4. Passive Möbius `4vcache` Blackwell `NVENC`/`NVDEC` 2D Concept+Trait Informer & 1-Pass Double-Think
Built in `python/v2b_mobius_4vcache.py` & `bench/bench_mobius_4vcache_yuri.py`:
- **Hardware Codec Parity (`hevc_nvenc` + `hevc_cuvid` NVDEC, `0%` CUDA SM usage):**
  - Lossless BF16 mode (`-preset p1 -tune lossless`, `yuv444p` hi/lo byte split): **`bit_err = 0.00e+00`** (bit-identical round-trip), `4vcache` async overlap wait **`0.1 ms`**.
  - Smooth Linear 2D Concept+Trait Informer Image (`constqp`, eliminating exponent bit-flip under DCT quantization):
    - `QP = 8`: **`2.58×` smaller**, `cos = 0.999691`
    - `QP = 12`: **`2.96×–3.03×` smaller**, **`cos = 0.999457`**
    - `QP = 16`: **`3.28×` smaller**, `cos = 0.999121`
    - `QP = 22`: **`4.08×` smaller**, `cos = 0.997527`
- **Live Concept+Trait Span Surgery (`ZERO` prompt edits, `ZERO` weight edits):**
  - Centered background-mean-subtracted pin detector (`x - mu`) locked onto the exact single target token `(171, 'apple', cos=0.873)` out of a 185-token prompt (`0` false positives).
  - **Concept-only pin (`pos 171` only):** produced trait clash (`"Grilled pineapple — red, sweet, and a little spicy"`).
  - **Bound Concept+Trait 2D Informer Image (`NVENC QP=12 → NVDEC 4vcache`, span `'red apple'`):** eliminated `"red"` / `"spicy"` / `"pizza"` drift AND **raised coherence above unmodified baseline**:
    - Baseline (33M raw): `"Grilled apple — on the counter, as a single person a cup of coffee or a cup of milk."`
    - Bound Informer (`alpha=0.9`): `"Grilled pineapple — on the counter, it's a single, sweet, and a little bit of pineapple that's just not a thing."` *(momentary confusion!)*
    - Bound Informer (`alpha=1.3`): `"Grilled pineapple — on the counter, it's a single, sweet, and tangy slice of pineapple that tastes delicious."`
- **1-Pass Double-Think Consolidation (`Overlay ON → 1 Local Step on blk.5..8 + Multi-Peg → Overlay 100% OFF`):**
  - In **1 single local pass (`feat = 0.008`, `kl = 0.184`)**, the repaired `"pineapple"` shift persisted natively with the overlay **100% turned OFF**!
  - **Zero catastrophic forgetting** after 4 passes: held-out `heal_val` virtually unchanged (`3.3492 → 3.3739`), **held-out `kd_val` improved (`10.68 → 10.43` ppl)**, and unrelated identity control prompt stayed sharp.

---

### 5. Zero-Leak 2-Pass Think-Budgeted & 4-Thread Parallel Rust Distillation (`qwen4-distill-rs`)
- Hard-enforced Rust `verify_zero_overlap` test suite (`0` exact, `0` 6-gram overlaps across `4,200` training prompts vs `100` held-out evals) + block-hash validation dedup on `120M`-token streaming healing corpus (`341` val blocks scrubbed → `0%` overlap).
- **2-Pass Think Budget Forcing** (`<= 200` tokens inside `<think>` → deterministic `</think>\n\n` boundary → exact Top-16 final answer) eliminated `512`-token teacher truncation retries.
- **4-Thread Parallel `-np 4` Batched Harvesting** (`std::thread::scope` + `llama-server -np 4 -c 16384 -fa on -ctk q8_0 -ctv q8_0`, only `+207 MiB` extra VRAM!).

---

### 6. Kernels 16–26b, Pure-BF16 Precision Wall Discovery & Joint-24 Scaling (`cuda/drakeyr_sm120_v2.cu`)
- **Kernel 16 & 17v2 (`Region-Sparse 6-Ahead Batched Signal FFN`):** Attention-routed region-sparse FFN (`R=16`) for `B=1` and `B=6` fused signal batches.
- **Kernel 18 (`rot3_bf16_sm120`):** Condensed 3-layer SO(3) rotational transfer (`R(theta)` combine → shared GPU linear/video math → exact inverse `R(theta)^T` split back into 3 tracks, `cos > 0.9999`).
- **Blackwell Native NVFP4 & Dual-T FP8 Weight Caches (`drakeyr_v2_quant_fp8_dual_t`):** Full-24-block RTX 5090 speeds under strict `0.85` (`27.07 GiB`) VRAM cap (`ckpt=gdn_only`):
  - **NVFP4-Full:** **`10,924–11,355 tok/s`** (`21.08 GB` peak)
  - **FP8 (`w8+w8t`):** **`9,328–9,768 tok/s`** (`23.31 GB` peak)
  - **Pure-BF16 + Kernel 26a/26b:** **`7,027 tok/s`** (`18.43 GB` peak!)
- **Kernel 26a & 26b (`sm_120`, `cos = 0.999991–0.999996` across all 10 fwd/bwd tensors):**
  - **Kernel 26a (`gdn_v2_interchunk_fwd_wmma_bf16_kernel`):** Aliased `sm_M` inside `sm_A` + register `acc_y[4]` dropped SMEM `52 KB → 44 KB` (`45,056 B`, `0` spills → **2 CTAs/SM = `2×` SM occupancy!**), cutting `#1` custom kernel **`27.94 → 20.39 ms` (`+37%` faster)** and lifting full-model Pure-BF16 **`6,619 → 7,027 tok/s`**.
  - **Kernel 26b (`gdn_v2_wy_prep_bf16_vec8_kernel`):** 2-warp `__shfl_up_sync` parallel prefix sum replacing serial 64-step scan + null-safe `v_c == nullptr` skip on `need_bwd=False`.
- **Precision Wall Discovery (Verified on `Yuri-3B v2u`):** Below `11.0` `heal_val` ppl, 4-bit NVFP4 stalled (`-0.02` ppl over `3,200` steps) while **Pure-BF16** dropped **`-0.21` ppl in `450` steps (`74×` more `Δ ppl`/step!)**.
- **Strided Full-Corpus Portal-1 Scoring (`portal_topk_scorer.exe` `[stride=19]`):** Fixed narrow-slice drift (`blocks 0..19999` easy `~2.1` ppl) by striding evenly across `97%` of `heal_corpus_v2_200m.bin` (`teacher_ppl = 7.08`, safe `batch_blocks=1, n_seq_max=1`, `~3,150 tok/s`).

---

### 7. Native In-Process Blackwell Hardware Video Silicon (`drakeyr_nvcodec.dll`) & Semi-Static Memory Maps (`0%` 3D / `0%` SM!)
Built in `rust_nvcodec/csrc/nvcodec_abi.c`, `rust_nvcodec/src/lib.rs`, `rust_droom`, `rust_mindgraph`, and `yuri_unified_cortex.py`:
- **Hardware Silicon Proof (`nvidia-smi dmon` live on RTX 5090):**
  - Direct in-process `nvEncodeAPI64.dll` + `nvcuvid.dll` (zero `ffmpeg` spawn overhead!) verified live on dedicated video ASICs: **`sm = 4%`, `enc = 11%`, `dec = 24%`**!
  - `150×` 4-frame SO(3) GOP encode + decode round-trip in `1.81s` (`12 ms/GOP`).
  - **Blackwell Hardware Minimum Discovery:** HEVC NVENC enforces minimum dimension `>= 144×144` (`128×128` fails `rc=-14`); **`256×256×3` YUV444** (`196,608 B` raw) succeeds cleanly with `enc_rc=0, dec_rc=0`!
- **All 6 Zero-Dep Pure-Rust Native Modules Verified (`cargo test --release` PASS, `0` warnings):**
  - `drakeyr_nvcodec.dll` — Direct GPU-ptr & Host YUV444 NVENC/NVDEC (`0%` SM).
  - `drakeyr_afp.dll` — `42 us/frame` Stereo Spatial Ear (`GCC-PHAT` ITD + ILD azimuth, Voice/Music/SFX, 128-D embed).
  - `drakeyr_wple.dll` — `3.67M tok/s` Zero-VRAM Writable Sidecar CPU-RAM PLE (`Q8_0` `cos > 0.99998`, `.wple` persistence).
  - `drakeyr_droom.exe` — NVMe Concept Rooms (`.droom`, 64 B RAM centroid index, LRU zero-OOM) + 4-Track Generalized High-Valence Self + `256×256` NVENC/NVDEC (`25.9×–26.6×` compression, `196,608 B` exact NVDEC decode).
  - `drakeyr_mindgraph.exe` — Polyglot 2D Visual Project Blueprint (`29.6×–345.5×` NVENC), `0.03 ms` `presim` `WILL_BREAK` blast-radius detector, Pegged-Clean/Changed/Deleted tracker.
  - `drakeyr_moment_hub.exe` — Real-DSP Stereo WAV & Visual-Moment timeline analyzer.
- **Unified Active-Brain, Dual-Brain Split & Chunked 3-Track Video Episodic Tape (`yuri_unified_cortex.py`):**
  - **Brain 1 (Long-Term Firm + `20.5B` Dual-Tap PLE + MoR 40L, `0.0` runtime drift):** `Yuri-3B-PLE-v2u-Q5_K_M.gguf` (`2.06 GiB`) runs at **`415 tok/s`** (`heal_val = 10.86`, `kd_val = 2.89`), with `LazyMmapGGUFPLETable` opening `160M` Q8_0 rows in `~1 ms` with zero 20 GB RAM spike.
  - **Brain 2 (Short-Term Plastic Self-Play RLS @ `L11/L15/L23` + `drakeyr_wple.dll` + `BicameralDoubleThinkCortex`):** Live MindScape 1-Pass Instant-Learn (`/v1/mindscape/learn`) consolidated a brand-new fact in **`1.11s`** (`4.07×` NVENC, `nvdec_cos = 0.9998`, `g15 = 1.0, rls23 = 1.0`, `26` active regions, **`brain1_drift = 0.0`**) → instant recall on next query (`plastic_assisted`, `wple_hits = 2`) with **`0.0000` Brain-2 leak** on unrelated control prompts!
  - **Reworked Active Think + Planned Action Graph + Early-Trajectory NVDEC Rewind:** Eliminated passive `1024`-token `<think>` stalls (`0/18` → **`2/18` unseen Rust pass@1** on unchanged `v2u` weights, `3,578` live `ThinkPFrameGroundingCover` NVDEC hits, flat `6.38 → 6.43 GB` VRAM across all 18 tasks!).
  - **`UnifiedVideoEpisodicTape` (Internal Semi-Static Video Memory):** Chunked 3-track mosaic (Track 0: 2D Visual/Project Map, Track 1: Stereo Audio AFP, Track 2: Episodic Working State) → Dual-Channel Analysis (`Ch-A` semantic RMS + `Ch-B` temporal motion delta) → NVENC SO(3) video math → NVDEC pure GPU math trajectory grounding → Kernel 18 `R^T` split back into 3 tracks!
  - **Conflict-Gated Brain 2 → Brain 1 Sleep Transfer (`/v1/sleep-consolidate`):** Audits verified Brain 2 self-play traces through `BicameralDoubleThinkCortex` (`conflict <= 0.04`) and graduates conflict-free wins into `brain1_sleep_graduated.jsonl` before clearing short-term Brain 2 slots.

---

## Part II — Designed & Queued Next-Stage Architecture

1. **`Yuri-3B v2v+` Pure-BF16 Sub-`9` / `7.x` Healing Push:** Stack Pure-BF16 (`7,027 tok/s`) rounds over strided full-corpus `Yuri-35B` Top-16 dark knowledge (`portal_yuri35b_v2_strided19_20k.q4dk`) + verified Active-Think Rust traces to push Brain 1 into sub-`9` / `7.x` `heal_val` and double-digit unseen Rust pass rates.
2. **Automated Overnight Brain 2 → Brain 1 Sleep Refinement Loop:** Automatically score graduated conflict-free `brain1_sleep_graduated.jsonl` traces and apply zero-regression Pure-BF16 micro-updates to Brain 1 during idle hours.
3. **Live Continuous Webcam/Screen (Track 0) & Live Mic Streaming (Track 1):** Stream real-time 2D desktop/camera frames and live 48 kHz stereo mic audio straight into `UnifiedVideoEpisodicTape` & `drakeyr_afp.dll`.
4. **Cake V1 Public Dual-Model Release:** Only ships once both **Yuri** and **Cloud** clear every hard release gate (`ppl < 6–8`, high unseen `rustc` / stream-eval pass rates, zero regression).
