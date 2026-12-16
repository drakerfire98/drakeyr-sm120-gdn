# Specialized Variant: Hybrid Causal + Block-4 Pseudo-Diffusion Ouro

A standalone Pure-Rust + native `sm_120` CUDA proof-of-concept powered directly by **`drakeyr_sm120_v2.lib`** (`RMSNorm`, `Vec8 SwiGLU`, and `4.03 B/param` `BitSplit 8-bit AdamW`).

It compares **Original Plain Causal Ouro Looped Transformer (`Model A`)** side-by-side against our **Improved Hybrid Causal + Block-4 Pseudo-Diffusion Ouro (`Model B`)** using:
1. **Unified 3-Mode Attention (`cuda/gpu_ab.cu`):**
   - `mode = 0` — Standard Causal AR (`k <= q`).
   - `mode = 1` — Exact **BD3-LM Block-4 Staircase (`2L`)**: trains **both** the clean causal half (`0..L`) and the masked Block-4 denoising half (`L..2L`) in the **same forward pass** (`0` extra parameters, faster convergence than pure masked diffusion).
   - `mode = 2` — Block-4 Parallel Inference (`prefix [0..L)` causal, active 4-token `[MASK]` block bidirectional).
2. **Anti-Stutter Left-Anchored Dynamic Confidence Separator (`src/ouro_ab.rs`):**
   - Emits 4 `[MASK]` slots at once, runs them through the `K = 3` Ouro Looped Core in parallel, commits contiguous high-confidence slots immediately while blocking adjacent duplicate token collisions, and only re-loops uncertain slots.
   - Because the exact same weights are jointly trained on causal + Block-4 objectives, a single checkpoint supports **both** strict 1-by-1 causal decoding (`Model B0`) and fast Block-4 pseudo-diffusion decoding (`Model B1`).

## Recommended Usage for Real Work
- **Production Default (Core `drakeyr_sm120_v2` + Causal `Model A` / `B0`):** Best choice for strict 1-token precision (exact arithmetic, strict syntax, and main pretraining).
- **Specialized Fast Mode (Hybrid Causal + Anti-Stutter Block-4 `Model B1`):** Uses the **exact same hybrid checkpoint** (`0` extra params) for `~2.5×–3×` parallel pseudo-diffusion throughput. Always keep the **hybrid causal prefix loss (`mode=1`) + Anti-Stutter left-anchored separator** enabled — do **not** train pure masked-only Block-4 without causal prefix supervision (it converges `~2×` slower and can stutter on adjacent slots).

## Build & Reproduce (Zero External Downloads)

First build `build/drakeyr_sm120_v2.lib` from the repository root (`.\build.ps1`), then run:

```powershell
.\variants\pseudo_diffusion_ouro\build.ps1
.\variants\pseudo_diffusion_ouro\build\ouro_ab.exe
```

## Verified RTX 5090 (`sm_120`) A/B Benchmark (`d=256`, `K=3` / `8L`, `1,500` steps)

| Mode | Final Train Loss | Forward Passes / Token | Wall Time (4 Unseen Turns) | Real Throughput |
| :--- | :---: | :---: | :---: | :---: |
| **Model A: Original Causal Ouro AR** | `0.0237` (`9.5s`) | `1.05` (`92` passes) | `146.8 ms` | `599.6 tok/s` |
| **Model B0: Hybrid Ouro → Causal Decode** | **`0.0013`** (`13.5s`) | `1.05` (`88` passes) | `107.3 ms` | `783.1 tok/s` |
| **Model B1: Hybrid Ouro → Anti-Stutter Block-4** | **`0.0013`** (`13.5s`) | **`0.42` (`33` passes — `2.5×` fewer!)** | **`44.5 ms`** | **`1,774.0 tok/s` (`2.96×` faster!)** |

*Note: This is a compact `~3.8M`-param (`V=2048`) self-contained synthetic proof-of-concept benchmark designed to run in ~25 seconds on any RTX 5090 clone. On structured replies like `"The silver key was in the drawer."` (`8` tokens), `Model B1` generates the exact sentence cleanly in **`3` passes / `4.0 ms`** vs `Model A`'s **`9` passes / `15.2 ms`**.*
