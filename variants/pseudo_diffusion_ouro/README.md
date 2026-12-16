# Experimental Variant: Best-of-Both Hybrid Fast-Switch (`Pass 1 Causal ↔ Pass 2 Block-4 Ouro`)

> [!IMPORTANT]
> **Hardware Target — Local Consumer Blackwell (`sm_120`, RTX 5090 Recommended):**
> This kernel suite and experimental hybrid router are engineered and tuned specifically for **local desktop consumer Blackwell (`sm_120`, RTX 5090 recommended / RTX 5080 supported)** — **not** datacenter GPU-cluster Blackwell (`sm_100` / B200 / GB200) or multi-node cluster architectures.
>
> *If anyone does test or benchmark this on a big GPU cluster, please open an issue and let me know the results — it is not tuned for clusters at all, so I'd genuinely love to see how it behaves!*

A standalone Pure-Rust + native `sm_120` CUDA variant powered directly by **`drakeyr_sm120_v2.lib`** (`RMSNorm`, `Vec8 SwiGLU`, and `4.03 B/param` `BitSplit 8-bit AdamW`).

## How the Experimental Hybrid Fast-Switch Auto-Router Works (`Pass 1 ↔ Pass 2`)

1. **Pass 1 (`d_route = 0`, Core `drakeyr_sm120_v2` Strict Causal):** Auto-engaged inside GPU VRAM whenever math digits/operators, code/Rust syntax, or tight logit margins appear — preserving strict 1-by-1 causal precision.
2. **Pass 2 (`d_route = 2`, Anti-Stutter Block-4 Pseudo-Diffusion Ouro):** Auto-engaged on smooth, confident prose — opening 4 `[MASK]` slots in parallel (`~2.8×–3.4×` fewer passes) and flipping straight back to Pass 1 in **`~9.8 µs`** on-GPU the instant precision tokens appear.
3. **Zero Host-Side Attention Branching (`cuda/gpu_ab.cu`):** `k_fast_switch_router` evaluates token flags and top-1/top-2 confidence directly in VRAM and writes `d_route[0]`; `k_attn_fwd` reads `d_route[0]` in 1 GPU clock cycle from L1 cache.
4. **Unified Hybrid Training (`mode = 1` BD3-LM Staircase):** Supervises **both** the clean causal prefix (`0..L`) and the masked Block-4 half (`L..2L`) in one pass so a single checkpoint supports Pass 1, Pass 2, and Auto-Routed Fast-Switch with **zero extra parameters**.

## Recommended Usage for Real Work
- **Production Default (Core `drakeyr_sm120_v2` + Causal `Model A` / `B0`):** Best choice for bulk pretraining (`L` sequence length, half activation VRAM) and strict 1-token precision.
- **Experimental Best-of-Both (`Model B2` Fast-Switch Auto-Router):** Best choice for live mixed-workload inference on a local **RTX 5090 (`sm_120`)** — automatic `~2.8×` prose speedup with instant in-VRAM fallback to Pass 1 on math and code.
- **Always Pass 2 (`Model B1` Anti-Stutter Block-4):** Fastest raw prose throughput (`0.32 pass/tok`), though unguarded Block-4 can drift on tight multi-step arithmetic without the Fast-Switch router. Never train pure masked-only Block-4 without the hybrid causal prefix loss (`mode = 1`).

## Build & Reproduce (Zero External Downloads)

First build `build/drakeyr_sm120_v2.lib` from the repository root (`.\build.ps1`), then run:

```powershell
.\variants\pseudo_diffusion_ouro\build.ps1
.\variants\pseudo_diffusion_ouro\build\ouro_ab.exe
```

## Verified Local RTX 5090 (`sm_120`) Mixed-Workload Benchmark (`d=256`, `K=3` / `8L`, `1,500` steps)

- **GPU Fast-Switch Router Latency:** **`9.77 µs / decision`** (in-VRAM, `0` host attention branch)

| Mode | Prose-Entity (`8 tok`) | Prose-Physics (`30 tok`) | Strict-Math (`7 * $8 = $56`) | Strict-Rust (`first_even`) | Total Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Model A: Original Causal (`Always Pass 1`)** | `9` pass (`13.6 ms`) | `31` pass (`42.8 ms`) | **Exact (`$56`)** (`46` pass) | **Exact** (`64` pass) | `696.8 tok/s` (`1.03 pass/tok`) |
| **Model B0: Hybrid → `Always Pass 1`** | `9` pass (`13.0 ms`) | `31` pass (`42.0 ms`) | **Exact (`$56`)** (`46` pass) | **Exact** (`64` pass) | `739.9 tok/s` (`1.03 pass/tok`) |
| **Model B1: Hybrid → `Always Pass 2`** | `3` pass (`4.1 ms`) | `8` pass (`11.7 ms`) | *Drifted (`$44/$22`)* | **Exact** (`16` pass) | `2,166.0 tok/s` (`0.32 pass/tok`) |
| **Model B2 (Experimental): `Fast-Switch (Pass 1 ↔ Pass 2)`** | **`3` pass (`4.8 ms`, `2.83×`!)** | **`9` pass (`15.2 ms`, `2.82×`!)** | **Auto-flipped → Exact (`$56`)!** | **Auto-flipped → Exact!** | **`843.7 tok/s` (`0.80 pass/tok`, `2` live switches)** |

*Note: On our fuller `16,384`-vocab `ground_proc` mixed-workload test (`189` tokens across all 5 prompts), the same GPU Fast-Switch Router achieved **`5/5` (`189/189` tokens) `100%` bit-exact parity** with Always Pass 1 while cutting prose passes by **`3.3×`** (`23.57 µs/decision` over `16K` logits).*
