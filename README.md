# drakeyr-sm120-gdn (v2 + Native Blackwell Video-Memory & Rust Systems Suite)

Native **Blackwell (`sm_120`) CUDA C++ Kernels (`1–26b`)**, **Hardware NVENC/NVDEC Video-Silicon Memory (`0%` SM)**, and **Zero-Dependency Pure-Rust Multimodal/Cortex Crates** for **local consumer Blackwell GPUs (RTX 5090 recommended / RTX 5080 supported)** on Windows & Linux, with zero Triton dependencies and PyTorch + Pure-Rust FFI drop-ins.

> [!IMPORTANT]
> **Local Consumer Blackwell (`sm_120`, RTX 5090 Recommended):** All kernels and the experimental hybrid Fast-Switch router are built and tuned specifically for **local desktop Blackwell (`sm_120`)** — **not** datacenter GPU-cluster Blackwell (`sm_100` / B200 / GB200). If anyone does happen to test this on a big cluster, feel free to open an issue and share the results — it isn't tuned for clusters at all, so I'd love to see how it performs!

Targets `D_HEAD = 128` (Qwen3.5 / Qwen4 hybrid 3:1 Gated DeltaNet + Dual-Tap Zero-VRAM CPU-RAM PLE + Looped MoR Cortex architectures).

## Modules Included

| Directory | Output | Purpose |
|---|---|---|
| `cuda/drakeyr_sm120_v2.cu` | `build/drakeyr_sm120_v2.dll` | Kernels `1–26b`: Chunked WY GDN (`8.26×`), Kernel 26a `2×`-occupancy aliased-SMEM WMMA BF16 (`7,027 tok/s` Pure-BF16 full-24B), Kernel 26b warp-shuffle WY prep, Kernel 14 `O(1)` Trig-Cone Sparse Attn (`2.27×` @ 16K), Kernel 15 Bit-Split BF16 AdamW, Kernels 16–17v2 Region-Sparse 6-Ahead FFN, Kernel 18 SO(3) 3-Track Rotate/Split, FP8 & NVFP4 Tensor Core GEMMs |
| `rust_nvcodec/` | `build/drakeyr_nvcodec.dll` | Direct in-process Blackwell `nvEncodeAPI64.dll` + `nvcuvid.dll` GPU-ptr & Host YUV444 NVENC/NVDEC (`0%` CUDA SM; verified `enc=11%`, `dec=24%`, `sm=4%`) |
| `rust_afp/` | `build/drakeyr_afp.dll` | `42 us/frame` Stereo Spatial Ear (`GCC-PHAT` ITD + ILD azimuth, Voice/Music/SFX, 128-D embed) |
| `rust_wple/` | `build/drakeyr_wple.dll` | `3.67M tok/s` Zero-VRAM Writable Sidecar CPU-RAM PLE (`Q8_0` `cos > 0.99998`, `.wple` persistence) |
| `rust_droom/` | `drakeyr_droom.exe` | NVMe Dynamic Concept Rooms (`.droom`, 64 B RAM centroid index, LRU zero-OOM) + 4-Track High-Valence Self + `256×256` NVENC/NVDEC (`26×`) |
| `rust_mindgraph/` | `drakeyr_mindgraph.exe` | Polyglot 2D Visual Project Blueprint (`29.6×–345×` NVENC), `0.03 ms` `presim` `WILL_BREAK` simulator, optional Co-Op 2D Inspector |
| `rust_moment_hub/` | `drakeyr_moment_hub.exe` | Stereo WAV & Visual-Moment timeline DSP analyzer |
| `python/` | `sm120_gdn_v2.py`, `v2b_mobius_4vcache.py`, `v3_looped_cortex.py`, `drakeyr_multimodal.py` | Full PyTorch bindings, 4vcache NVENC/NVDEC, MoR Looped Core, Brain 2 Plastic RLS, and `BicameralDoubleThinkCortex` |
| `examples/rust_sm120_ffi/` | `examples/rust_sm120_ffi/build/sm120_ffi_bench.exe` | Zero-Python Pure-Rust FFI parity & speed harness (`RMSNorm 45.2 us`, `Vec8 SwiGLU 73.8 us`, `48K OnlineCE 2.77 ms / 0 extra VRAM`, `BitSplit 8-bit AdamW 4.03 B/param`, + `896 MB/s` bit-exact Dynamic Separator Parallel Tokenizer) |
| `variants/pseudo_diffusion_ouro/` | `variants/pseudo_diffusion_ouro/build/ouro_ab.exe` | **Experimental Best-of-Both Hybrid Fast-Switch (`Pass 1 Causal ↔ Pass 2 Block-4 Ouro`)** — `9.77 us` in-VRAM GPU auto-router (`2.8×` faster prose + instant Pass-1 fallback for exact math & Rust; RTX 5090 `sm_120` recommended) |

See [`ROADMAP_AND_ARCHITECTURE.md`](./ROADMAP_AND_ARCHITECTURE.md) and [`BREAKTHROUGHS_AND_DISCOVERIES.md`](./BREAKTHROUGHS_AND_DISCOVERIES.md) for full verified RTX 5090 benchmarks and architecture details.

## Why This Exists

Windows RTX 5090 (`sm_120`) users training or distilling Gated DeltaNet models often hit broken Triton wheels or slow pure-PyTorch fallbacks. This standalone `.cu` kernel compiles directly with `nvcc` into a tiny native shared library (`.dll` / `.so`) and drops straight into PyTorch or Rust training loops.

## Key Engineering Details (v1)

- **Register-resident state (`s[128]` fwd, `ds[128]` bwd):** Keeps the `128×128` recurrent state fast with bank-conflict-free `+1` shared memory padding (`S_STRIDE = 129`).
- **16-step state checkpointing (`CKPT_STEP = 16`):** Keeps backward VRAM low even on long sequences.
- **Adaptive reverse-vs-recompute stability guard (`prod_dec >= 0.05f`):** Uses fast `1/dec` reverse-stepping when decay product across a 16-step window is well-conditioned, and automatically falls back to exact forward recomputation from the checkpoint when decay is steep (eliminating numerical blow-up).
- **Lock-free warp-shuffle `dk_1` reduction** in backward.
- **Bonus kernel:** `drakeyr_ulp_mask_bf16` — bit-exact BF16 ULP dead-zone masking kernel for FP32 master updates.

## Build

### Windows (PowerShell + CUDA Toolkit / MSVC)
```powershell
.\build.ps1            # defaults to -Arch sm_120 (RTX 5090 / 5080)
```

### Linux
```bash
make ARCH=sm_120
```

## Quick Usage (v2 Blackwell Suite — PyTorch & Pure Rust)

### PyTorch (`drakeyr_sm120_v2.dll` / `.so`)
```python
import torch
from python.sm120_gdn_v2 import (
    gdn_sm120_v2, rmsnorm_sm120, swiglu_sm120,
    fp8_linear_sm120, nvfp4_linear_sm120, fused_lm_ce_backward_sm120,
)

# Drop-in fused Blackwell kernels (zero Triton, native sm_120 BF16 / FP8 / NVFP4)
y_norm = rmsnorm_sm120(x_bf16, w_fp32)
y_ffn  = swiglu_sm120(gate_bf16, up_bf16)
y_fp8  = fp8_linear_sm120(x_bf16, w_bf16)
```

### Pure Rust FFI (Link `build/drakeyr_sm120_v2.lib`)
```rust
use std::ffi::c_void;

#[link(name = "drakeyr_sm120_v2")]
extern "C" {
    fn drakeyr_v2_rmsnorm_fwd(
        x: *const c_void, w: *const f32, out: *mut c_void, rstd: *mut f32,
        n: i32, d: i32, eps: f32, stream: *mut c_void,
    ) -> i32;
    fn drakeyr_v2_swiglu_fwd(
        gate: *const c_void, up: *const c_void, out: *mut c_void, n: i64, stream: *mut c_void,
    ) -> i32;
    fn drakeyr_v2_online_ce_inplace_bf16(
        logits_bf16: *mut c_void, targets: *const i64, losses_out: *mut f32,
        n: i32, v: i32, grad_scale: f32, stream: *mut c_void,
    ) -> i32;
}
```

### Building the Pure-Rust Systems Crates
```powershell
foreach ($crate in @("rust_afp","rust_wple","rust_nvcodec","rust_droom","rust_mindgraph","rust_moment_hub","rust_chat")) {
    cargo build --release --manifest-path "$crate\Cargo.toml"
}
```

### Running the Pure-Rust `sm_120` FFI Harness & Pseudo-Diffusion Ouro Variant
```powershell
# 1. Pure-Rust sm_120 FFI benchmark (RMSNorm, SwiGLU, 48K OnlineCE, BitSplit 8-bit AdamW, Parallel Tokenizer)
.\examples\rust_sm120_ffi\build.ps1
.\examples\rust_sm120_ffi\build\sm120_ffi_bench.exe

# 2. Experimental Best-of-Both: In-Kernel Fast-Switch (Pass 1 Causal <-> Pass 2 Block-4 Ouro)
.\variants\pseudo_diffusion_ouro\build.ps1
.\variants\pseudo_diffusion_ouro\build\ouro_ab.exe
```

See [`variants/pseudo_diffusion_ouro/README.md`](./variants/pseudo_diffusion_ouro/README.md) for the full local RTX 5090 (`sm_120`) mixed-workload benchmark (`9.77 us` in-VRAM GPU router, `2.8×` faster prose, and automatic Pass-1 fallback for exact math & Rust).

## Quick Usage (v1 GDN Drop-In — PyTorch)

```python
import torch, torch.nn.functional as F
from python.sm120_gdn import gdn_sm120

B, T, H, D = 2, 512, 48, 128
q = F.normalize(torch.randn(B, T, H, D, device="cuda"), dim=-1).requires_grad_(True)
k = F.normalize(torch.randn(B, T, H, D, device="cuda"), dim=-1).requires_grad_(True)
v = torch.randn(B, T, H, D, device="cuda", requires_grad=True)
g = (-torch.rand(B, T, H, device="cuda") * 0.5).requires_grad_(True)
beta = torch.sigmoid(torch.randn(B, T, H, device="cuda")).requires_grad_(True)

y = gdn_sm120(q, k, v, g, beta)
y.sum().backward()
```

## Parity & Benchmarks (RTX 5090, `sm_120`, CUDA 13.0, PyTorch 2.14.1+cu130)

Verified via `python bench/verify_and_bench.py` against exact pure-PyTorch FP32 Gated DeltaNet reference:

| Shape (`B × T × H × D`) | Forward Max Diff | Backward Max Diff | Forward | Fwd + Bwd |
|---|---:|---:|---:|---:|
| `2 × 128 × 48 × 128` | `1.68e-08` | `2.98e-07` | `0.66 ms` | `6.41 ms` |
| `2 × 512 × 48 × 128` | `1.49e-08` | `3.84e-07` | `2.78 ms` | `26.00 ms` |
| `4 × 512 × 48 × 128` | `1.86e-08` | `3.82e-07` | `5.43 ms` | `50.22 ms` |
| `2 × 1024 × 48 × 128` | `1.68e-08` | `2.94e-07` | `6.23 ms` | `52.40 ms` |
| `1 × 2048 × 48 × 128` | `1.68e-08` | `2.94e-07` | `11.09 ms` | `103.63 ms` |

## v2 Roadmap (Planned After v1 Dogfooding)

- Native `__nv_bfloat16` zero-copy I/O (keeping recurrent state in FP32)
- Zero-copy GQA Q/K head indexing (`tile` and `interleave` modes, avoiding `3×` Q/K expansion)
- Optional `s_init` / `s_final` recurrent state + `cu_seqlens` document reset boundaries
- Higher-occupancy 256-thread / Tensor Core chunked WY path for long context (`T >= 1024`)
- Templated `D_HEAD ∈ {64, 128}`

## License

MIT — Copyright (c) 2026 Drakefire98
