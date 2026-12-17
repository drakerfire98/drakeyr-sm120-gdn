#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <stdint.h>
#include <math.h>

#ifdef _WIN32
  #define DRAKEYR_API __declspec(dllexport)
#else
  #define DRAKEYR_API __attribute__((visibility("default")))
#endif

static constexpr int C_CHUNK = 64;
static constexpr int C_STRIDE = 65; // +1 bank-conflict-free padding

struct alignas(16) bf16x8 {
    __nv_bfloat162 v[4];
};

// Layout convention for chunk buffers: [N_c, B * H_v, C, ...]
// so chunk c slice `[c]` is 100% contiguous [B * H_v, C, ...] with zero copies!

// Shared exact per-chunk doc_id helper (zero -20.0f hack, bit-exact 0.0 cross-doc isolation!)
__device__ __forceinline__ void load_chunk_doc_ids(
    const uint8_t* __restrict__ reset_m, int b, int c, int T,
    int tid, uint8_t* s_rm, uint8_t* s_doc
) {
    if (tid < C_CHUNK) {
        int t = c * C_CHUNK + tid;
        s_rm[tid] = (reset_m != nullptr && t < T && reset_m[(size_t)b * T + t] != 0) ? 1 : 0;
    }
    __syncthreads();
    if (tid == 0) {
        uint8_t d = 0;
        for (int r = 0; r < C_CHUNK; ++r) {
            if (s_rm[r]) d += 1;
            s_doc[r] = d;
        }
    }
    __syncthreads();
}

// Kernel 1: Coalesced 128-thread zero-copy BF16/F32 GQA gather + doc reset + chunk gamma prefix-sum
// Grid: (N_c * B * H_v), Block: 128 threads (coalesced across d = 0..D-1)
__global__ void gdn_v2_wy_prep_kernel(
    const void* __restrict__ q_ptr,      // [B, T, H_qk, D] (bf16 or f32)
    const void* __restrict__ k_ptr,      // [B, T, H_qk, D]
    const void* __restrict__ v_ptr,      // [B, T, H_v,  D]
    const float* __restrict__ g_in,      // [B, T, H_v]
    const float* __restrict__ beta_in,   // [B, T, H_v]
    const uint8_t* __restrict__ reset_m, // optional [B, T] (1 = reset state before token t)
    float* __restrict__ q_c,             // [N_c * BH, C, D]
    float* __restrict__ k_c,             // [N_c * BH, C, D]
    float* __restrict__ v_c,             // [N_c * BH, C, D]
    float* __restrict__ k_tilde,         // [N_c * BH, C, D]
    float* __restrict__ v_tilde,         // [N_c * BH, C, D]
    float* __restrict__ q_dec,           // [N_c * BH, C, D]
    float* __restrict__ k_end,           // [N_c * BH, C, D]
    float* __restrict__ gamma_out,       // [N_c * BH, C]
    float* __restrict__ g_end_out,       // [N_c * BH]
    float* __restrict__ beta_c_out,      // [N_c * BH, C]
    int B, int T, int H_qk, int H_v, int D, int N_c, int tile_gqa, int is_bf16
) {
    const int BH  = B * H_v;
    const int idx = blockIdx.x; // c * BH + bh
    const int c   = idx / BH;
    const int bh  = idx % BH;
    const int b   = bh / H_v;
    const int h   = bh % H_v;
    const int h_qk = tile_gqa ? (h % H_qk) : (h / (H_v / H_qk));
    const int tid = threadIdx.x; // 0..127
    const float scale = rsqrtf((float)D);

    __shared__ float s_g[C_CHUNK];
    __shared__ float s_gam[C_CHUNK];
    __shared__ float s_bt[C_CHUNK];
    __shared__ float s_eg[C_CHUNK];
    __shared__ float s_eg_end[C_CHUNK];
    __shared__ uint8_t s_rm[C_CHUNK];
    __shared__ uint8_t s_doc[C_CHUNK];

    load_chunk_doc_ids(reset_m, b, c, T, tid, s_rm, s_doc);
    if (tid < C_CHUNK) {
        int t = c * C_CHUNK + tid;
        float gv = 0.0f, bv = 0.0f;
        if (t < T) {
            size_t si = (size_t)(b * T + t) * H_v + h;
            gv = g_in[si];
            bv = beta_in[si];
        }
        s_g[tid] = gv;
        s_bt[tid] = bv;
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int r = 0; r < C_CHUNK; ++r) {
            if (s_rm[r]) acc = 0.0f;
            else         acc += s_g[r];
            s_gam[r] = acc;
        }
        g_end_out[idx] = (s_doc[C_CHUNK - 1] == 0) ? expf(acc) : 0.0f;
    }
    __syncthreads();

    if (tid < C_CHUNK) {
        float gam = s_gam[tid];
        float gam_end = s_gam[C_CHUNK - 1];
        uint8_t doc_i = s_doc[tid];
        uint8_t doc_end = s_doc[C_CHUNK - 1];
        s_eg[tid]     = (doc_i == 0)       ? __expf(gam)           : 0.0f;
        s_eg_end[tid] = (doc_i == doc_end) ? __expf(gam_end - gam) : 0.0f;
        size_t os = (size_t)idx * C_CHUNK + tid;
        gamma_out[os] = gam;
        beta_c_out[os] = s_bt[tid];
    }
    __syncthreads();

    if (tid >= D) return;

    const float* q_f32 = (const float*)q_ptr;
    const float* k_f32 = (const float*)k_ptr;
    const float* v_f32 = (const float*)v_ptr;
    const __nv_bfloat16* q_bf = (const __nv_bfloat16*)q_ptr;
    const __nv_bfloat16* k_bf = (const __nv_bfloat16*)k_ptr;
    const __nv_bfloat16* v_bf = (const __nv_bfloat16*)v_ptr;

    const size_t chunk_base = (size_t)idx * C_CHUNK * (size_t)D;
    for (int i = 0; i < C_CHUNK; ++i) {
        int t = c * C_CHUNK + i;
        size_t ob = chunk_base + (size_t)i * (size_t)D + tid;
        if (t < T) {
            size_t qkb = ((size_t)(b * T + t) * H_qk + h_qk) * (size_t)D + tid;
            size_t vb  = ((size_t)(b * T + t) * H_v  + h)    * (size_t)D + tid;
            float qv = is_bf16 ? __bfloat162float(q_bf[qkb]) : q_f32[qkb];
            float kv = is_bf16 ? __bfloat162float(k_bf[qkb]) : k_f32[qkb];
            float vv = is_bf16 ? __bfloat162float(v_bf[vb])  : v_f32[vb];
            float bt = s_bt[i];
            float eg = s_eg[i];
            q_c[ob]     = qv;
            k_c[ob]     = kv;
            v_c[ob]     = vv;
            k_tilde[ob] = bt * eg * kv;
            v_tilde[ob] = bt * vv;
            q_dec[ob]   = scale * eg * qv;
            k_end[ob]   = s_eg_end[i] * kv;
        } else {
            q_c[ob] = 0.0f; k_c[ob] = 0.0f; v_c[ob] = 0.0f;
            k_tilde[ob] = 0.0f; v_tilde[ob] = 0.0f;
            q_dec[ob] = 0.0f; k_end[ob] = 0.0f;
        }
    }
}

// Kernel 2: Exact parallel unit lower-triangular inversion L_inv = (I + A)^-1 + lower-tril M
// Grid: (N_c * B * H_v), Block: 64 threads (j = column 0..63)
__global__ void gdn_v2_tril_inv_kernel(
    const float* __restrict__ kk,       // [N_c * BH, C, C]
    const float* __restrict__ qk,       // [N_c * BH, C, C]
    const float* __restrict__ gamma_in, // [N_c * BH, C]
    const float* __restrict__ beta_c,   // [N_c * BH, C]
    const uint8_t* __restrict__ reset_m,// optional [B, T]
    float* __restrict__ L_inv_out,      // [N_c * BH, C, C]
    float* __restrict__ M_out,          // [N_c * BH, C, C]
    int B, int T, int H_v, float scale
) {
    const int idx = blockIdx.x;
    const int j   = threadIdx.x; // 0..63
    const int BH  = B * H_v;
    const int c   = idx / BH;
    const int b   = (idx % BH) / H_v;
    __shared__ float s_gam[C_CHUNK];
    __shared__ float s_bt[C_CHUNK];
    __shared__ float s_A[C_CHUNK * C_STRIDE];
    __shared__ float s_X[C_CHUNK * C_STRIDE];
    __shared__ uint8_t s_rm[C_CHUNK];
    __shared__ uint8_t s_doc[C_CHUNK];

    load_chunk_doc_ids(reset_m, b, c, T, j, s_rm, s_doc);
    s_gam[j] = gamma_in[(size_t)idx * C_CHUNK + j];
    s_bt[j]  = beta_c[(size_t)idx * C_CHUNK + j];
    __syncthreads();

    const size_t mb = (size_t)idx * C_CHUNK * C_CHUNK;
    for (int i = 0; i < C_CHUNK; ++i) {
        float a_ij = 0.0f, m_ij = 0.0f;
        if (j <= i && s_doc[i] == s_doc[j]) {
            float dec = expf(s_gam[i] - s_gam[j]);
            m_ij = scale * dec * qk[mb + i * C_CHUNK + j];
            if (j < i) {
                a_ij = s_bt[i] * dec * kk[mb + i * C_CHUNK + j];
            }
        }
        s_A[i * C_STRIDE + j] = a_ij;
        s_X[i * C_STRIDE + j] = (i == j) ? 1.0f : 0.0f;
        M_out[mb + i * C_CHUNK + j] = m_ij;
    }
    __syncthreads();

    for (int i = 1; i < C_CHUNK; ++i) {
        if (j < i) {
            float sum = s_A[i * C_STRIDE + j];
            #pragma unroll 8
            for (int m = j + 1; m < i; ++m) {
                sum = fmaf(s_A[i * C_STRIDE + m], s_X[m * C_STRIDE + j], sum);
            }
            s_X[i * C_STRIDE + j] = -sum;
        }
        __syncthreads();
    }

    for (int i = 0; i < C_CHUNK; ++i) {
        L_inv_out[mb + i * C_CHUNK + j] = s_X[i * C_STRIDE + j];
    }
}

// Kernel 3: Coalesced unpack [N_c, BH, C, D] f32 -> [B, T, H_v, D] (bf16 or f32)
__global__ void gdn_v2_unpack_fwd_kernel(
    const float* __restrict__ y_c,
    void* __restrict__ y_out,
    int B, int T, int H_v, int D, int N_c, int is_bf16
) {
    const int BH  = B * H_v;
    const int idx = blockIdx.x;
    const int c   = idx / BH;
    const int bh  = idx % BH;
    const int b   = bh / H_v;
    const int h   = bh % H_v;
    const int tid = threadIdx.x;
    if (tid >= D) return;

    float* y_f32 = (float*)y_out;
    __nv_bfloat16* y_bf = (__nv_bfloat16*)y_out;
    const size_t cb = (size_t)idx * C_CHUNK * (size_t)D;

    for (int i = 0; i < C_CHUNK; ++i) {
        int t = c * C_CHUNK + i;
        if (t >= T) break;
        float val = y_c[cb + (size_t)i * (size_t)D + tid];
        size_t ob = ((size_t)(b * T + t) * H_v + h) * (size_t)D + tid;
        if (is_bf16) y_bf[ob] = __float2bfloat16(val);
        else         y_f32[ob] = val;
    }
}

// Kernel 4: Coalesced pack dy [B, T, H_v, D] (bf16 or f32) -> [N_c, BH, C, D] f32
__global__ void gdn_v2_pack_dy_kernel(
    const void* __restrict__ dy_in,
    float* __restrict__ dy_c,
    int B, int T, int H_v, int D, int N_c, int is_bf16
) {
    const int BH  = B * H_v;
    const int idx = blockIdx.x;
    const int c   = idx / BH;
    const int bh  = idx % BH;
    const int b   = bh / H_v;
    const int h   = bh % H_v;
    const int tid = threadIdx.x;
    if (tid >= D) return;

    const float* dy_f32 = (const float*)dy_in;
    const __nv_bfloat16* dy_bf = (const __nv_bfloat16*)dy_in;
    const size_t cb = (size_t)idx * C_CHUNK * (size_t)D;

    for (int i = 0; i < C_CHUNK; ++i) {
        int t = c * C_CHUNK + i;
        float val = 0.0f;
        if (t < T) {
            size_t ib = ((size_t)(b * T + t) * H_v + h) * (size_t)D + tid;
            val = is_bf16 ? __bfloat162float(dy_bf[ib]) : dy_f32[ib];
        }
        dy_c[cb + (size_t)i * (size_t)D + tid] = val;
    }
}

// Kernel 5: Exact backward PM/PA + exact dg reverse suffix-sum + dbeta reduction
// Grid: (N_c * B * H_v), Block: 64 threads
__global__ void gdn_v2_bwd_reduce_kernel(
    const float* __restrict__ dA,        // [N_c * BH, C, C]
    const float* __restrict__ dM,        // [N_c * BH, C, C]
    const float* __restrict__ kk,        // [N_c * BH, C, C]
    const float* __restrict__ qk,        // [N_c * BH, C, C]
    const float* __restrict__ gamma_in,  // [N_c * BH, C]
    const float* __restrict__ beta_c,    // [N_c * BH, C]
    const uint8_t* __restrict__ reset_m, // optional [B, T]
    const float* __restrict__ dg_end_s,  // [N_c * BH]
    const float* __restrict__ dg_qdec,   // [N_c * BH, C]
    const float* __restrict__ dg_ktil,   // [N_c * BH, C]
    const float* __restrict__ dg_kend,   // [N_c * BH, C]
    const float* __restrict__ db_vec,    // [N_c * BH, C]
    float* __restrict__ PM_out,          // [N_c * BH, C, C]
    float* __restrict__ PA_out,          // [N_c * BH, C, C]
    float* __restrict__ dg_out,          // [B, T, H_v]
    float* __restrict__ dbeta_out,       // [B, T, H_v]
    int B, int T, int H_v, int N_c, float scale
) {
    const int BH  = B * H_v;
    const int idx = blockIdx.x;
    const int c   = idx / BH;
    const int bh  = idx % BH;
    const int b   = bh / H_v;
    const int h   = bh % H_v;
    const int i   = threadIdx.x; // 0..63
    const int t   = c * C_CHUNK + i;

    __shared__ float s_gam[C_CHUNK];
    __shared__ float s_bt[C_CHUNK];
    __shared__ float s_dgam[C_CHUNK];
    __shared__ float s_kend_sum[C_CHUNK];
    __shared__ uint8_t s_rm[C_CHUNK];
    __shared__ uint8_t s_doc[C_CHUNK];

    load_chunk_doc_ids(reset_m, b, c, T, i, s_rm, s_doc);
    s_gam[i] = gamma_in[(size_t)idx * C_CHUNK + i];
    s_bt[i]  = beta_c[(size_t)idx * C_CHUNK + i];
    __syncthreads();

    const size_t mb = (size_t)idx * C_CHUNK * C_CHUNK;
    float row_e = 0.0f, col_e = 0.0f, db_a = 0.0f;

    for (int j = 0; j < C_CHUNK; ++j) {
        float pm = 0.0f, pa = 0.0f;
        if (j <= i && s_doc[i] == s_doc[j]) {
            float dec = expf(s_gam[i] - s_gam[j]);
            float dm_ij = dM[mb + i * C_CHUNK + j];
            pm = dm_ij * scale * dec;
            if (j < i) {
                float da_ij = dA[mb + i * C_CHUNK + j];
                float kk_ij = kk[mb + i * C_CHUNK + j];
                float qk_ij = qk[mb + i * C_CHUNK + j];
                pa = da_ij * s_bt[i] * dec;
                row_e += da_ij * (s_bt[i] * dec * kk_ij) + dm_ij * (scale * dec * qk_ij);
                db_a  += da_ij * (dec * kk_ij);
            }
        }
        PM_out[mb + i * C_CHUNK + j] = pm;
        PA_out[mb + i * C_CHUNK + j] = pa;
    }

    for (int r = i + 1; r < C_CHUNK; ++r) {
        if (s_doc[r] != s_doc[i]) continue;
        float dec = expf(s_gam[r] - s_gam[i]);
        float da_ri = dA[mb + r * C_CHUNK + i];
        float dm_ri = dM[mb + r * C_CHUNK + i];
        col_e += da_ri * (s_bt[r] * dec * kk[mb + r * C_CHUNK + i])
               + dm_ri * (scale * dec * qk[mb + r * C_CHUNK + i]);
    }

    size_t si = (size_t)idx * C_CHUNK + i;
    float kend_i = dg_kend[si];
    s_kend_sum[i] = kend_i;
    s_dgam[i] = dg_qdec[si] + dg_ktil[si] - kend_i + row_e - col_e;
    __syncthreads();

    if (i == 0) {
        float tot_kend = dg_end_s[idx];
        for (int r = 0; r < C_CHUNK; ++r) tot_kend += s_kend_sum[r];
        s_dgam[C_CHUNK - 1] += tot_kend;
        float suf = 0.0f;
        for (int r = C_CHUNK - 1; r >= 0; --r) {
            if (s_rm[r]) {
                s_dgam[r] = 0.0f;
                suf = 0.0f;
            } else {
                suf += s_dgam[r];
                s_dgam[r] = suf;
            }
        }
    }
    __syncthreads();

    if (t < T) {
        size_t oi = (size_t)(b * T + t) * H_v + h;
        float dg_v = (reset_m != nullptr && reset_m[(size_t)b * T + t] != 0) ? 0.0f : s_dgam[i];
        dg_out[oi]    = dg_v;
        dbeta_out[oi] = db_vec[si] + db_a;
    }
}

// Kernel 6: Deterministic zero-atomic GQA scatter-reduce [N_c, BH, C, D] -> dq/dk [B,T,H_qk,D] & dv [B,T,H_v,D]
// Grid: (N_c * B * H_qk), Block: 128 threads
__global__ void gdn_v2_scatter_bwd_kernel(
    const float* __restrict__ dq_c, // [N_c * BH, C, D]
    const float* __restrict__ dk_c, // [N_c * BH, C, D]
    const float* __restrict__ dv_c, // [N_c * BH, C, D]
    void* __restrict__ dq_out,      // [B, T, H_qk, D]
    void* __restrict__ dk_out,      // [B, T, H_qk, D]
    void* __restrict__ dv_out,      // [B, T, H_v,  D]
    int B, int T, int H_qk, int H_v, int D, int N_c, int tile_gqa, int is_bf16
) {
    const int BH_qk = B * H_qk;
    const int BH_v  = B * H_v;
    const int G     = H_v / H_qk;
    const int qidx  = blockIdx.x; // c * BH_qk + (b * H_qk + h_qk)
    const int c     = qidx / BH_qk;
    const int bhqk  = qidx % BH_qk;
    const int b     = bhqk / H_qk;
    const int h_qk  = bhqk % H_qk;
    const int tid   = threadIdx.x;
    if (tid >= D) return;

    float* dq_f = (float*)dq_out; float* dk_f = (float*)dk_out; float* dv_f = (float*)dv_out;
    __nv_bfloat16* dq_b = (__nv_bfloat16*)dq_out;
    __nv_bfloat16* dk_b = (__nv_bfloat16*)dk_out;
    __nv_bfloat16* dv_b = (__nv_bfloat16*)dv_out;

    for (int i = 0; i < C_CHUNK; ++i) {
        int t = c * C_CHUNK + i;
        if (t >= T) break;
        float sq = 0.0f, sk = 0.0f;
        for (int g_i = 0; g_i < G; ++g_i) {
            int h = tile_gqa ? (h_qk + g_i * H_qk) : (h_qk * G + g_i);
            int idx_v = c * BH_v + (b * H_v + h);
            size_t cb = ((size_t)idx_v * C_CHUNK + i) * (size_t)D + tid;
            sq += dq_c[cb];
            sk += dk_c[cb];
            float sv = dv_c[cb];
            size_t ov = ((size_t)(b * T + t) * H_v + h) * (size_t)D + tid;
            if (is_bf16) dv_b[ov] = __float2bfloat16(sv);
            else         dv_f[ov] = sv;
        }
        size_t oqk = ((size_t)(b * T + t) * H_qk + h_qk) * (size_t)D + tid;
        if (is_bf16) {
            dq_b[oqk] = __float2bfloat16(sq);
            dk_b[oqk] = __float2bfloat16(sk);
        } else {
            dq_f[oqk] = sq;
            dk_f[oqk] = sk;
        }
    }
}

__device__ __forceinline__ float block_sum_128_v2(float val, float* smem_w) {
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    val += __shfl_down_sync(0xffffffffu, val, 16);
    val += __shfl_down_sync(0xffffffffu, val, 8);
    val += __shfl_down_sync(0xffffffffu, val, 4);
    val += __shfl_down_sync(0xffffffffu, val, 2);
    val += __shfl_down_sync(0xffffffffu, val, 1);
    if (lane == 0) smem_w[wid] = val;
    __syncthreads();
    float total = smem_w[0] + smem_w[1] + smem_w[2] + smem_w[3];
    __syncthreads();
    return total;
}

// Kernel 7: Fused RMSNorm(y, w) * SiLU(z) forward (D=128, native BF16 I/O, grid-stride zero overhead)
__global__ void gdn_v2_norm_silu_gate_fwd_kernel(
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ z,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ rstd_out,
    int N, float eps
) {
    __shared__ float sw[4];
    const int d = threadIdx.x;
    const float wd = w[d];
    for (int n = blockIdx.x; n < N; n += gridDim.x) {
        size_t idx = (size_t)n * 128 + d;
        float yv = __bfloat162float(y[idx]);
        float zv = __bfloat162float(z[idx]);
        float ss = block_sum_128_v2(yv * yv, sw);
        float rstd = rsqrtf(ss * (1.0f / 128.0f) + eps);
        if (d == 0) rstd_out[n] = rstd;
        float sig = 1.0f / (1.0f + expf(-zv));
        out[idx] = __float2bfloat16((yv * rstd * wd) * (zv * sig));
    }
}

// Kernel 8: Contention-free grid-stride fused RMSNorm(y, w) * SiLU(z) backward
__global__ void gdn_v2_norm_silu_gate_bwd_kernel(
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ z,
    const float* __restrict__ w,
    const float* __restrict__ rstd_in,
    const __nv_bfloat16* __restrict__ dout,
    __nv_bfloat16* __restrict__ dy_out,
    __nv_bfloat16* __restrict__ dz_out,
    float* __restrict__ dw_out,
    int N
) {
    __shared__ float sw[4];
    const int d = threadIdx.x;
    const float wd = w[d];
    float dw_acc = 0.0f;
    for (int n = blockIdx.x; n < N; n += gridDim.x) {
        size_t idx = (size_t)n * 128 + d;
        float yv = __bfloat162float(y[idx]);
        float zv = __bfloat162float(z[idx]);
        float go = __bfloat162float(dout[idx]);
        float rstd = rstd_in[n];
        float yn = yv * rstd;
        float yw = yn * wd;
        float sig = 1.0f / (1.0f + expf(-zv));
        float silu_z = zv * sig;
        float dsilu_z = sig * (1.0f + zv * (1.0f - sig));

        dz_out[idx] = __float2bfloat16(go * yw * dsilu_z);
        float g_yw = go * silu_z;
        dw_acc = fmaf(g_yw, yn, dw_acc);

        float g_yn = g_yw * wd;
        float dot = block_sum_128_v2(g_yn * yn, sw);
        dy_out[idx] = __float2bfloat16(rstd * (g_yn - yn * (dot * (1.0f / 128.0f))));
    }
    atomicAdd(&dw_out[d], dw_acc);
}

__device__ __forceinline__ void block_online_lse_256(
    float m_in, float l_in, float* sm_m, float* sm_l, float& m_out, float& l_out
) {
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_down_sync(0xffffffffu, m_in, off);
        float ol = __shfl_down_sync(0xffffffffu, l_in, off);
        float nm = fmaxf(m_in, om);
        l_in = l_in * expf(m_in - nm) + ol * expf(om - nm);
        m_in = nm;
    }
    if (lane == 0) { sm_m[wid] = m_in; sm_l[wid] = l_in; }
    __syncthreads();
    if (tid == 0) {
        float gm = -3.402823466e+38f, gl = 0.0f;
        for (int w = 0; w < 8; ++w) {
            float nm = fmaxf(gm, sm_m[w]);
            gl = gl * expf(gm - nm) + sm_l[w] * expf(sm_m[w] - nm);
            gm = nm;
        }
        sm_m[0] = gm; sm_l[0] = gl;
    }
    __syncthreads();
    m_out = sm_m[0]; l_out = sm_l[0];
}

// Kernel 9: In-place online-softmax exact CE + grad_logits (BF16 I/O, FP32 online LSE, zero 254MB FP32 buffers!)
__global__ void gdn_v2_online_ce_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ logits,
    const int64_t* __restrict__ targets,
    float* __restrict__ losses_out,
    int N, int V, float grad_scale
) {
    __shared__ float sm_m[8], sm_l[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __nv_bfloat16* row_ptr = logits + (size_t)row * (size_t)V;
    const int64_t tgt = targets[row];

    float m = -3.402823466e+38f, l = 0.0f;
    for (int j = tid; j < V; j += 256) {
        float x = __bfloat162float(row_ptr[j]);
        float nm = fmaxf(m, x);
        l = l * expf(m - nm) + expf(x - nm);
        m = nm;
    }
    float gm, gl;
    block_online_lse_256(m, l, sm_m, sm_l, gm, gl);
    const float inv_l = 1.0f / gl;
    if (tid == 0) {
        float zt = (tgt >= 0 && tgt < V) ? __bfloat162float(row_ptr[tgt]) : gm;
        losses_out[row] = (tgt >= 0 && tgt < V) ? (gm + logf(gl) - zt) : 0.0f;
    }

    const float sc = (tgt >= 0 && tgt < V) ? grad_scale : 0.0f;
    for (int j = tid; j < V; j += 256) {
        float p = __expf(__bfloat162float(row_ptr[j]) - gm) * inv_l;
        float g = (p - (j == tgt ? 1.0f : 0.0f)) * sc;
        row_ptr[j] = __float2bfloat16(g);
    }
}

// Kernel 9b: Vectorized 128-bit bf16x8 + fast __expf in-place online-softmax CE ((V & 7) == 0)
__global__ void gdn_v2_online_ce_inplace_bf16_vec8_kernel(
    __nv_bfloat16* __restrict__ logits,
    const int64_t* __restrict__ targets,
    float* __restrict__ losses_out,
    int N, int V, float grad_scale
) {
    __shared__ float sm_m[8], sm_l[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int V8 = V >> 3;
    __nv_bfloat16* row_ptr = logits + (size_t)row * (size_t)V;
    bf16x8* row_v = reinterpret_cast<bf16x8*>(row_ptr);
    const int64_t tgt = targets[row];

    float m = -3.402823466e+38f, l = 0.0f;
    for (int j8 = tid; j8 < V8; j8 += 256) {
        bf16x8 xv = row_v[j8];
        float f[8];
        float lm = -3.402823466e+38f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f2 = __bfloat1622float2(xv.v[k]);
            f[2 * k]     = f2.x;
            f[2 * k + 1] = f2.y;
            lm = fmaxf(lm, fmaxf(f2.x, f2.y));
        }
        float nm = fmaxf(m, lm);
        float s8 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) s8 += __expf(f[k] - nm);
        l = l * __expf(m - nm) + s8;
        m = nm;
    }
    float gm, gl;
    block_online_lse_256(m, l, sm_m, sm_l, gm, gl);
    const float inv_l = 1.0f / gl;
    if (tid == 0) {
        float zt = (tgt >= 0 && tgt < V) ? __bfloat162float(row_ptr[tgt]) : gm;
        losses_out[row] = (tgt >= 0 && tgt < V) ? (gm + logf(gl) - zt) : 0.0f;
    }

    const float sc = (tgt >= 0 && tgt < V) ? grad_scale : 0.0f;
    for (int j8 = tid; j8 < V8; j8 += 256) {
        bf16x8 xv = row_v[j8];
        bf16x8 ov;
        const int base_j = j8 << 3;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f2 = __bfloat1622float2(xv.v[k]);
            const int c0 = base_j + 2 * k;
            const int c1 = c0 + 1;
            float g0 = (__expf(f2.x - gm) * inv_l - (c0 == tgt ? 1.0f : 0.0f)) * sc;
            float g1 = (__expf(f2.y - gm) * inv_l - (c1 == tgt ? 1.0f : 0.0f)) * sc;
            ov.v[k] = __floats2bfloat162_rn(g0, g1);
        }
        row_v[j8] = ov;
    }
}

__device__ __forceinline__ float block_sum_256_v2(float val, float* sm) {
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffffu, val, off);
    if (lane == 0) sm[wid] = val;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += sm[w];
        sm[0] = s;
    }
    __syncthreads();
    float total = sm[0];
    __syncthreads();
    return total;
}

// Kernel 10a: Single-pass BF16 RMSNorm forward (register-cached up to D=4096, 256 threads)
__global__ void gdn_v2_rmsnorm_fwd_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
    __nv_bfloat16* __restrict__ out, float* __restrict__ rstd_out,
    int N, int D, float eps
) {
    __shared__ float sm[8];
    const int tid = threadIdx.x;
    for (int n = blockIdx.x; n < N; n += gridDim.x) {
        const __nv_bfloat16* xr = x + (size_t)n * (size_t)D;
        __nv_bfloat16* orow = out + (size_t)n * (size_t)D;
        float reg[16];
        float ss = 0.0f;
        int k = 0;
        for (int j = tid; j < D; j += 256, ++k) {
            float v = __bfloat162float(xr[j]);
            if (k < 16) reg[k] = v;
            ss = fmaf(v, v, ss);
        }
        float rstd = rsqrtf(block_sum_256_v2(ss, sm) / (float)D + eps);
        if (tid == 0) rstd_out[n] = rstd;
        k = 0;
        for (int j = tid; j < D; j += 256, ++k) {
            float v = (k < 16) ? reg[k] : __bfloat162float(xr[j]);
            orow[j] = __float2bfloat16(v * rstd * w[j]);
        }
    }
}

// Kernel 10b: Contention-free grid-stride BF16 RMSNorm backward
__global__ void gdn_v2_rmsnorm_bwd_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ rstd_in, const __nv_bfloat16* __restrict__ dout,
    __nv_bfloat16* __restrict__ dx_out, float* __restrict__ dw_out,
    int N, int D
) {
    __shared__ float sm[8];
    const int tid = threadIdx.x;
    float dw_acc[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) dw_acc[k] = 0.0f;

    for (int n = blockIdx.x; n < N; n += gridDim.x) {
        const __nv_bfloat16* xr = x + (size_t)n * (size_t)D;
        const __nv_bfloat16* dr = dout + (size_t)n * (size_t)D;
        __nv_bfloat16* dxr = dx_out + (size_t)n * (size_t)D;
        float rstd = rstd_in[n];
        float xn_r[16], gxn_r[16];
        float dot = 0.0f;
        int k = 0;
        for (int j = tid; j < D; j += 256, ++k) {
            float xn = __bfloat162float(xr[j]) * rstd;
            float go = __bfloat162float(dr[j]);
            float gxn = go * w[j];
            if (k < 16) {
                xn_r[k] = xn;
                gxn_r[k] = gxn;
                dw_acc[k] = fmaf(go, xn, dw_acc[k]);
            } else {
                atomicAdd(&dw_out[j], go * xn);
            }
            dot = fmaf(gxn, xn, dot);
        }
        float scale = block_sum_256_v2(dot, sm) / (float)D;
        k = 0;
        for (int j = tid; j < D; j += 256, ++k) {
            float xn  = (k < 16) ? xn_r[k]  : (__bfloat162float(xr[j]) * rstd);
            float gxn = (k < 16) ? gxn_r[k] : (__bfloat162float(dr[j]) * w[j]);
            dxr[j] = __float2bfloat16(rstd * (gxn - xn * scale));
        }
    }
    int k = 0;
    for (int j = tid; j < D && k < 16; j += 256, ++k) {
        atomicAdd(&dw_out[j], dw_acc[k]);
    }
}

// Kernel 11a/b: Fused native-BF16 SwiGLU = SiLU(gate) * up forward & backward
__global__ void gdn_v2_swiglu_fwd_kernel(
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out, int64_t N
) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < N; i += (int64_t)gridDim.x * blockDim.x) {
        float g = __bfloat162float(gate[i]);
        float u = __bfloat162float(up[i]);
        float sig = 1.0f / (1.0f + expf(-g));
        out[i] = __float2bfloat16((g * sig) * u);
    }
}

__global__ void gdn_v2_swiglu_bwd_kernel(
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
    const __nv_bfloat16* __restrict__ dout,
    __nv_bfloat16* __restrict__ dgate, __nv_bfloat16* __restrict__ dup, int64_t N
) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < N; i += (int64_t)gridDim.x * blockDim.x) {
        float g = __bfloat162float(gate[i]);
        float u = __bfloat162float(up[i]);
        float go = __bfloat162float(dout[i]);
        float sig = 1.0f / (1.0f + expf(-g));
        float silu_g = g * sig;
        float dsilu_g = sig * (1.0f + g * (1.0f - sig));
        dgate[i] = __float2bfloat16(go * u * dsilu_g);
        dup[i]   = __float2bfloat16(go * silu_g);
    }
}

__global__ void gdn_v2_swiglu_fwd_vec8_kernel(
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out, int64_t N8
) {
    const bf16x8* gv = reinterpret_cast<const bf16x8*>(gate);
    const bf16x8* uv = reinterpret_cast<const bf16x8*>(up);
    bf16x8*       ov = reinterpret_cast<bf16x8*>(out);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < N8; i += (int64_t)gridDim.x * blockDim.x) {
        bf16x8 g8 = gv[i], u8 = uv[i], o8;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 gf = __bfloat1622float2(g8.v[k]);
            float2 uf = __bfloat1622float2(u8.v[k]);
            float o0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
            float o1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
            o8.v[k] = __floats2bfloat162_rn(o0, o1);
        }
        ov[i] = o8;
    }
}

__global__ void gdn_v2_swiglu_bwd_vec8_kernel(
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
    const __nv_bfloat16* __restrict__ dout,
    __nv_bfloat16* __restrict__ dgate, __nv_bfloat16* __restrict__ dup, int64_t N8
) {
    const bf16x8* gv  = reinterpret_cast<const bf16x8*>(gate);
    const bf16x8* uv  = reinterpret_cast<const bf16x8*>(up);
    const bf16x8* dv  = reinterpret_cast<const bf16x8*>(dout);
    bf16x8*       dgv = reinterpret_cast<bf16x8*>(dgate);
    bf16x8*       duv = reinterpret_cast<bf16x8*>(dup);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < N8; i += (int64_t)gridDim.x * blockDim.x) {
        bf16x8 g8 = gv[i], u8 = uv[i], d8 = dv[i], dg8, du8;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 gf = __bfloat1622float2(g8.v[k]);
            float2 uf = __bfloat1622float2(u8.v[k]);
            float2 df = __bfloat1622float2(d8.v[k]);
            float s0 = 1.0f / (1.0f + __expf(-gf.x));
            float s1 = 1.0f / (1.0f + __expf(-gf.y));
            float sg0 = gf.x * s0, sg1 = gf.y * s1;
            float dsg0 = s0 * (1.0f + gf.x * (1.0f - s0));
            float dsg1 = s1 * (1.0f + gf.y * (1.0f - s1));
            dg8.v[k] = __floats2bfloat162_rn(df.x * uf.x * dsg0, df.y * uf.y * dsg1);
            du8.v[k] = __floats2bfloat162_rn(df.x * sg0,        df.y * sg1);
        }
        dgv[i] = dg8;
        duv[i] = du8;
    }
}

// Kernel 12a: Fused Causal Conv1D (K=4, groups=C, doc-boundary reset_mask!) + SiLU + Q/K L2-norm directly on BF16 [B, T, C]
__global__ void gdn_v2_conv4_silu_l2norm_fwd_kernel(
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ w,
    const uint8_t* __restrict__ reset_mask,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out,
    float* __restrict__ rstd_out, int B, int T, int H_qk, int H_v, float eps
) {
    __shared__ float sw[4];
    const int bt = blockIdx.x, g = blockIdx.y, d = threadIdx.x;
    const int b = bt / T, t = bt % T;
    const int G_tot = 2 * H_qk + H_v;
    const int C = G_tot * 128;
    const int c = g * 128 + d;
    const uint8_t* rm_b = reset_mask ? (reset_mask + (size_t)b * T) : nullptr;

    float u = 0.0f;
    bool blocked = false;
    #pragma unroll
    for (int lag = 0; lag < 4; ++lag) {
        int src_t = t - lag;
        if (lag > 0 && rm_b && rm_b[src_t + 1]) blocked = true;
        if (!blocked && src_t >= 0) {
            float x = __bfloat162float(qkv[((size_t)(b * T + src_t)) * C + c]);
            u = fmaf(x, w[c * 4 + (3 - lag)], u);
        }
    }
    float y = u / (1.0f + expf(-u));

    if (g < 2 * H_qk) {
        float ss = block_sum_128_v2(y * y, sw);
        float rstd = rsqrtf(ss + eps);
        if (d == 0) rstd_out[(size_t)bt * (2 * H_qk) + g] = rstd;
        __nv_bfloat16 y_bf = __float2bfloat16(y * rstd);
        if (g < H_qk) {
            q_out[((size_t)bt * H_qk + g) * 128 + d] = y_bf;
        } else {
            k_out[((size_t)bt * H_qk + (g - H_qk)) * 128 + d] = y_bf;
        }
    } else {
        v_out[((size_t)bt * H_v + (g - 2 * H_qk)) * 128 + d] = __float2bfloat16(y);
    }
}

// Kernel 12b-1: L2-norm + SiLU backward -> du [B, T, C] in FP32 (doc-boundary reset_mask!)
__global__ void gdn_v2_conv4_silu_l2norm_bwd_du_kernel(
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ w, const float* __restrict__ rstd_in,
    const uint8_t* __restrict__ reset_mask,
    const __nv_bfloat16* __restrict__ dq, const __nv_bfloat16* __restrict__ dk, const __nv_bfloat16* __restrict__ dv,
    float* __restrict__ du_out, int B, int T, int H_qk, int H_v
) {
    __shared__ float sw[4];
    const int bt = blockIdx.x, g = blockIdx.y, d = threadIdx.x;
    const int b = bt / T, t = bt % T;
    const int G_tot = 2 * H_qk + H_v;
    const int C = G_tot * 128;
    const int c = g * 128 + d;
    const uint8_t* rm_b = reset_mask ? (reset_mask + (size_t)b * T) : nullptr;

    float u = 0.0f;
    bool blocked = false;
    #pragma unroll
    for (int lag = 0; lag < 4; ++lag) {
        int src_t = t - lag;
        if (lag > 0 && rm_b && rm_b[src_t + 1]) blocked = true;
        if (!blocked && src_t >= 0) {
            u = fmaf(__bfloat162float(qkv[((size_t)(b * T + src_t)) * C + c]), w[c * 4 + (3 - lag)], u);
        }
    }
    float sig = 1.0f / (1.0f + expf(-u));
    float y = u * sig;
    float dsilu = sig * (1.0f + u * (1.0f - sig));

    float dy;
    if (g < 2 * H_qk) {
        float go = (g < H_qk)
            ? __bfloat162float(dq[((size_t)bt * H_qk + g) * 128 + d])
            : __bfloat162float(dk[((size_t)bt * H_qk + (g - H_qk)) * 128 + d]);
        float rstd = rstd_in[(size_t)bt * (2 * H_qk) + g];
        float yn = y * rstd;
        float dot = block_sum_128_v2(go * yn, sw);
        dy = rstd * (go - yn * dot);
    } else {
        dy = __bfloat162float(dv[((size_t)bt * H_v + (g - 2 * H_qk)) * 128 + d]);
    }
    du_out[(size_t)bt * C + c] = dy * dsilu;
}

// Kernel 12b-2: Causal Conv1D (K=4, exact doc-reset transpose!) backward -> dqkv (zero atomics!) & dw
__global__ void gdn_v2_conv4_bwd_dx_dw_kernel(
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ w, const float* __restrict__ du,
    const uint8_t* __restrict__ reset_mask,
    __nv_bfloat16* __restrict__ dqkv_out, float* __restrict__ dw_out,
    int B, int T, int C
) {
    const int b = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
    const size_t base = (size_t)b * T * C + c;
    const uint8_t* rm_b = reset_mask ? (reset_mask + (size_t)b * T) : nullptr;
    for (int t = 0; t < T; ++t) {
        float x = __bfloat162float(qkv[base + (size_t)t * C]);
        bool ok1 = (t + 1 < T) && (!rm_b || !rm_b[t + 1]);
        bool ok2 = ok1 && (t + 2 < T) && (!rm_b || !rm_b[t + 2]);
        bool ok3 = ok2 && (t + 3 < T) && (!rm_b || !rm_b[t + 3]);
        float d0 = ok3 ? du[base + (size_t)(t + 3) * C] : 0.0f;
        float d1 = ok2 ? du[base + (size_t)(t + 2) * C] : 0.0f;
        float d2 = ok1 ? du[base + (size_t)(t + 1) * C] : 0.0f;
        float d3 = du[base + (size_t)t * C];
        dqkv_out[base + (size_t)t * C] = __float2bfloat16(w0 * d0 + w1 * d1 + w2 * d2 + w3 * d3);
        dw0 = fmaf(x, d0, dw0);
        dw1 = fmaf(x, d1, dw1);
        dw2 = fmaf(x, d2, dw2);
        dw3 = fmaf(x, d3, dw3);
    }
    atomicAdd(&dw_out[c * 4 + 0], dw0);
    atomicAdd(&dw_out[c * 4 + 1], dw1);
    atomicAdd(&dw_out[c * 4 + 2], dw2);
    atomicAdd(&dw_out[c * 4 + 3], dw3);
}

// Kernel 13a/b: Fast sm_120 BF16 -> FP8 E4M3 dynamic quant (fused amax + hardware SATFINITE cast)
__device__ __forceinline__ void atomicMaxFloatPos(float* addr, float val) {
    atomicMax(reinterpret_cast<int*>(addr), __float_as_int(val));
}

__global__ void gdn_v2_amax_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, float* __restrict__ scale_out, int64_t N
) {
    __shared__ float sm[8];
    float local_m = 0.0f;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < N; i += (int64_t)gridDim.x * blockDim.x) {
        local_m = fmaxf(local_m, fabsf(__bfloat162float(x[i])));
    }
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) local_m = fmaxf(local_m, __shfl_down_sync(0xffffffffu, local_m, off));
    if (lane == 0) sm[wid] = local_m;
    __syncthreads();
    if (tid == 0) {
        float bm = 0.0f;
        for (int w = 0; w < 8; ++w) bm = fmaxf(bm, sm[w]);
        atomicMaxFloatPos(scale_out, fmaxf(bm * (1.0f / 448.0f), 1e-12f));
    }
}

__global__ void gdn_v2_cast_bf16_to_fp8_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ scale_in,
    uint8_t* __restrict__ out, int64_t N
) {
    const float inv_s = 1.0f / scale_in[0];
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < N; i += (int64_t)gridDim.x * blockDim.x) {
        float v = __bfloat162float(x[i]) * inv_s;
        out[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
    }
}

// Kernel 13c/d: Vectorized 128-bit bf16x8 amax + hardware cvt.e4m3x2 64-bit packed FP8 store
__global__ void gdn_v2_amax_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x, float* __restrict__ scale_out, int64_t N8
) {
    __shared__ float sm[8];
    const bf16x8* xv = reinterpret_cast<const bf16x8*>(x);
    float local_m = 0.0f;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < N8; i += (int64_t)gridDim.x * blockDim.x) {
        bf16x8 v = xv[i];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(v.v[k]);
            local_m = fmaxf(local_m, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) local_m = fmaxf(local_m, __shfl_down_sync(0xffffffffu, local_m, off));
    if (lane == 0) sm[wid] = local_m;
    __syncthreads();
    if (tid == 0) {
        float bm = 0.0f;
        for (int w = 0; w < 8; ++w) bm = fmaxf(bm, sm[w]);
        atomicMaxFloatPos(scale_out, fmaxf(bm * (1.0f / 448.0f), 1e-12f));
    }
}

__global__ void gdn_v2_cast_bf16_to_fp8_vec8_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ scale_in,
    uint8_t* __restrict__ out, int64_t N8
) {
    const float inv_s = 1.0f / scale_in[0];
    const bf16x8* xv = reinterpret_cast<const bf16x8*>(x);
    ushort4* ov = reinterpret_cast<ushort4*>(out);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < N8; i += (int64_t)gridDim.x * blockDim.x) {
        bf16x8 v = xv[i];
        ushort4 p;
        float2 f0 = __bfloat1622float2(v.v[0]); f0.x *= inv_s; f0.y *= inv_s;
        float2 f1 = __bfloat1622float2(v.v[1]); f1.x *= inv_s; f1.y *= inv_s;
        float2 f2 = __bfloat1622float2(v.v[2]); f2.x *= inv_s; f2.y *= inv_s;
        float2 f3 = __bfloat1622float2(v.v[3]); f3.x *= inv_s; f3.y *= inv_s;
        p.x = __nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3);
        p.y = __nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3);
        p.z = __nv_cvt_float2_to_fp8x2(f2, __NV_SATFINITE, __NV_E4M3);
        p.w = __nv_cvt_float2_to_fp8x2(f3, __NV_SATFINITE, __NV_E4M3);
        ov[i] = p;
    }
}

// Kernel 21: Fused 32x32 bank-conflict-free SMEM BF16 [M, K] -> FP8 row-major [M, K] and/or transposed [K, M]
__global__ void gdn_v2_quant_fp8_dual_t_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ scale_in,
    uint8_t* __restrict__ out_row, uint8_t* __restrict__ out_t,
    int M, int K
) {
    __shared__ uint8_t tile[32][33];
    const float inv_s = 1.0f / scale_in[0];
    const int bx = blockIdx.x * 32;
    const int by = blockIdx.y * 32;
    const int tx = threadIdx.x; // 0..31
    const int ty = threadIdx.y; // 0..7

    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        const int r = by + ty + j;
        const int c = bx + tx;
        uint8_t q = 0;
        if (r < M && c < K) {
            float v = __bfloat162float(x[(size_t)r * (size_t)K + c]) * inv_s;
            q = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
            if (out_row != nullptr) out_row[(size_t)r * (size_t)K + c] = q;
        }
        tile[ty + j][tx] = q;
    }
    __syncthreads();
        if (out_t != nullptr) {
        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            const int c_t = bx + ty + j;
            const int r_t = by + tx;
            if (c_t < K && r_t < M) {
                out_t[(size_t)c_t * (size_t)M + r_t] = tile[tx][ty + j];
            }
        }
    }
}

// Kernel 22: Native Blackwell sm_120 NVFP4 (block-16 E2M1 + direct cuBLASLt 128x4 swizzled E4M3 scales + optional SR)
__device__ __forceinline__ size_t nvfp4_scale_swizzle_idx(int r, int kb, int Kb_div4) {
    return (((size_t)(r >> 7) * (size_t)Kb_div4 + (size_t)(kb >> 2)) << 9)
         + ((size_t)(r & 31) << 4)
         + ((size_t)((r >> 5) & 3) << 2)
         + (size_t)(kb & 3);
}

__device__ __forceinline__ float nvfp4_sr_u01(uint32_t seed, uint32_t idx) {
    uint32_t h = (seed ^ idx) * 2654435761u;
    h ^= (h >> 16);
    h *= 0x27d4eb2du;
    h ^= (h >> 15);
    return (float)(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ uint8_t float_to_e2m1(float v, bool use_sr, uint32_t sr_seed, uint32_t elem_id) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    if (!use_sr) {
        uint8_t c = (uint8_t)((a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) + (a >= 1.75f)
                            + (a >= 2.50f) + (a >= 3.50f) + (a >= 5.00f));
        return sign | c;
    }
    if (a >= 6.0f) return sign | 7u;
    float u = nvfp4_sr_u01(sr_seed, elem_id);
    uint8_t c;
    if (a < 2.0f) {
        float s = a * 2.0f;
        int q = (int)s;
        c = (uint8_t)q + ((s - (float)q) > u ? 1u : 0u);
    } else if (a < 4.0f) {
        int q = (int)a;
        c = (uint8_t)(q + 2) + ((a - (float)q) > u ? 1u : 0u);
    } else {
        c = 6u + (((a - 4.0f) * 0.5f) > u ? 1u : 0u);
    }
    return sign | c;
}

__global__ void gdn_v2_amax_nvfp4_vec8_kernel(
    const __nv_bfloat16* __restrict__ x, float* __restrict__ g_scale_out, int64_t N8
) {
    __shared__ float sm[8];
    const bf16x8* xv = reinterpret_cast<const bf16x8*>(x);
    float local_m = 0.0f;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < N8; i += (int64_t)gridDim.x * blockDim.x) {
        bf16x8 v = xv[i];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(v.v[k]);
            local_m = fmaxf(local_m, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) local_m = fmaxf(local_m, __shfl_down_sync(0xffffffffu, local_m, off));
    if (lane == 0) sm[wid] = local_m;
    __syncthreads();
    if (tid == 0) {
        float bm = 0.0f;
        for (int w = 0; w < 8; ++w) bm = fmaxf(bm, sm[w]);
        atomicMaxFloatPos(g_scale_out, fmaxf(bm * (1.0f / (6.0f * 256.0f)), 1e-12f));
    }
}

__global__ void gdn_v2_quant_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ g_scale_in,
    uint64_t* __restrict__ out_fp4, uint8_t* __restrict__ out_scales,
    int M, int K, uint32_t sr_seed
) {
    const float inv_gs = 1.0f / g_scale_in[0];
    const int Kb = K >> 4;
    const int Kb_div4 = Kb >> 2;
    const int64_t total_blks = (int64_t)M * (int64_t)Kb;
    const bf16x8* xv = reinterpret_cast<const bf16x8*>(x);
    const bool use_sr = (sr_seed != 0u);

    for (int64_t bidx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; bidx < total_blks; bidx += (int64_t)gridDim.x * blockDim.x) {
        const int r = (int)(bidx / Kb);
        const int kb = (int)(bidx % Kb);
        bf16x8 v0 = xv[bidx * 2];
        bf16x8 v1 = xv[bidx * 2 + 1];
        float f[16];
        float b_amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 a0 = __bfloat1622float2(v0.v[k]);
            float2 a1 = __bfloat1622float2(v1.v[k]);
            f[2 * k]     = a0.x * inv_gs; f[2 * k + 1] = a0.y * inv_gs;
            f[8 + 2 * k] = a1.x * inv_gs; f[9 + 2 * k] = a1.y * inv_gs;
            b_amax = fmaxf(b_amax, fmaxf(fmaxf(fabsf(f[2 * k]), fabsf(f[2 * k + 1])),
                                         fmaxf(fabsf(f[8 + 2 * k]), fabsf(f[9 + 2 * k]))));
        }
        float bs_f = fminf(fmaxf(b_amax * (1.0f / 6.0f), 1e-12f), 448.0f);
        __nv_fp8_storage_t bs8 = __nv_cvt_float_to_fp8(bs_f, __NV_SATFINITE, __NV_E4M3);
        float bs_rec = fmaxf(__half2float(__nv_cvt_fp8_to_halfraw(bs8, __NV_E4M3)), 1e-12f);
        float inv_bs = 1.0f / bs_rec;
        out_scales[nvfp4_scale_swizzle_idx(r, kb, Kb_div4)] = (uint8_t)bs8;

        uint64_t packed = 0ull;
        const uint32_t base_id = (uint32_t)(bidx << 4);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            uint8_t n0 = float_to_e2m1(f[2 * p]     * inv_bs, use_sr, sr_seed, base_id + (uint32_t)(2 * p));
            uint8_t n1 = float_to_e2m1(f[2 * p + 1] * inv_bs, use_sr, sr_seed, base_id + (uint32_t)(2 * p + 1));
            packed |= ((uint64_t)(n0 | (n1 << 4)) << (8 * p));
        }
        out_fp4[bidx] = packed;
    }
}

__global__ void gdn_v2_quant_nvfp4_t_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ g_scale_in,
    uint64_t* __restrict__ out_fp4_t, uint8_t* __restrict__ out_scales_t,
    int M, int K, uint32_t sr_seed
) {
    __shared__ __nv_bfloat16 tile[64][33];
    const float inv_gs = 1.0f / g_scale_in[0];
    const int bx = blockIdx.x * 32; // along K -> output rows r_t
    const int by = blockIdx.y * 64; // along M -> output 4 blocks of 16
    const int tx = threadIdx.x;     // 0..31
    const int ty = threadIdx.y;     // 0..3
    const int Mb = M >> 4;
    const int Mb_div4 = Mb >> 2;
    const bool use_sr = (sr_seed != 0u);

    #pragma unroll
    for (int j = 0; j < 64; j += 4) {
        int r = by + ty + j;
        int c = bx + tx;
        tile[ty + j][tx] = (r < M && c < K) ? x[(size_t)r * (size_t)K + c] : __float2bfloat16(0.0f);
    }
    __syncthreads();

    const int r_t = bx + tx;
    const int kb_t = (by >> 4) + ty;
    if (r_t < K && kb_t < Mb) {
        float f[16];
        float b_amax = 0.0f;
        const int m0 = ty * 16;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float v = __bfloat162float(tile[m0 + k][tx]) * inv_gs;
            f[k] = v;
            b_amax = fmaxf(b_amax, fabsf(v));
        }
        float bs_f = fminf(fmaxf(b_amax * (1.0f / 6.0f), 1e-12f), 448.0f);
        __nv_fp8_storage_t bs8 = __nv_cvt_float_to_fp8(bs_f, __NV_SATFINITE, __NV_E4M3);
        float bs_rec = fmaxf(__half2float(__nv_cvt_fp8_to_halfraw(bs8, __NV_E4M3)), 1e-12f);
        float inv_bs = 1.0f / bs_rec;
        out_scales_t[nvfp4_scale_swizzle_idx(r_t, kb_t, Mb_div4)] = (uint8_t)bs8;

        uint64_t packed = 0ull;
        const uint32_t base_id = (uint32_t)(((size_t)r_t * (size_t)Mb + kb_t) << 4);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            uint8_t n0 = float_to_e2m1(f[2 * p]     * inv_bs, use_sr, sr_seed, base_id + (uint32_t)(2 * p));
            uint8_t n1 = float_to_e2m1(f[2 * p + 1] * inv_bs, use_sr, sr_seed, base_id + (uint32_t)(2 * p + 1));
            packed |= ((uint64_t)(n0 | (n1 << 4)) << (8 * p));
        }
        out_fp4_t[(size_t)r_t * (size_t)Mb + kb_t] = packed;
    }
}

// Kernel 14: Zero-sync fused sm_120 Trig-Cone Sparse Decode Attention (D=256, R=64 partial RoPE)
__global__ void gdn_v2_trig_cone_sparse_attn_kernel(
    const __nv_bfloat16* __restrict__ q_rot,   // [B, H, 256]
    const __nv_bfloat16* __restrict__ k_pre,   // [B, H_kv, T_k, 256]
    const __nv_bfloat16* __restrict__ v_cache, // [B, H_kv, T_k, 256]
    const __nv_bfloat16* __restrict__ cos_tok, // [T_k, 32]
    const __nv_bfloat16* __restrict__ sin_tok, // [T_k, 32]
    const uint8_t* __restrict__ blk_mask,      // [B, H_kv, N_blk]
    __nv_bfloat16* __restrict__ out,           // [B, H, 256]
    int B, int H, int H_kv, int T_k, int blk_size, int N_blk
) {
    __shared__ float sm[8];
    __shared__ float sm_krot[64];
    const int b = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int G = H / H_kv;
    const int h_kv = h / G;
    const float inv_sqrt_d = 0.0625f; // 1 / sqrt(256)

    const float qd = __bfloat162float(q_rot[((size_t)b * H + h) * 256 + d]);
    const uint8_t* mask_row = blk_mask + ((size_t)b * H_kv + h_kv) * N_blk;
    const __nv_bfloat16* k_base = k_pre + ((size_t)b * H_kv + h_kv) * (size_t)T_k * 256;
    const __nv_bfloat16* v_base = v_cache + ((size_t)b * H_kv + h_kv) * (size_t)T_k * 256;

    float m = -3.402823466e+38f, l = 0.0f, acc = 0.0f;
    for (int blk = 0; blk < N_blk; ++blk) {
        if (!mask_row[blk]) continue;
        int t0 = blk * blk_size;
        int t1 = (t0 + blk_size < T_k) ? (t0 + blk_size) : T_k;
        for (int t = t0; t < t1; ++t) {
            float kd = __bfloat162float(k_base[(size_t)t * 256 + d]);
            if (d < 64) sm_krot[d] = kd;
            __syncthreads();
            if (d < 32) {
                float c = __bfloat162float(cos_tok[(size_t)t * 32 + d]);
                float s = __bfloat162float(sin_tok[(size_t)t * 32 + d]);
                kd = sm_krot[d] * c - sm_krot[d + 32] * s;
            } else if (d < 64) {
                float c = __bfloat162float(cos_tok[(size_t)t * 32 + (d - 32)]);
                float s = __bfloat162float(sin_tok[(size_t)t * 32 + (d - 32)]);
                kd = sm_krot[d - 32] * s + sm_krot[d] * c;
            }
            float score = block_sum_256_v2(qd * kd, sm) * inv_sqrt_d;
            float nm = fmaxf(m, score);
            float alpha = expf(m - nm);
            float p = expf(score - nm);
            float vd = __bfloat162float(v_base[(size_t)t * 256 + d]);
            acc = acc * alpha + p * vd;
            l = l * alpha + p;
            m = nm;
        }
    }
    out[((size_t)b * H + h) * 256 + d] = __float2bfloat16(l > 0.0f ? (acc / l) : 0.0f);
}

// Exact unbiased sign-magnitude FP32 -> BF16 stochastic rounding (NaN/Inf/0-safe, 0 extra VRAM)
__device__ __forceinline__ __nv_bfloat16 float2bf16_sr(float x, uint32_t seed) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return __float2bfloat16(x);
    uint32_t h = (seed ^ 61u) ^ (seed >> 16);
    h *= 9u;
    h ^= (h >> 4);
    h *= 0x27d4eb2du;
    h ^= (h >> 15);
    if ((u & 0x7FFFFFFFu) < 0x7F7F0000u) u += (h & 0xFFFFu);
    return __ushort_as_bfloat16((uint16_t)(u >> 16));
}

// Kernel 15 / 15b: Fused sm_120 BF16-state AdamW (optional FP32 master OR masterless unbiased SR when w_master==nullptr)
__global__ void gdn_v2_adamw_bf16_state_kernel(
    __nv_bfloat16* __restrict__ w_bf16,
    float* __restrict__ w_master,
    const __nv_bfloat16* __restrict__ grad_bf16,
    __nv_bfloat16* __restrict__ m_bf16,
    __nv_bfloat16* __restrict__ v_bf16,
    int64_t N, float lr, float wd, float beta1, float beta2,
    float inv_bc1, float inv_bc2, float eps, float grad_scale, uint32_t sr_seed
) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < N; i += (int64_t)gridDim.x * blockDim.x) {
        float g = __bfloat162float(grad_bf16[i]) * grad_scale;
        float w = (w_master != nullptr) ? w_master[i] : __bfloat162float(w_bf16[i]);
        float m = beta1 * __bfloat162float(m_bf16[i]) + (1.0f - beta1) * g;
        float v = beta2 * __bfloat162float(v_bf16[i]) + (1.0f - beta2) * (g * g);
        m_bf16[i] = float2bf16_sr(m, sr_seed ^ (uint32_t)i);
        v_bf16[i] = float2bf16_sr(v, (sr_seed ^ 0x9E3779B9u) ^ (uint32_t)i);
        float m_hat = m * inv_bc1;
        float v_hat = v * inv_bc2;
        w = w * (1.0f - lr * wd) - lr * (m_hat / (sqrtf(v_hat) + eps));
        if (w_master != nullptr) {
            w_master[i] = w;
            w_bf16[i] = __float2bfloat16(w);
        } else {
            w_bf16[i] = float2bf16_sr(w, (sr_seed ^ 0x85EBCA6Bu) ^ (uint32_t)i);
        }
    }
}

// Kernel 15c: Bit-Split 100%-Exact FP32 Master (w_bf16 + int16 residual) + Blockwise 8-Bit m/v (v^{1/4})
// Total optimizer state = 4.03 B/param (-75% vs FP32 AdamW, ZERO weight rounding noise!)
__global__ void gdn_v2_adamw_bitsplit_8bit_kernel(
    __nv_bfloat16* __restrict__ w_bf16,
    int16_t* __restrict__ w_res,
    const __nv_bfloat16* __restrict__ grad_bf16,
    int8_t* __restrict__ m_q8,
    uint8_t* __restrict__ v_q8,
    float* __restrict__ m_scale,
    float* __restrict__ v_scale,
    int64_t N, float lr, float wd, float beta1, float beta2,
    float inv_bc1, float inv_bc2, float eps, float grad_scale
) {
    __shared__ float sm_m[8];
    __shared__ float sm_s[8];
    const int tid = threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int64_t n_blocks = (N + 255) >> 8;

    for (int64_t blk = blockIdx.x; blk < n_blocks; blk += gridDim.x) {
        const int64_t i = (blk << 8) + tid;
        float m = 0.0f, s = 0.0f;
        if (i < N) {
            float m_old = (float)m_q8[i] * m_scale[blk];
            float s_old = (float)v_q8[i] * v_scale[blk];
            float v_old = s_old * s_old;
            v_old = v_old * v_old;

            float g = __bfloat162float(grad_bf16[i]) * grad_scale;
            m = beta1 * m_old + (1.0f - beta1) * g;
            float v = beta2 * v_old + (1.0f - beta2) * (g * g);
            s = sqrtf(sqrtf(fmaxf(v, 0.0f)));

            // Bit-exact FP32 reconstruction from (RTN w_bf16, signed int16 w_res)
            uint32_t u = ((uint32_t)__bfloat16_as_ushort(w_bf16[i]) << 16) + (uint32_t)(int32_t)w_res[i];
            float w = __uint_as_float(u);
            float m_hat = m * inv_bc1;
            float v_hat = v * inv_bc2;
            w = w * (1.0f - lr * wd) - lr * (m_hat / (sqrtf(v_hat) + eps));

            // Bit-exact FP32 split back into RTN w_bf16 + exact signed int16 residual
            uint32_t u_new = __float_as_uint(w);
            uint16_t top16;
            int16_t res16;
            if ((u_new & 0x7F800000u) == 0x7F800000u || (u_new & 0x7FFFFFFFu) >= 0x7F7F8000u) {
                top16 = (uint16_t)(u_new >> 16);
                res16 = 0;
            } else {
                uint32_t u_round = u_new + 0x8000u;
                top16 = (uint16_t)(u_round >> 16);
                res16 = (int16_t)((int32_t)(u_new - ((uint32_t)top16 << 16)));
            }
            w_bf16[i] = __ushort_as_bfloat16(top16);
            w_res[i] = res16;
        }

        // Parallel 256-thread max reduction for per-tile scales
        float am = fabsf(m), as = s;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
            as = fmaxf(as, __shfl_xor_sync(0xffffffffu, as, off));
        }
        if (lane == 0) { sm_m[wid] = am; sm_s[wid] = as; }
        __syncthreads();
        if (wid == 0) {
            float bm = (lane < 8) ? sm_m[lane] : 0.0f;
            float bs = (lane < 8) ? sm_s[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, off));
                bs = fmaxf(bs, __shfl_xor_sync(0xffffffffu, bs, off));
            }
            if (lane == 0) { sm_m[0] = bm; sm_s[0] = bs; }
        }
        __syncthreads();

        float m_max = sm_m[0];
        float s_max = sm_s[0];
        if (tid == 0) {
            m_scale[blk] = (m_max > 0.0f) ? (m_max / 127.0f) : 0.0f;
            v_scale[blk] = (s_max > 0.0f) ? (s_max / 255.0f) : 0.0f;
        }
        if (i < N) {
            int mq = (m_max > 0.0f) ? __float2int_rn(m * (127.0f / m_max)) : 0;
            int vq = (s_max > 0.0f) ? __float2int_rn(s * (255.0f / s_max)) : 0;
            m_q8[i] = (int8_t)(mq < -127 ? -127 : (mq > 127 ? 127 : mq));
            v_q8[i] = (uint8_t)(vq < 0 ? 0 : (vq > 255 ? 255 : vq));
        }
        __syncthreads();
    }
}

// Kernel 16: Single-launch fused sm_120 Region-Sparse B=1 Decode FFN (gate + up + SwiGLU + down, D=2048)
__global__ void gdn_v2_region_sparse_ffn_b1_kernel(
    const __nv_bfloat16* __restrict__ x,          // [2048]
    const __nv_bfloat16* __restrict__ w_gate,     // [M, 2048]
    const __nv_bfloat16* __restrict__ w_up,       // [M, 2048]
    const __nv_bfloat16* __restrict__ w_down_t,   // [M, 2048] (ffn_down^T for coalesced 128-bit loads)
    const int32_t* __restrict__ sel_regions,      // [K] active region indices
    float* __restrict__ out_f32,                  // [2048] zero-initialized output accumulator
    int R                                         // neurons per region (1..64)
) {
    __shared__ float sx[2048];
    __shared__ float s_act[64];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bf16x8 xv = reinterpret_cast<const bf16x8*>(x)[tid];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(xv.v[i]);
        sx[tid * 8 + i * 2]     = f.x;
        sx[tid * 8 + i * 2 + 1] = f.y;
    }
    __syncthreads();

    const int base_row = sel_regions[blockIdx.x] * R;
    for (int n = warp; n < R; n += 8) {
        const int row = base_row + n;
        const bf16x8* wg_v = reinterpret_cast<const bf16x8*>(w_gate + (size_t)row * 2048);
        const bf16x8* wu_v = reinterpret_cast<const bf16x8*>(w_up   + (size_t)row * 2048);
        float dg = 0.0f, du = 0.0f;
        #pragma unroll
        for (int k = lane; k < 256; k += 32) {
            bf16x8 gv = wg_v[k], uv = wu_v[k];
            const int d0 = k * 8;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 gf = __bfloat1622float2(gv.v[i]);
                float2 uf = __bfloat1622float2(uv.v[i]);
                float x0 = sx[d0 + i * 2], x1 = sx[d0 + i * 2 + 1];
                dg += gf.x * x0 + gf.y * x1;
                du += uf.x * x0 + uf.y * x1;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dg += __shfl_down_sync(0xffffffffu, dg, off);
            du += __shfl_down_sync(0xffffffffu, du, off);
        }
        if (lane == 0) {
            s_act[n] = (dg / (1.0f + expf(-dg))) * du;
        }
    }
    __syncthreads();

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int n = 0; n < R; ++n) {
        float a = s_act[n];
        if (fabsf(a) < 1e-7f) continue;
        bf16x8 dv = reinterpret_cast<const bf16x8*>(w_down_t + (size_t)(base_row + n) * 2048)[tid];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 df = __bfloat1622float2(dv.v[i]);
            acc[i * 2]     += a * df.x;
            acc[i * 2 + 1] += a * df.y;
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        atomicAdd(&out_f32[tid * 8 + i], acc[i]);
    }
}

// Native-BF16 GDN v2C kernels (exact FP32 gamma/tril_inv/dg math, zero-cast native BF16 chunk I/O)
__global__ void gdn_v2_wy_prep_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_bf,
    const __nv_bfloat16* __restrict__ k_bf,
    const __nv_bfloat16* __restrict__ v_bf,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    const uint8_t* __restrict__ reset_m,
    __nv_bfloat16* __restrict__ q_c,
    __nv_bfloat16* __restrict__ k_c,
    __nv_bfloat16* __restrict__ v_c,
    __nv_bfloat16* __restrict__ k_tilde,
    __nv_bfloat16* __restrict__ v_tilde,
    __nv_bfloat16* __restrict__ q_dec,
    __nv_bfloat16* __restrict__ k_end,
    float* __restrict__ gamma_out,
    float* __restrict__ g_end_out,
    float* __restrict__ beta_c_out,
    int B, int T, int H_qk, int H_v, int D, int N_c, int tile_gqa
) {
    const int BH  = B * H_v;
    const int idx = blockIdx.x;
    const int c   = idx / BH;
    const int bh  = idx % BH;
    const int b   = bh / H_v;
    const int h   = bh % H_v;
    const int h_qk = tile_gqa ? (h % H_qk) : (h / (H_v / H_qk));
    const int tid = threadIdx.x;
    const float scale = rsqrtf((float)D);

    __shared__ float s_g[C_CHUNK];
    __shared__ float s_gam[C_CHUNK];
    __shared__ float s_bt[C_CHUNK];
    __shared__ float s_eg[C_CHUNK];
    __shared__ float s_eg_end[C_CHUNK];
    __shared__ uint8_t s_rm[C_CHUNK];
    __shared__ uint8_t s_doc[C_CHUNK];

    load_chunk_doc_ids(reset_m, b, c, T, tid, s_rm, s_doc);
    if (tid < C_CHUNK) {
        int t = c * C_CHUNK + tid;
        float gv = 0.0f, bv = 0.0f;
        if (t < T) {
            size_t si = (size_t)(b * T + t) * H_v + h;
            gv = g_in[si];
            bv = beta_in[si];
        }
        s_g[tid] = gv;
        s_bt[tid] = bv;
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int r = 0; r < C_CHUNK; ++r) {
            if (s_rm[r]) acc = 0.0f;
            else         acc += s_g[r];
            s_gam[r] = acc;
        }
        g_end_out[idx] = (s_doc[C_CHUNK - 1] == 0) ? expf(acc) : 0.0f;
    }
    __syncthreads();

    if (tid < C_CHUNK) {
        float gam = s_gam[tid];
        float gam_end = s_gam[C_CHUNK - 1];
        uint8_t doc_i = s_doc[tid];
        uint8_t doc_end = s_doc[C_CHUNK - 1];
        s_eg[tid]     = (doc_i == 0)       ? __expf(gam)           : 0.0f;
        s_eg_end[tid] = (doc_i == doc_end) ? __expf(gam_end - gam) : 0.0f;
        size_t os = (size_t)idx * C_CHUNK + tid;
        gamma_out[os] = gam;
        beta_c_out[os] = s_bt[tid];
    }
    __syncthreads();

    if (tid >= D) return;

    const __nv_bfloat16 zero_bf = __float2bfloat16(0.0f);
    const size_t chunk_base = (size_t)idx * C_CHUNK * (size_t)D;
    for (int i = 0; i < C_CHUNK; ++i) {
        int t = c * C_CHUNK + i;
        size_t ob = chunk_base + (size_t)i * (size_t)D + tid;
        if (t < T) {
            size_t qkb = ((size_t)(b * T + t) * H_qk + h_qk) * (size_t)D + tid;
            size_t vb  = ((size_t)(b * T + t) * H_v  + h)    * (size_t)D + tid;
            __nv_bfloat16 q_raw = q_bf[qkb];
            __nv_bfloat16 k_raw = k_bf[qkb];
            __nv_bfloat16 v_raw = v_bf[vb];
            float qv = __bfloat162float(q_raw);
            float kv = __bfloat162float(k_raw);
            float vv = __bfloat162float(v_raw);
            float bt = s_bt[i];
            float eg = s_eg[i];
            q_c[ob]     = q_raw;
            k_c[ob]     = k_raw;
            if (v_c != nullptr) v_c[ob] = v_raw;
            k_tilde[ob] = __float2bfloat16(bt * eg * kv);
            v_tilde[ob] = __float2bfloat16(bt * vv);
            q_dec[ob]   = __float2bfloat16(scale * eg * qv);
            k_end[ob]   = __float2bfloat16(s_eg_end[i] * kv);
        } else {
            q_c[ob] = zero_bf; k_c[ob] = zero_bf; if (v_c != nullptr) v_c[ob] = zero_bf;
            k_tilde[ob] = zero_bf; v_tilde[ob] = zero_bf;
            q_dec[ob] = zero_bf; k_end[ob] = zero_bf;
        }
    }
}

// Fast 256-thread 128-bit bf16x8 coalesced WY prep for D == 128 (16 rows in parallel, 4 iters instead of 64!)
__global__ void gdn_v2_wy_prep_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ q_bf,
    const __nv_bfloat16* __restrict__ k_bf,
    const __nv_bfloat16* __restrict__ v_bf,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    const uint8_t* __restrict__ reset_m,
    __nv_bfloat16* __restrict__ q_c,
    __nv_bfloat16* __restrict__ k_c,
    __nv_bfloat16* __restrict__ v_c,
    __nv_bfloat16* __restrict__ k_tilde,
    __nv_bfloat16* __restrict__ v_tilde,
    __nv_bfloat16* __restrict__ q_dec,
    __nv_bfloat16* __restrict__ k_end,
    float* __restrict__ gamma_out,
    float* __restrict__ g_end_out,
    float* __restrict__ beta_c_out,
    int B, int T, int H_qk, int H_v, int N_c, int tile_gqa
) {
    const int BH  = B * H_v;
    const int idx = blockIdx.x;
    const int c   = idx / BH;
    const int bh  = idx % BH;
    const int b   = bh / H_v;
    const int h   = bh % H_v;
    const int h_qk = tile_gqa ? (h % H_qk) : (h / (H_v / H_qk));
    const int tid = threadIdx.x; // 0..255
    const float scale = 0.08838834764831845f; // rsqrtf(128.0f)

    __shared__ float s_g[C_CHUNK];
    __shared__ float s_gam[C_CHUNK];
    __shared__ float s_bt[C_CHUNK];
    __shared__ float s_eg[C_CHUNK];
    __shared__ float s_eg_end[C_CHUNK];
    __shared__ uint8_t s_rm[C_CHUNK];
    __shared__ uint8_t s_doc[C_CHUNK];

    load_chunk_doc_ids(reset_m, b, c, T, tid, s_rm, s_doc);
    if (tid < C_CHUNK) {
        int t = c * C_CHUNK + tid;
        float gv = 0.0f, bv = 0.0f;
        if (t < T) {
            size_t si = (size_t)(b * T + t) * H_v + h;
            gv = g_in[si];
            bv = beta_in[si];
        }
        s_g[tid] = gv;
        s_bt[tid] = bv;
    }
    __syncthreads();

    __shared__ float s_w0_sum;
    if (reset_m == nullptr) {
        if (tid < C_CHUNK) {
            float val = s_g[tid];
            const int lane = tid & 31;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float n = __shfl_up_sync(0xffffffffu, val, off);
                if (lane >= off) val += n;
            }
            if (tid == 31) s_w0_sum = val;
            s_gam[tid] = val;
        }
        __syncthreads();
        if (tid < C_CHUNK) {
            float gam = (tid >= 32) ? (s_gam[tid] + s_w0_sum) : s_gam[tid];
            s_gam[tid] = gam;
            if (tid == C_CHUNK - 1) g_end_out[idx] = __expf(gam);
        }
    } else if (tid == 0) {
        float acc = 0.0f;
        for (int r = 0; r < C_CHUNK; ++r) {
            if (s_rm[r]) acc = 0.0f;
            else         acc += s_g[r];
            s_gam[r] = acc;
        }
        g_end_out[idx] = (s_doc[C_CHUNK - 1] == 0) ? __expf(acc) : 0.0f;
    }
    __syncthreads();

    if (tid < C_CHUNK) {
        float gam = s_gam[tid];
        float gam_end = s_gam[C_CHUNK - 1];
        uint8_t doc_i = s_doc[tid];
        uint8_t doc_end = s_doc[C_CHUNK - 1];
        s_eg[tid]     = (doc_i == 0)       ? __expf(gam)           : 0.0f;
        s_eg_end[tid] = (doc_i == doc_end) ? __expf(gam_end - gam) : 0.0f;
        size_t os = (size_t)idx * C_CHUNK + tid;
        gamma_out[os] = gam;
        beta_c_out[os] = s_bt[tid];
    }
    __syncthreads();

    const int lane_v = tid & 15;  // 0..15 (x8 = 128)
    const int row_sub = tid >> 4; // 0..15 (16 rows in parallel!)
    const bf16x8* q_v  = reinterpret_cast<const bf16x8*>(q_bf);
    const bf16x8* k_v  = reinterpret_cast<const bf16x8*>(k_bf);
    const bf16x8* v_v  = reinterpret_cast<const bf16x8*>(v_bf);
    bf16x8* qc_v  = reinterpret_cast<bf16x8*>(q_c);
    bf16x8* kc_v  = reinterpret_cast<bf16x8*>(k_c);
    bf16x8* vc_v  = reinterpret_cast<bf16x8*>(v_c);
    bf16x8* kt_v  = reinterpret_cast<bf16x8*>(k_tilde);
    bf16x8* vt_v  = reinterpret_cast<bf16x8*>(v_tilde);
    bf16x8* qd_v  = reinterpret_cast<bf16x8*>(q_dec);
    bf16x8* ke_v  = reinterpret_cast<bf16x8*>(k_end);

    bf16x8 zero8;
    #pragma unroll
    for (int k = 0; k < 4; ++k) zero8.v[k] = __floats2bfloat162_rn(0.0f, 0.0f);

    const size_t chunk_base8 = (size_t)idx * C_CHUNK * 16;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int i = row_sub + step * 16;
        const int t = c * C_CHUNK + i;
        const size_t ob8 = chunk_base8 + (size_t)i * 16 + lane_v;
        if (t < T) {
            const size_t qkb8 = ((size_t)(b * T + t) * H_qk + h_qk) * 16 + lane_v;
            const size_t vb8  = ((size_t)(b * T + t) * H_v  + h)    * 16 + lane_v;
            bf16x8 qr = q_v[qkb8], kr = k_v[qkb8], vr = v_v[vb8];
            const float bt = s_bt[i];
            const float eg = s_eg[i];
            const float bteg = bt * eg;
            const float sceg = scale * eg;
            const float ege = s_eg_end[i];
            bf16x8 okt, ovt, oqd, oke;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 q2 = __bfloat1622float2(qr.v[k]);
                float2 k2 = __bfloat1622float2(kr.v[k]);
                float2 v2 = __bfloat1622float2(vr.v[k]);
                okt.v[k] = __floats2bfloat162_rn(bteg * k2.x, bteg * k2.y);
                ovt.v[k] = __floats2bfloat162_rn(bt   * v2.x, bt   * v2.y);
                oqd.v[k] = __floats2bfloat162_rn(sceg * q2.x, sceg * q2.y);
                oke.v[k] = __floats2bfloat162_rn(ege  * k2.x, ege  * k2.y);
            }
            qc_v[ob8] = qr; kc_v[ob8] = kr; if (vc_v != nullptr) vc_v[ob8] = vr;
            kt_v[ob8] = okt; vt_v[ob8] = ovt; qd_v[ob8] = oqd; ke_v[ob8] = oke;
        } else {
            qc_v[ob8] = zero8; kc_v[ob8] = zero8; if (vc_v != nullptr) vc_v[ob8] = zero8;
            kt_v[ob8] = zero8; vt_v[ob8] = zero8; qd_v[ob8] = zero8; ke_v[ob8] = zero8;
        }
    }
}

// Fast 128-thread (4-warp) Schur 4x(16x16) block-recursive lower-triangular inversion (7 barriers vs 65!)
__global__ void gdn_v2_tril_inv_bf16_kernel(
    const __nv_bfloat16* __restrict__ kk,
    const __nv_bfloat16* __restrict__ qk,
    const float* __restrict__ gamma_in,
    const float* __restrict__ beta_c,
    const uint8_t* __restrict__ reset_m,
    __nv_bfloat16* __restrict__ L_inv_out,
    __nv_bfloat16* __restrict__ M_out,
    int B, int T, int H_v, float scale
) {
    const int idx = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;    // 0..3
    const int lane = tid & 31;   // 0..31
    const int BH  = B * H_v;
    const int c_blk = idx / BH;
    const int b_idx = (idx % BH) / H_v;
    __shared__ float s_gam[C_CHUNK];
    __shared__ float s_bt[C_CHUNK];
    __shared__ float s_A[C_CHUNK * C_STRIDE];
    __shared__ float s_X[C_CHUNK * C_STRIDE];
    __shared__ float s_T[3 * 16 * 17];
    __shared__ uint8_t s_rm[C_CHUNK];
    __shared__ uint8_t s_doc[C_CHUNK];

    load_chunk_doc_ids(reset_m, b_idx, c_blk, T, tid, s_rm, s_doc);
    if (tid < C_CHUNK) {
        s_gam[tid] = gamma_in[(size_t)idx * C_CHUNK + tid];
        s_bt[tid]  = beta_c[(size_t)idx * C_CHUNK + tid];
    }
    __syncthreads();

    const size_t mb = (size_t)idx * C_CHUNK * C_CHUNK;
    const int j = tid & 63;
    const int i0 = (tid >> 6) * 32;
    for (int i = i0; i < i0 + 32; ++i) {
        float a_ij = 0.0f, m_ij = 0.0f;
        if (j <= i && s_doc[i] == s_doc[j]) {
            float dec = __expf(s_gam[i] - s_gam[j]);
            m_ij = scale * dec * __bfloat162float(qk[mb + i * C_CHUNK + j]);
            if (j < i) {
                a_ij = s_bt[i] * dec * __bfloat162float(kk[mb + i * C_CHUNK + j]);
            }
        }
        s_A[i * C_STRIDE + j] = a_ij;
        s_X[i * C_STRIDE + j] = (i == j) ? 1.0f : 0.0f;
        M_out[mb + i * C_CHUNK + j] = __float2bfloat16(m_ij);
    }
    __syncthreads();

    // Step 1: Invert all four 16x16 diagonal blocks IN PARALLEL (1 warp per block, 15 warp-local steps!)
    const int b0 = wid * 16;
    for (int r = 1; r < 16; ++r) {
        if (lane < r) {
            float sum = s_A[(b0 + r) * C_STRIDE + (b0 + lane)];
            #pragma unroll 4
            for (int m = lane + 1; m < r; ++m) {
                sum = fmaf(s_A[(b0 + r) * C_STRIDE + (b0 + m)], s_X[(b0 + m) * C_STRIDE + (b0 + lane)], sum);
            }
            s_X[(b0 + r) * C_STRIDE + (b0 + lane)] = -sum;
        }
        __syncwarp();
    }
    __syncthreads();

    // Step 2: Subdiag 1 — X10, X21, X32 in parallel (3 x 256 = 768 elems / 128 = 6 per thread)
    for (int e = tid; e < 768; e += 128) {
        int blk = e >> 8, rem = e & 255, r = rem >> 4, c = rem & 15;
        int bi = (blk + 1) * 16, bj = blk * 16;
        float sum = s_A[(bi + r) * C_STRIDE + (bj + c)];
        #pragma unroll 4
        for (int m = c + 1; m < 16; ++m) {
            sum = fmaf(s_A[(bi + r) * C_STRIDE + (bj + m)], s_X[(bj + m) * C_STRIDE + (bj + c)], sum);
        }
        s_T[blk * 272 + r * 17 + c] = sum;
    }
    __syncthreads();
    for (int e = tid; e < 768; e += 128) {
        int blk = e >> 8, rem = e & 255, r = rem >> 4, c = rem & 15;
        int bi = (blk + 1) * 16, bj = blk * 16;
        float sum = s_T[blk * 272 + r * 17 + c];
        #pragma unroll 4
        for (int m = 0; m < r; ++m) {
            sum = fmaf(s_X[(bi + r) * C_STRIDE + (bi + m)], s_T[blk * 272 + m * 17 + c], sum);
        }
        s_X[(bi + r) * C_STRIDE + (bj + c)] = -sum;
    }
    __syncthreads();

    // Step 3: Subdiag 2 — X20, X31 in parallel (2 x 256 = 512 elems / 128 = 4 per thread)
    for (int e = tid; e < 512; e += 128) {
        int blk = e >> 8, rem = e & 255, r = rem >> 4, c = rem & 15;
        int bi = (blk + 2) * 16, bk = (blk + 1) * 16, bj = blk * 16;
        float sum = s_A[(bi + r) * C_STRIDE + (bj + c)];
        #pragma unroll 4
        for (int m = c + 1; m < 16; ++m) {
            sum = fmaf(s_A[(bi + r) * C_STRIDE + (bj + m)], s_X[(bj + m) * C_STRIDE + (bj + c)], sum);
        }
        #pragma unroll 4
        for (int m = 0; m < 16; ++m) {
            sum = fmaf(s_A[(bi + r) * C_STRIDE + (bk + m)], s_X[(bk + m) * C_STRIDE + (bj + c)], sum);
        }
        s_T[blk * 272 + r * 17 + c] = sum;
    }
    __syncthreads();
    for (int e = tid; e < 512; e += 128) {
        int blk = e >> 8, rem = e & 255, r = rem >> 4, c = rem & 15;
        int bi = (blk + 2) * 16, bj = blk * 16;
        float sum = s_T[blk * 272 + r * 17 + c];
        #pragma unroll 4
        for (int m = 0; m < r; ++m) {
            sum = fmaf(s_X[(bi + r) * C_STRIDE + (bi + m)], s_T[blk * 272 + m * 17 + c], sum);
        }
        s_X[(bi + r) * C_STRIDE + (bj + c)] = -sum;
    }
    __syncthreads();

    // Step 4: Subdiag 3 — X30 (256 elems / 128 = 2 per thread)
    for (int e = tid; e < 256; e += 128) {
        int r = e >> 4, c = e & 15;
        float sum = s_A[(48 + r) * C_STRIDE + c];
        #pragma unroll 4
        for (int m = c + 1; m < 16; ++m) {
            sum = fmaf(s_A[(48 + r) * C_STRIDE + m], s_X[m * C_STRIDE + c], sum);
        }
        #pragma unroll 4
        for (int m = 0; m < 16; ++m) {
            sum = fmaf(s_A[(48 + r) * C_STRIDE + (16 + m)], s_X[(16 + m) * C_STRIDE + c], sum);
        }
        #pragma unroll 4
        for (int m = 0; m < 16; ++m) {
            sum = fmaf(s_A[(48 + r) * C_STRIDE + (32 + m)], s_X[(32 + m) * C_STRIDE + c], sum);
        }
        s_T[r * 17 + c] = sum;
    }
    __syncthreads();
    for (int e = tid; e < 256; e += 128) {
        int r = e >> 4, c = e & 15;
        float sum = s_T[r * 17 + c];
        #pragma unroll 4
        for (int m = 0; m < r; ++m) {
            sum = fmaf(s_X[(48 + r) * C_STRIDE + (48 + m)], s_T[m * 17 + c], sum);
        }
        s_X[(48 + r) * C_STRIDE + c] = -sum;
    }
    __syncthreads();

    for (int i = i0; i < i0 + 32; ++i) {
        L_inv_out[mb + i * C_CHUNK + j] = __float2bfloat16(s_X[i * C_STRIDE + j]);
    }
}

__global__ void gdn_v2_unpack_fwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ y_c,
    __nv_bfloat16* __restrict__ y_out,
    int B, int T, int H_v, int D, int N_c
) {
    const int BH  = B * H_v;
    const int idx = blockIdx.x;
    const int c   = idx / BH;
    const int bh  = idx % BH;
    const int b   = bh / H_v;
    const int h   = bh % H_v;
    const int tid = threadIdx.x;
    if (tid >= D) return;

    const size_t cb = (size_t)idx * C_CHUNK * (size_t)D;
    for (int i = 0; i < C_CHUNK; ++i) {
        int t = c * C_CHUNK + i;
        if (t >= T) break;
        size_t ob = ((size_t)(b * T + t) * H_v + h) * (size_t)D + tid;
        y_out[ob] = y_c[cb + (size_t)i * (size_t)D + tid];
    }
}

__global__ void gdn_v2_pack_dy_bf16_kernel(
    const __nv_bfloat16* __restrict__ dy_in,
    __nv_bfloat16* __restrict__ dy_c,
    int B, int T, int H_v, int D, int N_c
) {
    const int BH  = B * H_v;
    const int idx = blockIdx.x;
    const int c   = idx / BH;
    const int bh  = idx % BH;
    const int b   = bh / H_v;
    const int h   = bh % H_v;
    const int tid = threadIdx.x;
    if (tid >= D) return;

    const __nv_bfloat16 zero_bf = __float2bfloat16(0.0f);
    const size_t cb = (size_t)idx * C_CHUNK * (size_t)D;
    for (int i = 0; i < C_CHUNK; ++i) {
        int t = c * C_CHUNK + i;
        __nv_bfloat16 val = zero_bf;
        if (t < T) {
            size_t ib = ((size_t)(b * T + t) * H_v + h) * (size_t)D + tid;
            val = dy_in[ib];
        }
        dy_c[cb + (size_t)i * (size_t)D + tid] = val;
    }
}

__global__ void gdn_v2_bwd_reduce_bf16_kernel(
    const __nv_bfloat16* __restrict__ dA,
    const __nv_bfloat16* __restrict__ dM,
    const __nv_bfloat16* __restrict__ kk,
    const __nv_bfloat16* __restrict__ qk,
    const float* __restrict__ gamma_in,
    const float* __restrict__ beta_c,
    const uint8_t* __restrict__ reset_m,
    const float* __restrict__ dg_end_s,
    const float* __restrict__ dg_qdec,
    const float* __restrict__ dg_ktil,
    const float* __restrict__ dg_kend,
    const float* __restrict__ db_vec,
    __nv_bfloat16* __restrict__ PM_out,
    __nv_bfloat16* __restrict__ PA_out,
    float* __restrict__ dg_out,
    float* __restrict__ dbeta_out,
    int B, int T, int H_v, int N_c, float scale
) {
    const int BH  = B * H_v;
    const int idx = blockIdx.x;
    const int c   = idx / BH;
    const int bh  = idx % BH;
    const int b   = bh / H_v;
    const int h   = bh % H_v;
    const int i   = threadIdx.x;
    const int t   = c * C_CHUNK + i;

    __shared__ float s_gam[C_CHUNK];
    __shared__ float s_bt[C_CHUNK];
    __shared__ float s_dgam[C_CHUNK];
    __shared__ float s_kend_sum[C_CHUNK];
    __shared__ float s_E[C_CHUNK * C_STRIDE];
    __shared__ uint8_t s_rm[C_CHUNK];
    __shared__ uint8_t s_doc[C_CHUNK];

    load_chunk_doc_ids(reset_m, b, c, T, i, s_rm, s_doc);
    s_gam[i] = gamma_in[(size_t)idx * C_CHUNK + i];
    s_bt[i]  = beta_c[(size_t)idx * C_CHUNK + i];
    __syncthreads();

    const size_t mb = (size_t)idx * C_CHUNK * C_CHUNK;
    float row_e = 0.0f, col_e = 0.0f, db_a = 0.0f;

    for (int j = 0; j < C_CHUNK; ++j) {
        float pm = 0.0f, pa = 0.0f, e_ij = 0.0f;
        if (j <= i && s_doc[i] == s_doc[j]) {
            float dec = __expf(s_gam[i] - s_gam[j]);
            float dm_ij = __bfloat162float(dM[mb + i * C_CHUNK + j]);
            pm = dm_ij * scale * dec;
            if (j < i) {
                float da_ij = __bfloat162float(dA[mb + i * C_CHUNK + j]);
                float kk_ij = __bfloat162float(kk[mb + i * C_CHUNK + j]);
                float qk_ij = __bfloat162float(qk[mb + i * C_CHUNK + j]);
                pa = da_ij * s_bt[i] * dec;
                e_ij = da_ij * (s_bt[i] * dec * kk_ij) + dm_ij * (scale * dec * qk_ij);
                row_e += e_ij;
                db_a  += da_ij * (dec * kk_ij);
            }
        }
        s_E[i * C_STRIDE + j] = e_ij;
        PM_out[mb + i * C_CHUNK + j] = __float2bfloat16(pm);
        PA_out[mb + i * C_CHUNK + j] = __float2bfloat16(pa);
    }
    __syncthreads();

    for (int r = i + 1; r < C_CHUNK; ++r) {
        col_e += s_E[r * C_STRIDE + i];
    }

    size_t si = (size_t)idx * C_CHUNK + i;
    float kend_i = dg_kend[si];
    s_kend_sum[i] = kend_i;
    s_dgam[i] = dg_qdec[si] + dg_ktil[si] - kend_i + row_e - col_e;
    __syncthreads();

    if (i == 0) {
        float tot_kend = dg_end_s[idx];
        for (int r = 0; r < C_CHUNK; ++r) tot_kend += s_kend_sum[r];
        s_dgam[C_CHUNK - 1] += tot_kend;
        float suf = 0.0f;
        for (int r = C_CHUNK - 1; r >= 0; --r) {
            if (s_rm[r]) {
                s_dgam[r] = 0.0f;
                suf = 0.0f;
            } else {
                suf += s_dgam[r];
                s_dgam[r] = suf;
            }
        }
    }
    __syncthreads();

    if (t < T) {
        size_t oi = (size_t)(b * T + t) * H_v + h;
        float dg_v = (reset_m != nullptr && reset_m[(size_t)b * T + t] != 0) ? 0.0f : s_dgam[i];
        dg_out[oi]    = dg_v;
        dbeta_out[oi] = db_vec[si] + db_a;
    }
}

__global__ void gdn_v2_scatter_bwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ dq_c,
    const __nv_bfloat16* __restrict__ dk_c,
    const __nv_bfloat16* __restrict__ dv_c,
    __nv_bfloat16* __restrict__ dq_out,
    __nv_bfloat16* __restrict__ dk_out,
    __nv_bfloat16* __restrict__ dv_out,
    int B, int T, int H_qk, int H_v, int D, int N_c, int tile_gqa
) {
    const int BH_qk = B * H_qk;
    const int BH_v  = B * H_v;
    const int G     = H_v / H_qk;
    const int qidx  = blockIdx.x;
    const int c     = qidx / BH_qk;
    const int bhqk  = qidx % BH_qk;
    const int b     = bhqk / H_qk;
    const int h_qk  = bhqk % H_qk;
    const int tid   = threadIdx.x;
    if (tid >= D) return;

    for (int i = 0; i < C_CHUNK; ++i) {
        int t = c * C_CHUNK + i;
        if (t >= T) break;
        float sq = 0.0f, sk = 0.0f;
        for (int g_i = 0; g_i < G; ++g_i) {
            int h = tile_gqa ? (h_qk + g_i * H_qk) : (h_qk * G + g_i);
            int idx_v = c * BH_v + (b * H_v + h);
            size_t cb = ((size_t)idx_v * C_CHUNK + i) * (size_t)D + tid;
            sq += __bfloat162float(dq_c[cb]);
            sk += __bfloat162float(dk_c[cb]);
            size_t ov = ((size_t)(b * T + t) * H_v + h) * (size_t)D + tid;
            dv_out[ov] = dv_c[cb];
        }
        size_t oqk = ((size_t)(b * T + t) * H_qk + h_qk) * (size_t)D + tid;
        dq_out[oqk] = __float2bfloat16(sq);
        dk_out[oqk] = __float2bfloat16(sk);
    }
}

// Kernel 18: Zero-alloc GPU 3x3 orthogonal rotation C = R * H (or inverse split R^T * Y) on BF16 [3, M]
__global__ void gdn_v2_rot3_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ in3,
    __nv_bfloat16* __restrict__ out3,
    float r00, float r01, float r02,
    float r10, float r11, float r12,
    float r20, float r21, float r22,
    int64_t M8
) {
    const bf16x8* in_v  = reinterpret_cast<const bf16x8*>(in3);
    bf16x8*       out_v = reinterpret_cast<bf16x8*>(out3);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < M8; i += (int64_t)gridDim.x * blockDim.x) {
        bf16x8 a0 = in_v[i];
        bf16x8 a1 = in_v[M8 + i];
        bf16x8 a2 = in_v[2 * M8 + i];
        bf16x8 o0, o1, o2;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f0 = __bfloat1622float2(a0.v[k]);
            float2 f1 = __bfloat1622float2(a1.v[k]);
            float2 f2 = __bfloat1622float2(a2.v[k]);
            o0.v[k] = __floats2bfloat162_rn(r00 * f0.x + r01 * f1.x + r02 * f2.x, r00 * f0.y + r01 * f1.y + r02 * f2.y);
            o1.v[k] = __floats2bfloat162_rn(r10 * f0.x + r11 * f1.x + r12 * f2.x, r10 * f0.y + r11 * f1.y + r12 * f2.y);
            o2.v[k] = __floats2bfloat162_rn(r20 * f0.x + r21 * f1.x + r22 * f2.x, r20 * f0.y + r21 * f1.y + r22 * f2.y);
        }
        out_v[i]          = o0;
        out_v[M8 + i]     = o1;
        out_v[2 * M8 + i] = o2;
    }
}

__global__ void gdn_v2_rot3_bf16_scalar_kernel(
    const __nv_bfloat16* __restrict__ in3,
    __nv_bfloat16* __restrict__ out3,
    float r00, float r01, float r02,
    float r10, float r11, float r12,
    float r20, float r21, float r22,
    int64_t M
) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < M; i += (int64_t)gridDim.x * blockDim.x) {
        float x0 = __bfloat162float(in3[i]);
        float x1 = __bfloat162float(in3[M + i]);
        float x2 = __bfloat162float(in3[2 * M + i]);
        out3[i]         = __float2bfloat16(r00 * x0 + r01 * x1 + r02 * x2);
        out3[M + i]     = __float2bfloat16(r10 * x0 + r11 * x1 + r12 * x2);
        out3[2 * M + i] = __float2bfloat16(r20 * x0 + r21 * x1 + r22 * x2);
    }
}

// Kernel 19: Fused coalesced BF16 Partial-RoPE (NeoX R=64 on D=256; inv=0 FWD, inv=1 BWD; shared or per-batch per-doc cos/sin)
__global__ void gdn_v2_partial_rope_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,    // [B, T, H, 256]
    const float* __restrict__ cos_t,        // [T, 32] or [B, T, 32]
    const float* __restrict__ sin_t,        // [T, 32] or [B, T, 32]
    __nv_bfloat16* __restrict__ out,        // [B, T, H, 256]
    int T, int H, int inv, int cos_batched
) {
    const int d = threadIdx.x; // 0..255
    const int bth = blockIdx.x;
    const int bt = bth / H;
    const int idx_t = cos_batched ? bt : (bt % T);
    const size_t base = (size_t)bth * 256;
    if (d < 32) {
        float x1 = __bfloat162float(x[base + d]);
        float x2 = __bfloat162float(x[base + d + 32]);
        float c  = cos_t[(size_t)idx_t * 32 + d];
        float s  = sin_t[(size_t)idx_t * 32 + d];
        out[base + d] = __float2bfloat16(inv ? (x1 * c + x2 * s) : (x1 * c - x2 * s));
    } else if (d < 64) {
        int j = d - 32;
        float x1 = __bfloat162float(x[base + j]);
        float x2 = __bfloat162float(x[base + d]);
        float c  = cos_t[(size_t)idx_t * 32 + j];
        float s  = sin_t[(size_t)idx_t * 32 + j];
        out[base + d] = __float2bfloat16(inv ? (x2 * c - x1 * s) : (x2 * c + x1 * s));
    } else {
        out[base + d] = x[base + d];
    }
}

// Kernel 20a: 1-barrier coalesced GDN v2C BWD dot-products (dg_qdec, dg_ktil, dg_kend, db_vec)
__global__ void gdn_v2_bwd_dots_bf16_kernel(
    const __nv_bfloat16* __restrict__ dQ_dec,
    const __nv_bfloat16* __restrict__ q_dec,
    const __nv_bfloat16* __restrict__ dk_tilde,
    const __nv_bfloat16* __restrict__ k_tilde,
    const __nv_bfloat16* __restrict__ dK_end,
    const __nv_bfloat16* __restrict__ k_end,
    const __nv_bfloat16* __restrict__ dv_tilde,
    const __nv_bfloat16* __restrict__ v_c,
    const __nv_bfloat16* __restrict__ k_c,
    const float* __restrict__ gamma_c,      // [BHN, C]
    const uint8_t* __restrict__ reset_m,    // optional [B, T]
    float* __restrict__ dg_qdec_out,        // [BHN, C]
    float* __restrict__ dg_ktil_out,        // [BHN, C]
    float* __restrict__ dg_kend_out,        // [BHN, C]
    float* __restrict__ db_vec_out,         // [BHN, C]
    int B, int T, int H_v, int D
) {
    __shared__ float sw[5][4];
    const int row = blockIdx.x; // 0 .. BHN*C - 1
    const int d = threadIdx.x;  // 0..127
    const int lane = d & 31;
    const int wid  = d >> 5;
    const size_t idx = (size_t)row * (size_t)D + d;
    float pq = 0.0f, pkt = 0.0f, pke = 0.0f, pv = 0.0f, pkc = 0.0f;
    if (d < D) {
        float dkt = __bfloat162float(dk_tilde[idx]);
        pq  = __bfloat162float(dQ_dec[idx])   * __bfloat162float(q_dec[idx]);
        pkt = dkt                             * __bfloat162float(k_tilde[idx]);
        pke = __bfloat162float(dK_end[idx])   * __bfloat162float(k_end[idx]);
        pv  = __bfloat162float(dv_tilde[idx]) * __bfloat162float(v_c[idx]);
        pkc = dkt                             * __bfloat162float(k_c[idx]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        pq  += __shfl_down_sync(0xffffffffu, pq,  off);
        pkt += __shfl_down_sync(0xffffffffu, pkt, off);
        pke += __shfl_down_sync(0xffffffffu, pke, off);
        pv  += __shfl_down_sync(0xffffffffu, pv,  off);
        pkc += __shfl_down_sync(0xffffffffu, pkc, off);
    }
    if (lane == 0) {
        sw[0][wid] = pq;
        sw[1][wid] = pkt;
        sw[2][wid] = pke;
        sw[3][wid] = pv;
        sw[4][wid] = pkc;
    }
    __syncthreads();
    if (d == 0) {
        bool rst_le = false;
        if (reset_m != nullptr) {
            const int chunk_idx = row >> 6;
            const int i_tok = row & 63;
            const int BH = B * H_v;
            const int c_blk = chunk_idx / BH;
            const int b_idx = (chunk_idx % BH) / H_v;
            const int base_t = c_blk * C_CHUNK;
            for (int r = 0; r <= i_tok; ++r) {
                int tr = base_t + r;
                if (tr < T && reset_m[(size_t)b_idx * T + tr] != 0) { rst_le = true; break; }
            }
        }
        float eg = rst_le ? 0.0f : expf(gamma_c[row]);
        dg_qdec_out[row] = sw[0][0] + sw[0][1] + sw[0][2] + sw[0][3];
        dg_ktil_out[row] = sw[1][0] + sw[1][1] + sw[1][2] + sw[1][3];
        dg_kend_out[row] = sw[2][0] + sw[2][1] + sw[2][2] + sw[2][3];
        db_vec_out[row]  = (sw[3][0] + sw[3][1] + sw[3][2] + sw[3][3])
                         + eg * (sw[4][0] + sw[4][1] + sw[4][2] + sw[4][3]);
    }
}

// Kernel 20b: Fused GDN v2C BWD combine + GQA scatter-reduce (eliminates 150MB dq_c/dk_c/dv_c buffers!)
__global__ void gdn_v2_scatter_bwd_fused_bf16_kernel(
    const __nv_bfloat16* __restrict__ dQ_dec,
    const __nv_bfloat16* __restrict__ pm_k,
    const __nv_bfloat16* __restrict__ dk_tilde,
    const __nv_bfloat16* __restrict__ dK_end,
    const __nv_bfloat16* __restrict__ pmt_q,
    const __nv_bfloat16* __restrict__ pa_k,
    const __nv_bfloat16* __restrict__ dv_tilde,
    const float* __restrict__ gamma_c,      // [BHN, C]
    const float* __restrict__ beta_c,       // [BHN, C]
    const uint8_t* __restrict__ reset_m,    // optional [B, T]
    __nv_bfloat16* __restrict__ dq_out,     // [B, T, H_qk, D]
    __nv_bfloat16* __restrict__ dk_out,     // [B, T, H_qk, D]
    __nv_bfloat16* __restrict__ dv_out,     // [B, T, H_v,  D]
    int B, int T, int H_qk, int H_v, int D, int tile_gqa, float scale
) {
    const int BH_qk = B * H_qk;
    const int BH_v  = B * H_v;
    const int G     = H_v / H_qk;
    const int qidx  = blockIdx.x;
    const int c     = qidx / BH_qk;
    const int bhqk  = qidx % BH_qk;
    const int b     = bhqk / H_qk;
    const int h_qk  = bhqk % H_qk;
    const int tid   = threadIdx.x;
    __shared__ uint8_t s_rm[C_CHUNK];
    __shared__ uint8_t s_doc[C_CHUNK];
    load_chunk_doc_ids(reset_m, b, c, T, tid, s_rm, s_doc);
    if (tid >= D) return;
    const uint8_t doc_end = s_doc[C_CHUNK - 1];

    for (int i = 0; i < C_CHUNK; ++i) {
        int t = c * C_CHUNK + i;
        if (t >= T) break;
        const uint8_t doc_i = s_doc[i];
        float sq = 0.0f, sk = 0.0f;
        for (int g_i = 0; g_i < G; ++g_i) {
            int h = tile_gqa ? (h_qk + g_i * H_qk) : (h_qk * G + g_i);
            int idx_v = c * BH_v + (b * H_v + h);
            size_t gs = (size_t)idx_v * C_CHUNK;
            float gam = gamma_c[gs + i];
            float gam_end = gamma_c[gs + (C_CHUNK - 1)];
            float eg = (doc_i == 0) ? __expf(gam) : 0.0f;
            float eg_end = (doc_i == doc_end) ? __expf(gam_end - gam) : 0.0f;
            float bt = beta_c[gs + i];
            size_t cb = (gs + i) * (size_t)D + tid;

            sq += (scale * eg) * __bfloat162float(dQ_dec[cb]) + __bfloat162float(pm_k[cb]);
            sk += (bt * eg) * __bfloat162float(dk_tilde[cb])
                + eg_end * __bfloat162float(dK_end[cb])
                + __bfloat162float(pmt_q[cb])
                + __bfloat162float(pa_k[cb]);
            size_t ov = ((size_t)(b * T + t) * H_v + h) * (size_t)D + tid;
            dv_out[ov] = __float2bfloat16(bt * __bfloat162float(dv_tilde[cb]));
        }
        size_t oqk = ((size_t)(b * T + t) * H_qk + h_qk) * (size_t)D + tid;
        dq_out[oqk] = __float2bfloat16(sq);
        dk_out[oqk] = __float2bfloat16(sk);
    }
}

// Kernel 17a: Zero-spill, 170-SM-saturated B=6 Region-Sparse Gate+Up+SwiGLU -> L2-hot act6[6, K*R]
__global__ void gdn_v2_rs_ffn_b6_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x6,         // [6, 2048]
    const __nv_bfloat16* __restrict__ w_gate,     // [M, 2048]
    const __nv_bfloat16* __restrict__ w_up,       // [M, 2048]
    const int32_t* __restrict__ sel_regions,      // [K]
    float* __restrict__ act6,                     // [6, K*R]
    int K, int R
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_act = K * R;
    const int idx = blockIdx.x * 8 + warp;
    if (idx >= n_act) return;

    const int row = sel_regions[idx / R] * R + (idx % R);
    const bf16x8* wg_v = reinterpret_cast<const bf16x8*>(w_gate + (size_t)row * 2048);
    const bf16x8* wu_v = reinterpret_cast<const bf16x8*>(w_up   + (size_t)row * 2048);
    const bf16x8* xs0 = reinterpret_cast<const bf16x8*>(x6 + 0 * 2048);
    const bf16x8* xs1 = reinterpret_cast<const bf16x8*>(x6 + 1 * 2048);
    const bf16x8* xs2 = reinterpret_cast<const bf16x8*>(x6 + 2 * 2048);
    const bf16x8* xs3 = reinterpret_cast<const bf16x8*>(x6 + 3 * 2048);
    const bf16x8* xs4 = reinterpret_cast<const bf16x8*>(x6 + 4 * 2048);
    const bf16x8* xs5 = reinterpret_cast<const bf16x8*>(x6 + 5 * 2048);

    float dg[6] = {0, 0, 0, 0, 0, 0};
    float du[6] = {0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int k = lane; k < 256; k += 32) {
        bf16x8 gv = wg_v[k], uv = wu_v[k];
        bf16x8 x0 = xs0[k], x1 = xs1[k], x2 = xs2[k], x3 = xs3[k], x4 = xs4[k], x5 = xs5[k];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 g2 = __bfloat1622float2(gv.v[i]);
            float2 u2 = __bfloat1622float2(uv.v[i]);
            float2 f0 = __bfloat1622float2(x0.v[i]); dg[0] += g2.x * f0.x + g2.y * f0.y; du[0] += u2.x * f0.x + u2.y * f0.y;
            float2 f1 = __bfloat1622float2(x1.v[i]); dg[1] += g2.x * f1.x + g2.y * f1.y; du[1] += u2.x * f1.x + u2.y * f1.y;
            float2 f2 = __bfloat1622float2(x2.v[i]); dg[2] += g2.x * f2.x + g2.y * f2.y; du[2] += u2.x * f2.x + u2.y * f2.y;
            float2 f3 = __bfloat1622float2(x3.v[i]); dg[3] += g2.x * f3.x + g2.y * f3.y; du[3] += u2.x * f3.x + u2.y * f3.y;
            float2 f4 = __bfloat1622float2(x4.v[i]); dg[4] += g2.x * f4.x + g2.y * f4.y; du[4] += u2.x * f4.x + u2.y * f4.y;
            float2 f5 = __bfloat1622float2(x5.v[i]); dg[5] += g2.x * f5.x + g2.y * f5.y; du[5] += u2.x * f5.x + u2.y * f5.y;
        }
    }
    #pragma unroll
    for (int b = 0; b < 6; ++b) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dg[b] += __shfl_down_sync(0xffffffffu, dg[b], off);
            du[b] += __shfl_down_sync(0xffffffffu, du[b], off);
        }
        if (lane == 0) {
            act6[(size_t)b * n_act + idx] = (dg[b] / (1.0f + __expf(-dg[b]))) * du[b];
        }
    }
}

// Kernel 17b: Zero-atomic, Zero-memset, Direct-BF16 B=6 Region-Sparse Down-Proj (256 blocks across D=2048!)
__global__ void gdn_v2_rs_ffn_b6_down_kernel(
    const float* __restrict__ act6,               // [6, K*R]
    const __nv_bfloat16* __restrict__ w_down,     // [2048, M] (native row-major ffn_down!)
    const int32_t* __restrict__ sel_regions,      // [K]
    __nv_bfloat16* __restrict__ out6_bf16,        // [6, 2048]
    int K, int R, int M
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * 8 + warp;
    if (d >= 2048) return;

    const __nv_bfloat16* wd_row = w_down + (size_t)d * M;
    const int n_act = K * R;
    float acc[6] = {0, 0, 0, 0, 0, 0};

    if ((R & 7) == 0) {
        const int r8 = R >> 3;
        const int total_v = K * r8;
        for (int v = lane; v < total_v; v += 32) {
            const int reg = sel_regions[v / r8];
            const int sub = v % r8;
            const int col0 = reg * R + sub * 8;
            const int idx0 = v * 8;
            bf16x8 wv = *reinterpret_cast<const bf16x8*>(wd_row + col0);
            float wf[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 w2 = __bfloat1622float2(wv.v[i]);
                wf[i * 2] = w2.x; wf[i * 2 + 1] = w2.y;
            }
            #pragma unroll
            for (int b = 0; b < 6; ++b) {
                const float* ab = act6 + (size_t)b * n_act + idx0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[b] += wf[i] * ab[i];
            }
        }
    } else {
        for (int idx = lane; idx < n_act; idx += 32) {
            int col = sel_regions[idx / R] * R + (idx % R);
            float w = __bfloat162float(wd_row[col]);
            #pragma unroll
            for (int b = 0; b < 6; ++b) acc[b] += w * act6[(size_t)b * n_act + idx];
        }
    }

    #pragma unroll
    for (int b = 0; b < 6; ++b) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[b] += __shfl_down_sync(0xffffffffu, acc[b], off);
        }
        if (lane == 0) {
            out6_bf16[(size_t)b * 2048 + d] = __float2bfloat16(acc[b]);
        }
    }
}

// Kernel 23: Fused 1-pass full-248K online CE + Top-16 KL in-place BF16 (CUDA-Graph safe, g_ids<0 => 0 grad!)
__global__ void gdn_v2_online_topk_kd_inplace_bf16_vec8_kernel(
    __nv_bfloat16* __restrict__ logits,
    const int64_t* __restrict__ g_ids,
    const int64_t* __restrict__ t_ids,
    const float*   __restrict__ t_lps,
    int N, int V,
    float ce_scale, float kl_scale, float inv_tau, float eos_weight,
    int64_t eos_id, int64_t stop1, int64_t stop2
) {
    __shared__ float   sm_m[8], sm_l[8];
    __shared__ int64_t sm_tid[16];
    __shared__ float   sm_dcand[16];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int V8  = V >> 3;
    __nv_bfloat16* row_ptr = logits + (size_t)row * (size_t)V;
    bf16x8* row_v = reinterpret_cast<bf16x8*>(row_ptr);
    const int64_t tgt = g_ids[row];

    if (tgt < 0 || tgt >= V) {
        bf16x8 z;
        __nv_bfloat162 z2 = __floats2bfloat162_rn(0.0f, 0.0f);
        #pragma unroll
        for (int k = 0; k < 4; ++k) z.v[k] = z2;
        for (int j8 = tid; j8 < V8; j8 += 256) row_v[j8] = z;
        return;
    }

    const bool is_stop = (tgt == eos_id) || (tgt == stop1) || (tgt == stop2);
    const float sw = is_stop ? eos_weight : 1.0f;

    if (tid < 16) {
        const unsigned m16 = 0x0000ffffu;
        int64_t cid = t_ids[(size_t)row * 16 + tid];
        float   tlp = t_lps[(size_t)row * 16 + tid];
        bool    vld = (tid == 0) || (tlp > -29.5f);
        bool    inb = (cid >= 0 && cid < V);
        float   tv  = vld ? tlp : -1e9f;
        float   sv  = (vld && inb) ? __bfloat162float(row_ptr[cid]) : -1e9f;

        float mt = tv, ms = sv;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            mt = fmaxf(mt, __shfl_xor_sync(m16, mt, off));
            ms = fmaxf(ms, __shfl_xor_sync(m16, ms, off));
        }
        float pt = vld ? __expf((tv - mt) * inv_tau) : 0.0f;
        float ps = (vld && inb) ? __expf((sv - ms) * inv_tau) : 0.0f;
        float st = pt, ss = ps;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            st += __shfl_xor_sync(m16, st, off);
            ss += __shfl_xor_sync(m16, ss, off);
        }
        pt = (st > 0.0f) ? (pt / st) : 0.0f;
        ps = (ss > 0.0f) ? (ps / ss) : 0.0f;
        sm_tid[tid]   = (vld && inb) ? cid : -1;
        sm_dcand[tid] = (vld && inb) ? ((ps - pt) * (kl_scale * sw)) : 0.0f;
    }
    __syncthreads();

    float m = -3.402823466e+38f, l = 0.0f;
    for (int j8 = tid; j8 < V8; j8 += 256) {
        bf16x8 xv = row_v[j8];
        float f[8];
        float lm = -3.402823466e+38f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f2 = __bfloat1622float2(xv.v[k]);
            f[2 * k]     = f2.x;
            f[2 * k + 1] = f2.y;
            lm = fmaxf(lm, fmaxf(f2.x, f2.y));
        }
        float nm = fmaxf(m, lm);
        float s8 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) s8 += __expf(f[k] - nm);
        l = l * __expf(m - nm) + s8;
        m = nm;
    }
    float gm, gl;
    block_online_lse_256(m, l, sm_m, sm_l, gm, gl);
    const float inv_l = 1.0f / gl;
    const float sc = ce_scale * sw;

    for (int j8 = tid; j8 < V8; j8 += 256) {
        bf16x8 xv = row_v[j8];
        bf16x8 ov;
        const int base_j = j8 << 3;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f2 = __bfloat1622float2(xv.v[k]);
            const int c0 = base_j + 2 * k;
            const int c1 = c0 + 1;
            float g0 = (__expf(f2.x - gm) * inv_l - (c0 == tgt ? 1.0f : 0.0f)) * sc;
            float g1 = (__expf(f2.y - gm) * inv_l - (c1 == tgt ? 1.0f : 0.0f)) * sc;
            ov.v[k] = __floats2bfloat162_rn(g0, g1);
        }
        row_v[j8] = ov;
    }
    __syncthreads();

    if (tid == 0) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            int64_t cid = sm_tid[k];
            if (cid >= 0) {
                row_ptr[cid] = __float2bfloat16(__bfloat162float(row_ptr[cid]) + sm_dcand[k]);
            }
        }
    }
}

// Kernel 23B: Exact 17-Bucket Full-Vocab (Top-16 + Tail-Bucket) Forward+Reverse KL + CE in-place BF16!
__global__ void gdn_v2_online_topk_tail_kd_inplace_bf16_vec8_kernel(
    __nv_bfloat16* __restrict__ logits,
    const int64_t* __restrict__ g_ids,
    const int64_t* __restrict__ t_ids,
    const float*   __restrict__ t_lps,
    int N, int V,
    float ce_scale, float kl_scale, float rev_kl_frac, float eos_weight,
    int64_t eos_id, int64_t stop1, int64_t stop2
) {
    __shared__ float   sm_m[8], sm_l[8];
    __shared__ int64_t sm_tid[16];
    __shared__ float   sm_dcand[16];
    __shared__ float   sm_tail_sc;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int V8  = V >> 3;
    __nv_bfloat16* row_ptr = logits + (size_t)row * (size_t)V;
    bf16x8* row_v = reinterpret_cast<bf16x8*>(row_ptr);
    const int64_t tgt = g_ids[row];

    if (tgt < 0 || tgt >= V) {
        bf16x8 z;
        __nv_bfloat162 z2 = __floats2bfloat162_rn(0.0f, 0.0f);
        #pragma unroll
        for (int k = 0; k < 4; ++k) z.v[k] = z2;
        for (int j8 = tid; j8 < V8; j8 += 256) row_v[j8] = z;
        return;
    }

    const bool is_stop = (tgt == eos_id) || (tgt == stop1) || (tgt == stop2);
    const float sw = is_stop ? eos_weight : 1.0f;

    float m = -3.402823466e+38f, l = 0.0f;
    for (int j8 = tid; j8 < V8; j8 += 256) {
        bf16x8 xv = row_v[j8];
        float f[8];
        float lm = -3.402823466e+38f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f2 = __bfloat1622float2(xv.v[k]);
            f[2 * k]     = f2.x;
            f[2 * k + 1] = f2.y;
            lm = fmaxf(lm, fmaxf(f2.x, f2.y));
        }
        float nm = fmaxf(m, lm);
        float s8 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) s8 += __expf(f[k] - nm);
        l = l * __expf(m - nm) + s8;
        m = nm;
    }
    float gm, gl;
    block_online_lse_256(m, l, sm_m, sm_l, gm, gl);
    const float inv_l = 1.0f / gl;

    if (tid < 16) {
        const unsigned m16 = 0x0000ffffu;
        int64_t cid = t_ids[(size_t)row * 16 + tid];
        float   tlp = t_lps[(size_t)row * 16 + tid];
        bool    vld = (tid == 0) || (tlp > -29.5f);
        bool    inb = (cid >= 0 && cid < V);
        bool    ok  = vld && inb;
        float   qc  = ok ? (__expf(__bfloat162float(row_ptr[cid]) - gm) * inv_l) : 0.0f;
        float   pc  = ok ? fminf(fmaxf(__expf(tlp), 0.0f), 1.0f) : 0.0f;
        float q_sum = qc, p_sum = pc;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            q_sum += __shfl_xor_sync(m16, q_sum, off);
            p_sum += __shfl_xor_sync(m16, p_sum, off);
        }
        float Q_tail = fmaxf(1.0f - fminf(q_sum, 1.0f - 1e-5f), 1e-5f);
        float P_tail = fmaxf(1.0f - fminf(p_sum, 1.0f), 0.0f);
        float gamma_fwd = fminf(fmaxf(1.0f - P_tail / Q_tail, -3.0f), 1.0f);
        float gc_fwd = qc - pc;
        float gamma_kl = gamma_fwd, gc = gc_fwd;
        if (rev_kl_frac > 0.0f) {
            float rc = ok ? fminf(fmaxf(logf(fmaxf(qc, 1e-7f)) - logf(fmaxf(pc, 1e-7f)), -6.0f), 6.0f) : 0.0f;
            float rt = fminf(fmaxf(logf(fmaxf(Q_tail, 1e-7f)) - logf(fmaxf(P_tail, 1e-7f)), -6.0f), 6.0f);
            float qr = qc * rc;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) qr += __shfl_xor_sync(m16, qr, off);
            float r_bar = qr + Q_tail * rt;
            gamma_kl = (1.0f - rev_kl_frac) * gamma_fwd + rev_kl_frac * (rt - r_bar);
            gc = (1.0f - rev_kl_frac) * gc_fwd + rev_kl_frac * (qc * (rc - r_bar));
        }
        if (tid == 0) sm_tail_sc = (ce_scale + kl_scale * gamma_kl) * sw;
        sm_tid[tid]   = ok ? cid : -1;
        sm_dcand[tid] = ok ? ((gc - gamma_kl * qc) * (kl_scale * sw)) : 0.0f;
    }
    __syncthreads();

    const float tail_sc = sm_tail_sc;
    const float ce_sw   = ce_scale * sw;
    for (int j8 = tid; j8 < V8; j8 += 256) {
        bf16x8 xv = row_v[j8];
        bf16x8 ov;
        const int base_j = j8 << 3;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f2 = __bfloat1622float2(xv.v[k]);
            const int c0 = base_j + 2 * k;
            const int c1 = c0 + 1;
            float g0 = __expf(f2.x - gm) * inv_l * tail_sc - (c0 == tgt ? ce_sw : 0.0f);
            float g1 = __expf(f2.y - gm) * inv_l * tail_sc - (c1 == tgt ? ce_sw : 0.0f);
            ov.v[k] = __floats2bfloat162_rn(g0, g1);
        }
        row_v[j8] = ov;
    }
    __syncthreads();

    if (tid == 0) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            int64_t cid = sm_tid[k];
            if (cid >= 0) {
                row_ptr[cid] = __float2bfloat16(__bfloat162float(row_ptr[cid]) + sm_dcand[k]);
            }
        }
    }
}

// Kernel 26a: Persistent 44 KB SMEM (2 CTAs/SM = 2x Occupancy!) WMMA Inter-Chunk GDN Forward (D=128, C=64)
__global__ void gdn_v2_interchunk_fwd_wmma_bf16_kernel(
    const __nv_bfloat16* __restrict__ W0,
    const __nv_bfloat16* __restrict__ U0,
    const __nv_bfloat16* __restrict__ M,
    const __nv_bfloat16* __restrict__ q_dec,
    const __nv_bfloat16* __restrict__ k_end,
    const float*         __restrict__ g_end,
    const __nv_bfloat16* __restrict__ s_init,
    __nv_bfloat16*       __restrict__ Y_c,
    __nv_bfloat16*       __restrict__ U_eff_out,
    __nv_bfloat16*       __restrict__ S_ckpts_out,
    __nv_bfloat16*       __restrict__ S_final_out,
    int N_c, int BH
) {
    using namespace nvcuda;
    __shared__ __nv_bfloat16 sm_S[128 * 64]; // 16 KB
    __shared__ __nv_bfloat16 sm_U[64  * 64]; //  8 KB
    __shared__ __nv_bfloat16 sm_A[64  * 128];// 16 KB (aliased as sm_M[64*64] after q_dec@S!)
    __shared__ float         sm_acc[4 * 256];//  4 KB -> 44 KB TOTAL (2 CTAs/SM on sm_120!)

    const int col_off = blockIdx.x * 64;
    const int bh      = blockIdx.y;
    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int r0_64   = wid * 16;

    bf16x8 z;
    __nv_bfloat162 z2 = __floats2bfloat162_rn(0.0f, 0.0f);
    #pragma unroll
    for (int k = 0; k < 4; ++k) z.v[k] = z2;
    if (s_init != nullptr) {
        const __nv_bfloat16* s0 = s_init + (size_t)bh * (128 * 128);
        for (int i = tid; i < 1024; i += 128) {
            int r = i >> 3, c8 = i & 7;
            reinterpret_cast<bf16x8*>(sm_S)[i] =
                *reinterpret_cast<const bf16x8*>(s0 + r * 128 + col_off + (c8 << 3));
        }
    } else {
        for (int i = tid; i < 1024; i += 128) reinterpret_cast<bf16x8*>(sm_S)[i] = z;
    }
    __syncthreads();

    float* my_acc = sm_acc + wid * 256;
    for (int c = 0; c < N_c; ++c) {
        const size_t idx_bh  = (size_t)c * (size_t)BH + (size_t)bh;
        const size_t off_64d = idx_bh * (64 * 128);
        const size_t off_64  = idx_bh * (64 * 64);
        const float  ge      = g_end[idx_bh];

        if (S_ckpts_out != nullptr) {
            __nv_bfloat16* sc_ptr = S_ckpts_out + idx_bh * (128 * 128);
            for (int i = tid; i < 1024; i += 128) {
                int r = i >> 3, c8 = i & 7;
                *reinterpret_cast<bf16x8*>(sc_ptr + r * 128 + col_off + (c8 << 3)) =
                    reinterpret_cast<const bf16x8*>(sm_S)[i];
            }
        }

        const bf16x8* w0_v = reinterpret_cast<const bf16x8*>(W0 + off_64d);
        for (int i = tid; i < 1024; i += 128) reinterpret_cast<bf16x8*>(sm_A)[i] = w0_v[i];
        __syncthreads();

        const __nv_bfloat16* u0_ptr = U0 + off_64d;
        __nv_bfloat16* ue_ptr = (U_eff_out != nullptr) ? (U_eff_out + off_64d) : nullptr;
        #pragma unroll
        for (int j0 = 0; j0 < 64; j0 += 16) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            #pragma unroll
            for (int k = 0; k < 128; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, sm_A + r0_64 * 128 + k, 128);
                wmma::load_matrix_sync(fb, sm_S + k * 64 + j0, 64);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(my_acc, acc, 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int e = lane; e < 256; e += 32) {
                int r = r0_64 + (e >> 4), cl = j0 + (e & 15);
                __nv_bfloat16 ub = __float2bfloat16(__bfloat162float(u0_ptr[r * 128 + col_off + cl]) - my_acc[e]);
                sm_U[r * 64 + cl] = ub;
                if (ue_ptr != nullptr) ue_ptr[r * 128 + col_off + cl] = ub;
            }
        }
        __syncthreads();

        const bf16x8* qd_v = reinterpret_cast<const bf16x8*>(q_dec + off_64d);
        for (int i = tid; i < 1024; i += 128) reinterpret_cast<bf16x8*>(sm_A)[i] = qd_v[i];
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_y[4];
        #pragma unroll
        for (int jt = 0; jt < 4; ++jt) {
            const int j0 = jt * 16;
            wmma::fill_fragment(acc_y[jt], 0.0f);
            #pragma unroll
            for (int k = 0; k < 128; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, sm_A + r0_64 * 128 + k, 128);
                wmma::load_matrix_sync(fb, sm_S + k * 64 + j0, 64);
                wmma::mma_sync(acc_y[jt], fa, fb, acc_y[jt]);
            }
        }
        __syncthreads();

        const bf16x8* m_v = reinterpret_cast<const bf16x8*>(M + off_64);
        for (int i = tid; i < 512; i += 128) reinterpret_cast<bf16x8*>(sm_A)[i] = m_v[i];
        __syncthreads();

        __nv_bfloat16* yc_ptr = Y_c + off_64d;
        #pragma unroll
        for (int jt = 0; jt < 4; ++jt) {
            const int j0 = jt * 16;
            #pragma unroll
            for (int k = 0; k < 64; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fm;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fu;
                wmma::load_matrix_sync(fm, sm_A + r0_64 * 64 + k, 64);
                wmma::load_matrix_sync(fu, sm_U + k * 64 + j0, 64);
                wmma::mma_sync(acc_y[jt], fm, fu, acc_y[jt]);
            }
            wmma::store_matrix_sync(my_acc, acc_y[jt], 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int e = lane; e < 256; e += 32) {
                int r = r0_64 + (e >> 4), cl = j0 + (e & 15);
                yc_ptr[r * 128 + col_off + cl] = __float2bfloat16(my_acc[e]);
            }
        }
        __syncthreads();

        const bf16x8* ke_v = reinterpret_cast<const bf16x8*>(k_end + off_64d);
        for (int i = tid; i < 1024; i += 128) reinterpret_cast<bf16x8*>(sm_A)[i] = ke_v[i];
        __syncthreads();

        #pragma unroll
        for (int band = 0; band < 2; ++band) {
            const int r0_128 = band * 64 + wid * 16;
            #pragma unroll
            for (int j0 = 0; j0 < 64; j0 += 16) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                #pragma unroll
                for (int k = 0; k < 64; k += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> fa_t;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fu;
                    wmma::load_matrix_sync(fa_t, sm_A + k * 128 + r0_128, 128);
                    wmma::load_matrix_sync(fu, sm_U + k * 64 + j0, 64);
                    wmma::mma_sync(acc, fa_t, fu, acc);
                }
                wmma::store_matrix_sync(my_acc, acc, 16, wmma::mem_row_major);
                __syncwarp();
                #pragma unroll
                for (int e = lane; e < 256; e += 32) {
                    int r = r0_128 + (e >> 4), cl = j0 + (e & 15);
                    sm_S[r * 64 + cl] = __float2bfloat16(__bfloat162float(sm_S[r * 64 + cl]) * ge + my_acc[e]);
                }
            }
        }
        __syncthreads();
    }

    if (S_final_out != nullptr) {
        __nv_bfloat16* sf_ptr = S_final_out + (size_t)bh * (128 * 128);
        for (int i = tid; i < 1024; i += 128) {
            int r = i >> 3, c8 = i & 7;
            *reinterpret_cast<bf16x8*>(sf_ptr + r * 128 + col_off + (c8 << 3)) =
                reinterpret_cast<const bf16x8*>(sm_S)[i];
        }
    }
}

// Kernel 24b: Persistent SMEM WMMA Inter-Chunk GDN Backward (D=128, C=64, 2 CTAs/head, 44 KB static SMEM)
__global__ void gdn_v2_interchunk_bwd_wmma_bf16_kernel(
    const __nv_bfloat16* __restrict__ W0,
    const __nv_bfloat16* __restrict__ k_end,
    const __nv_bfloat16* __restrict__ S_ckpts,
    const __nv_bfloat16* __restrict__ M_T_dY,
    const __nv_bfloat16* __restrict__ qT_dY,
    const float*         __restrict__ g_end,
    const __nv_bfloat16* __restrict__ ds_final,
    __nv_bfloat16*       __restrict__ dU0_out,
    __nv_bfloat16*       __restrict__ dS_all_out,
    float*               __restrict__ dg_end_out,
    __nv_bfloat16*       __restrict__ ds_init_out,
    int N_c, int BH
) {
    using namespace nvcuda;
    __shared__ __nv_bfloat16 sm_dS[128 * 64];
    __shared__ __nv_bfloat16 sm_dU[64  * 64];
    __shared__ __nv_bfloat16 sm_A [64  * 128];
    __shared__ float         sm_acc[4 * 256];
    __shared__ float         sm_red[4];

    const int col_off = blockIdx.x * 64;
    const int bh      = blockIdx.y;
    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int r0_64   = wid * 16;
    float* my_acc     = sm_acc + wid * 256;

    bf16x8 z;
    __nv_bfloat162 z2 = __floats2bfloat162_rn(0.0f, 0.0f);
    #pragma unroll
    for (int k = 0; k < 4; ++k) z.v[k] = z2;
    if (ds_final != nullptr) {
        const __nv_bfloat16* df = ds_final + (size_t)bh * (128 * 128);
        for (int i = tid; i < 1024; i += 128) {
            int r = i >> 3, c8 = i & 7;
            reinterpret_cast<bf16x8*>(sm_dS)[i] =
                *reinterpret_cast<const bf16x8*>(df + r * 128 + col_off + (c8 << 3));
        }
    } else {
        for (int i = tid; i < 1024; i += 128) reinterpret_cast<bf16x8*>(sm_dS)[i] = z;
    }
    __syncthreads();

    for (int c = N_c - 1; c >= 0; --c) {
        const size_t idx_bh  = (size_t)c * (size_t)BH + (size_t)bh;
        const size_t off_64d = idx_bh * (64 * 128);
        const size_t off_dd  = idx_bh * (128 * 128);
        const float  ge      = g_end[idx_bh];

        __nv_bfloat16* ds_store = dS_all_out + off_dd;
        const __nv_bfloat16* sc_ptr = S_ckpts + off_dd;
        float dot_acc = 0.0f;
        for (int i = tid; i < 1024; i += 128) {
            int r = i >> 3, c8 = i & 7;
            bf16x8 dsv = reinterpret_cast<const bf16x8*>(sm_dS)[i];
            *reinterpret_cast<bf16x8*>(ds_store + r * 128 + col_off + (c8 << 3)) = dsv;
            bf16x8 scv = *reinterpret_cast<const bf16x8*>(sc_ptr + r * 128 + col_off + (c8 << 3));
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 a = __bfloat1622float2(dsv.v[k]);
                float2 b = __bfloat1622float2(scv.v[k]);
                dot_acc += a.x * b.x + a.y * b.y;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot_acc += __shfl_down_sync(0xffffffffu, dot_acc, off);
        if (lane == 0) sm_red[wid] = dot_acc;

        const bf16x8* ke_v = reinterpret_cast<const bf16x8*>(k_end + off_64d);
        for (int i = tid; i < 1024; i += 128) reinterpret_cast<bf16x8*>(sm_A)[i] = ke_v[i];
        __syncthreads();
        if (tid == 0) atomicAdd(&dg_end_out[idx_bh], (sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3]) * ge);

        const __nv_bfloat16* mtdy_ptr = M_T_dY + off_64d;
        __nv_bfloat16* du_ptr = dU0_out + off_64d;
        #pragma unroll
        for (int j0 = 0; j0 < 64; j0 += 16) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            #pragma unroll
            for (int k = 0; k < 128; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, sm_A + r0_64 * 128 + k, 128);
                wmma::load_matrix_sync(fb, sm_dS + k * 64 + j0, 64);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(my_acc, acc, 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int e = lane; e < 256; e += 32) {
                int r = r0_64 + (e >> 4), cl = j0 + (e & 15);
                __nv_bfloat16 dub = __float2bfloat16(__bfloat162float(mtdy_ptr[r * 128 + col_off + cl]) + my_acc[e]);
                sm_dU[r * 64 + cl] = dub;
                du_ptr[r * 128 + col_off + cl] = dub;
            }
        }
        __syncthreads();

        const bf16x8* w0_v = reinterpret_cast<const bf16x8*>(W0 + off_64d);
        for (int i = tid; i < 1024; i += 128) reinterpret_cast<bf16x8*>(sm_A)[i] = w0_v[i];
        __syncthreads();

        const __nv_bfloat16* qtdy_ptr = qT_dY + off_dd;
        #pragma unroll
        for (int band = 0; band < 2; ++band) {
            const int r0_128 = band * 64 + wid * 16;
            #pragma unroll
            for (int j0 = 0; j0 < 64; j0 += 16) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                #pragma unroll
                for (int k = 0; k < 64; k += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> fa_t;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fu;
                    wmma::load_matrix_sync(fa_t, sm_A + k * 128 + r0_128, 128);
                    wmma::load_matrix_sync(fu, sm_dU + k * 64 + j0, 64);
                    wmma::mma_sync(acc, fa_t, fu, acc);
                }
                wmma::store_matrix_sync(my_acc, acc, 16, wmma::mem_row_major);
                __syncwarp();
                #pragma unroll
                for (int e = lane; e < 256; e += 32) {
                    int r = r0_128 + (e >> 4), cl = j0 + (e & 15);
                    float nv = __bfloat162float(sm_dS[r * 64 + cl]) * ge
                             + __bfloat162float(qtdy_ptr[r * 128 + col_off + cl])
                             - my_acc[e];
                    sm_dS[r * 64 + cl] = __float2bfloat16(nv);
                }
            }
        }
        __syncthreads();
    }

    if (ds_init_out != nullptr) {
        __nv_bfloat16* di_ptr = ds_init_out + (size_t)bh * (128 * 128);
        for (int i = tid; i < 1024; i += 128) {
            int r = i >> 3, c8 = i & 7;
            *reinterpret_cast<bf16x8*>(di_ptr + r * 128 + col_off + (c8 << 3)) =
                reinterpret_cast<const bf16x8*>(sm_dS)[i];
        }
    }
}

// Kernel 25a: 128-thread 100%-coalesced SMEM GDN BWD reduce + fused PA_sym = PA + PA^T (35.8 KB static SMEM)
__global__ void gdn_v2_bwd_reduce_coalesced_bf16_kernel(
    const __nv_bfloat16* __restrict__ dA,
    const __nv_bfloat16* __restrict__ dM,
    const __nv_bfloat16* __restrict__ kk,
    const __nv_bfloat16* __restrict__ qk,
    const float* __restrict__ gamma_in,
    const float* __restrict__ beta_c,
    const uint8_t* __restrict__ reset_m,
    const float* __restrict__ dg_end_s,
    const float* __restrict__ dg_qdec,
    const float* __restrict__ dg_ktil,
    const float* __restrict__ dg_kend,
    const float* __restrict__ db_vec,
    __nv_bfloat16* __restrict__ PM_out,
    __nv_bfloat16* __restrict__ PA_sym_out,
    float* __restrict__ dg_out,
    float* __restrict__ dbeta_out,
    int B, int T, int H_v, int N_c, float scale
) {
    const int BH  = B * H_v;
    const int idx = blockIdx.x;
    const int c   = idx / BH;
    const int bh  = idx % BH;
    const int b   = bh / H_v;
    const int h   = bh % H_v;
    const int tid = threadIdx.x;
    const int j   = tid & 63;
    const int i0  = (tid >> 6) * 32;
    const int w_sub = j >> 5;
    const int lane  = j & 31;

    __shared__ float s_gam[C_CHUNK], s_bt[C_CHUNK], s_dgam[C_CHUNK], s_kend[C_CHUNK];
    __shared__ float s_E[C_CHUNK * C_STRIDE];
    __shared__ float s_PA[C_CHUNK * C_STRIDE];
    __shared__ float s_re2[C_CHUNK][2];
    __shared__ float s_db2[C_CHUNK][2];
    __shared__ uint8_t s_rm[C_CHUNK];
    __shared__ uint8_t s_doc[C_CHUNK];

    load_chunk_doc_ids(reset_m, b, c, T, tid, s_rm, s_doc);
    if (tid < C_CHUNK) {
        s_gam[tid] = gamma_in[(size_t)idx * C_CHUNK + tid];
        s_bt[tid]  = beta_c[(size_t)idx * C_CHUNK + tid];
    }
    __syncthreads();

    const size_t mb = (size_t)idx * C_CHUNK * C_CHUNK;
    for (int i = i0; i < i0 + 32; ++i) {
        float pm = 0.0f, pa = 0.0f, e_ij = 0.0f, dba = 0.0f;
        if (j <= i && s_doc[i] == s_doc[j]) {
            float dec = __expf(s_gam[i] - s_gam[j]);
            float dm_ij = __bfloat162float(dM[mb + i * C_CHUNK + j]);
            pm = dm_ij * scale * dec;
            if (j < i) {
                float da_ij = __bfloat162float(dA[mb + i * C_CHUNK + j]);
                float kk_ij = __bfloat162float(kk[mb + i * C_CHUNK + j]);
                float qk_ij = __bfloat162float(qk[mb + i * C_CHUNK + j]);
                pa   = da_ij * s_bt[i] * dec;
                e_ij = da_ij * (s_bt[i] * dec * kk_ij) + dm_ij * (scale * dec * qk_ij);
                dba  = da_ij * (dec * kk_ij);
            }
        }
        s_E[i * C_STRIDE + j]  = e_ij;
        s_PA[i * C_STRIDE + j] = pa;
        PM_out[mb + i * C_CHUNK + j] = __float2bfloat16(pm);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            e_ij += __shfl_down_sync(0xffffffffu, e_ij, off);
            dba  += __shfl_down_sync(0xffffffffu, dba,  off);
        }
        if (lane == 0) {
            s_re2[i][w_sub] = e_ij;
            s_db2[i][w_sub] = dba;
        }
    }
    __syncthreads();

    for (int i = i0; i < i0 + 32; ++i) {
        PA_sym_out[mb + i * C_CHUNK + j] = __float2bfloat16(s_PA[i * C_STRIDE + j] + s_PA[j * C_STRIDE + i]);
    }

    if (tid < C_CHUNK) {
        float col_e = 0.0f;
        for (int r = tid + 1; r < C_CHUNK; ++r) col_e += s_E[r * C_STRIDE + tid];
        float row_e = s_re2[tid][0] + s_re2[tid][1];
        float db_a  = s_db2[tid][0] + s_db2[tid][1];
        size_t si = (size_t)idx * C_CHUNK + tid;
        float kend_i = dg_kend[si];
        s_kend[tid] = kend_i;
        s_dgam[tid] = dg_qdec[si] + dg_ktil[si] - kend_i + row_e - col_e;
        s_db2[tid][0] = db_a;
    }
    __syncthreads();

    if (tid == 0) {
        float tot_kend = dg_end_s[idx];
        for (int r = 0; r < C_CHUNK; ++r) tot_kend += s_kend[r];
        s_dgam[C_CHUNK - 1] += tot_kend;
        float suf = 0.0f;
        for (int r = C_CHUNK - 1; r >= 0; --r) {
            if (s_rm[r]) {
                s_dgam[r] = 0.0f;
                suf = 0.0f;
            } else {
                suf += s_dgam[r];
                s_dgam[r] = suf;
            }
        }
    }
    __syncthreads();

    if (tid < C_CHUNK) {
        int t = c * C_CHUNK + tid;
        if (t < T) {
            size_t oi = (size_t)(b * T + t) * H_v + h;
            size_t si = (size_t)idx * C_CHUNK + tid;
            dg_out[oi]    = (reset_m != nullptr && reset_m[(size_t)b * T + t] != 0) ? 0.0f : s_dgam[tid];
            dbeta_out[oi] = db_vec[si] + s_db2[tid][0];
        }
    }
}

// Kernel 25b: 256-thread 128-bit bf16x8 coalesced unpack_fwd (D==128, 16 rows in parallel!)
__global__ void gdn_v2_unpack_fwd_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ y_c, __nv_bfloat16* __restrict__ y_out,
    int B, int T, int H_v, int N_c
) {
    const int BH = B * H_v, idx = blockIdx.x, c = idx / BH, bh = idx % BH, b = bh / H_v, h = bh % H_v;
    const int tid = threadIdx.x, lane_v = tid & 15, row_sub = tid >> 4;
    const bf16x8* yc_v = reinterpret_cast<const bf16x8*>(y_c);
    bf16x8* yo_v = reinterpret_cast<bf16x8*>(y_out);
    const size_t cb8 = (size_t)idx * C_CHUNK * 16;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int i = row_sub + step * 16, t = c * C_CHUNK + i;
        if (t < T) yo_v[((size_t)(b * T + t) * H_v + h) * 16 + lane_v] = yc_v[cb8 + (size_t)i * 16 + lane_v];
    }
}

// Kernel 25c: 256-thread 128-bit bf16x8 coalesced pack_dy (D==128, 16 rows in parallel!)
__global__ void gdn_v2_pack_dy_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ dy_in, __nv_bfloat16* __restrict__ dy_c,
    int B, int T, int H_v, int N_c
) {
    const int BH = B * H_v, idx = blockIdx.x, c = idx / BH, bh = idx % BH, b = bh / H_v, h = bh % H_v;
    const int tid = threadIdx.x, lane_v = tid & 15, row_sub = tid >> 4;
    const bf16x8* di_v = reinterpret_cast<const bf16x8*>(dy_in);
    bf16x8* dc_v = reinterpret_cast<bf16x8*>(dy_c);
    const size_t cb8 = (size_t)idx * C_CHUNK * 16;
    bf16x8 zero8;
    #pragma unroll
    for (int k = 0; k < 4; ++k) zero8.v[k] = __floats2bfloat162_rn(0.0f, 0.0f);
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int i = row_sub + step * 16, t = c * C_CHUNK + i;
        dc_v[cb8 + (size_t)i * 16 + lane_v] = (t < T) ? di_v[((size_t)(b * T + t) * H_v + h) * 16 + lane_v] : zero8;
    }
}

// Kernel 25d: 256-thread 128-bit bf16x8 coalesced scatter_bwd_fused (D==128, G<=8, SMEM gamma/beta!)
__global__ void gdn_v2_scatter_bwd_fused_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ dQ_dec, const __nv_bfloat16* __restrict__ pm_k,
    const __nv_bfloat16* __restrict__ dk_tilde, const __nv_bfloat16* __restrict__ dK_end,
    const __nv_bfloat16* __restrict__ pmt_q, const __nv_bfloat16* __restrict__ pa_k,
    const __nv_bfloat16* __restrict__ dv_tilde,
    const float* __restrict__ gamma_c, const float* __restrict__ beta_c,
    const uint8_t* __restrict__ reset_m,
    __nv_bfloat16* __restrict__ dq_out, __nv_bfloat16* __restrict__ dk_out, __nv_bfloat16* __restrict__ dv_out,
    int B, int T, int H_qk, int H_v, int tile_gqa, float scale
) {
    const int BH_qk = B * H_qk, BH_v = B * H_v, G = H_v / H_qk;
    const int qidx = blockIdx.x, c = qidx / BH_qk, bhqk = qidx % BH_qk, b = bhqk / H_qk, h_qk = bhqk % H_qk;
    const int tid = threadIdx.x, lane_v = tid & 15, row_sub = tid >> 4;
    __shared__ float s_eg[8 * C_CHUNK], s_eg_end[8 * C_CHUNK], s_bt[8 * C_CHUNK];
    __shared__ uint8_t s_rm[C_CHUNK], s_doc[C_CHUNK];
    load_chunk_doc_ids(reset_m, b, c, T, tid, s_rm, s_doc);
    const uint8_t doc_end = s_doc[C_CHUNK - 1];
    for (int e = tid; e < G * C_CHUNK; e += 256) {
        int g_i = e >> 6, i = e & 63;
        int h = tile_gqa ? (h_qk + g_i * H_qk) : (h_qk * G + g_i);
        size_t gs = (size_t)(c * BH_v + b * H_v + h) * C_CHUNK;
        float gam = gamma_c[gs + i], gam_end = gamma_c[gs + (C_CHUNK - 1)];
        s_eg[e]     = (s_doc[i] == 0)       ? __expf(gam)           : 0.0f;
        s_eg_end[e] = (s_doc[i] == doc_end) ? __expf(gam_end - gam) : 0.0f;
        s_bt[e] = beta_c[gs + i];
    }
    __syncthreads();

    const bf16x8* dqd_v = reinterpret_cast<const bf16x8*>(dQ_dec);
    const bf16x8* pmk_v = reinterpret_cast<const bf16x8*>(pm_k);
    const bf16x8* dkt_v = reinterpret_cast<const bf16x8*>(dk_tilde);
    const bf16x8* dke_v = reinterpret_cast<const bf16x8*>(dK_end);
    const bf16x8* pmq_v = reinterpret_cast<const bf16x8*>(pmt_q);
    const bf16x8* pak_v = reinterpret_cast<const bf16x8*>(pa_k);
    const bf16x8* dvt_v = reinterpret_cast<const bf16x8*>(dv_tilde);
    bf16x8* dqo_v = reinterpret_cast<bf16x8*>(dq_out);
    bf16x8* dko_v = reinterpret_cast<bf16x8*>(dk_out);
    bf16x8* dvo_v = reinterpret_cast<bf16x8*>(dv_out);

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int i = row_sub + step * 16, t = c * C_CHUNK + i;
        if (t >= T) break;
        float sq[8] = {0}, sk[8] = {0};
        for (int g_i = 0; g_i < G; ++g_i) {
            int h = tile_gqa ? (h_qk + g_i * H_qk) : (h_qk * G + g_i);
            int idx_v = c * BH_v + (b * H_v + h);
            size_t cb8 = ((size_t)idx_v * C_CHUNK + i) * 16 + lane_v;
            float eg = s_eg[g_i * C_CHUNK + i], ege = s_eg_end[g_i * C_CHUNK + i], bt = s_bt[g_i * C_CHUNK + i];
            float sc_eg = scale * eg, bt_eg = bt * eg;
            bf16x8 v_dqd = dqd_v[cb8], v_pmk = pmk_v[cb8], v_dkt = dkt_v[cb8];
            bf16x8 v_dke = dke_v[cb8], v_pmq = pmq_v[cb8], v_pak = pak_v[cb8], v_dvt = dvt_v[cb8];
            bf16x8 ov;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f_dqd = __bfloat1622float2(v_dqd.v[k]), f_pmk = __bfloat1622float2(v_pmk.v[k]);
                float2 f_dkt = __bfloat1622float2(v_dkt.v[k]), f_dke = __bfloat1622float2(v_dke.v[k]);
                float2 f_pmq = __bfloat1622float2(v_pmq.v[k]), f_pak = __bfloat1622float2(v_pak.v[k]);
                float2 f_dvt = __bfloat1622float2(v_dvt.v[k]);
                sq[2*k]   += sc_eg * f_dqd.x + f_pmk.x;
                sq[2*k+1] += sc_eg * f_dqd.y + f_pmk.y;
                sk[2*k]   += bt_eg * f_dkt.x + ege * f_dke.x + f_pmq.x + f_pak.x;
                sk[2*k+1] += bt_eg * f_dkt.y + ege * f_dke.y + f_pmq.y + f_pak.y;
                ov.v[k] = __floats2bfloat162_rn(bt * f_dvt.x, bt * f_dvt.y);
            }
            dvo_v[((size_t)(b * T + t) * H_v + h) * 16 + lane_v] = ov;
        }
        bf16x8 oq, ok;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            oq.v[k] = __floats2bfloat162_rn(sq[2*k], sq[2*k+1]);
            ok.v[k] = __floats2bfloat162_rn(sk[2*k], sk[2*k+1]);
        }
        size_t oqk8 = ((size_t)(b * T + t) * H_qk + h_qk) * 16 + lane_v;
        dqo_v[oqk8] = oq;
        dko_v[oqk8] = ok;
    }
}

// Kernel 25e: Zero-barrier 128-bit bf16x8 warp-16 slim BWD dots (8 rows/CTA, 33% fewer reads, drops k_tilde!)
__global__ void gdn_v2_bwd_dots_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ dQ_dec, const __nv_bfloat16* __restrict__ q_c,
    const __nv_bfloat16* __restrict__ dk_tilde, const __nv_bfloat16* __restrict__ dK_end,
    const __nv_bfloat16* __restrict__ dv_tilde, const __nv_bfloat16* __restrict__ v_c,
    const __nv_bfloat16* __restrict__ k_c,
    const float* __restrict__ gamma_c, const float* __restrict__ beta_c,
    const uint8_t* __restrict__ reset_m,
    float* __restrict__ dg_qdec_out, float* __restrict__ dg_ktil_out,
    float* __restrict__ dg_kend_out, float* __restrict__ db_vec_out,
    int total_rows, int B, int T, int H_v, float scale
) {
    const int tid = threadIdx.x;
    const int row_l = tid >> 4, lane16 = tid & 15;
    const int row = blockIdx.x * 8 + row_l;
    float pq = 0.0f, pkc = 0.0f, pke = 0.0f, pv = 0.0f;
    unsigned rst_le = 0u, rst_gt = 0u;
    if (row < total_rows) {
        size_t idx8 = (size_t)row * 16 + lane16;
        bf16x8 v_dqd = reinterpret_cast<const bf16x8*>(dQ_dec)[idx8];
        bf16x8 v_qc  = reinterpret_cast<const bf16x8*>(q_c)[idx8];
        bf16x8 v_dkt = reinterpret_cast<const bf16x8*>(dk_tilde)[idx8];
        bf16x8 v_dke = reinterpret_cast<const bf16x8*>(dK_end)[idx8];
        bf16x8 v_dvt = reinterpret_cast<const bf16x8*>(dv_tilde)[idx8];
        bf16x8 v_vc  = reinterpret_cast<const bf16x8*>(v_c)[idx8];
        bf16x8 v_kc  = reinterpret_cast<const bf16x8*>(k_c)[idx8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 a = __bfloat1622float2(v_dqd.v[k]), b = __bfloat1622float2(v_qc.v[k]);
            float2 c = __bfloat1622float2(v_dkt.v[k]), d = __bfloat1622float2(v_dke.v[k]);
            float2 e = __bfloat1622float2(v_dvt.v[k]), f = __bfloat1622float2(v_vc.v[k]);
            float2 g = __bfloat1622float2(v_kc.v[k]);
            pq  += a.x * b.x + a.y * b.y;
            pkc += c.x * g.x + c.y * g.y;
            pke += d.x * g.x + d.y * g.y;
            pv  += e.x * f.x + e.y * f.y;
        }
        if (reset_m != nullptr) {
            const int chunk_idx = row >> 6;
            const int i_tok     = row & 63;
            const int BH        = B * H_v;
            const int c_blk     = chunk_idx / BH;
            const int b_idx     = (chunk_idx % BH) / H_v;
            const int base_t    = c_blk * C_CHUNK;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int r = (lane16 << 2) + k;
                int tr = base_t + r;
                if (tr < T && reset_m[(size_t)b_idx * T + tr] != 0) {
                    if (r <= i_tok) rst_le = 1u;
                    else            rst_gt = 1u;
                }
            }
        }
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        pq     += __shfl_down_sync(0xffffffffu, pq,  off);
        pkc    += __shfl_down_sync(0xffffffffu, pkc, off);
        pke    += __shfl_down_sync(0xffffffffu, pke, off);
        pv     += __shfl_down_sync(0xffffffffu, pv,  off);
        rst_le |= __shfl_down_sync(0xffffffffu, rst_le, off);
        rst_gt |= __shfl_down_sync(0xffffffffu, rst_gt, off);
    }
    if (lane16 == 0 && row < total_rows) {
        float gam = gamma_c[row], gam_end = gamma_c[(row & ~63) + 63];
        float eg  = rst_le ? 0.0f : __expf(gam);
        float ege = rst_gt ? 0.0f : __expf(gam_end - gam);
        float bt  = beta_c[row];
        dg_qdec_out[row] = (scale * eg) * pq;
        dg_ktil_out[row] = (bt * eg)    * pkc;
        dg_kend_out[row] = ege          * pke;
        db_vec_out[row]  = pv + eg * pkc;
    }
}

extern "C" {
DRAKEYR_API int drakeyr_v2_wy_prep(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    const float* g_in, const float* beta_in, const uint8_t* reset_m,
    float* q_c, float* k_c, float* v_c,
    float* k_tilde, float* v_tilde, float* q_dec, float* k_end,
    float* gamma_out, float* g_end_out, float* beta_c_out,
    int B, int T, int H_qk, int H_v, int D, int N_c, int tile_gqa, int is_bf16, void* stream
) {
    int grid = N_c * B * H_v;
    gdn_v2_wy_prep_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        q_ptr, k_ptr, v_ptr, g_in, beta_in, reset_m,
        q_c, k_c, v_c, k_tilde, v_tilde, q_dec, k_end,
        gamma_out, g_end_out, beta_c_out,
        B, T, H_qk, H_v, D, N_c, tile_gqa, is_bf16
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_tril_inv(
    const float* kk, const float* qk, const float* gamma_in, const float* beta_c, const uint8_t* reset_m,
    float* L_inv_out, float* M_out, int total_chunks, int B, int T, int H_v, float scale, void* stream
) {
    gdn_v2_tril_inv_kernel<<<total_chunks, C_CHUNK, 0, (cudaStream_t)stream>>>(
        kk, qk, gamma_in, beta_c, reset_m, L_inv_out, M_out, B, T, H_v, scale
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_unpack_fwd(
    const float* y_c, void* y_out, int B, int T, int H_v, int D, int N_c, int is_bf16, void* stream
) {
    gdn_v2_unpack_fwd_kernel<<<N_c * B * H_v, 128, 0, (cudaStream_t)stream>>>(
        y_c, y_out, B, T, H_v, D, N_c, is_bf16
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_pack_dy(
    const void* dy_in, float* dy_c, int B, int T, int H_v, int D, int N_c, int is_bf16, void* stream
) {
    gdn_v2_pack_dy_kernel<<<N_c * B * H_v, 128, 0, (cudaStream_t)stream>>>(
        dy_in, dy_c, B, T, H_v, D, N_c, is_bf16
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_bwd_reduce(
    const float* dA, const float* dM, const float* kk, const float* qk,
    const float* gamma_in, const float* beta_c, const uint8_t* reset_m,
    const float* dg_end_s, const float* dg_qdec, const float* dg_ktil, const float* dg_kend, const float* db_vec,
    float* PM_out, float* PA_out, float* dg_out, float* dbeta_out,
    int B, int T, int H_v, int N_c, float scale, void* stream
) {
    gdn_v2_bwd_reduce_kernel<<<N_c * B * H_v, C_CHUNK, 0, (cudaStream_t)stream>>>(
        dA, dM, kk, qk, gamma_in, beta_c, reset_m,
        dg_end_s, dg_qdec, dg_ktil, dg_kend, db_vec,
        PM_out, PA_out, dg_out, dbeta_out,
        B, T, H_v, N_c, scale
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_scatter_bwd(
    const float* dq_c, const float* dk_c, const float* dv_c,
    void* dq_out, void* dk_out, void* dv_out,
    int B, int T, int H_qk, int H_v, int D, int N_c, int tile_gqa, int is_bf16, void* stream
) {
    gdn_v2_scatter_bwd_kernel<<<N_c * B * H_qk, 128, 0, (cudaStream_t)stream>>>(
        dq_c, dk_c, dv_c, dq_out, dk_out, dv_out,
        B, T, H_qk, H_v, D, N_c, tile_gqa, is_bf16
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_norm_silu_gate_fwd(
    const void* y, const void* z, const float* w,
    void* out, float* rstd_out, int N, float eps, void* stream
) {
    int grid = (N < 1024) ? N : 1024;
    if (grid <= 0) return 0;
    gdn_v2_norm_silu_gate_fwd_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)y, (const __nv_bfloat16*)z, w, (__nv_bfloat16*)out, rstd_out, N, eps
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_norm_silu_gate_bwd(
    const void* y, const void* z, const float* w, const float* rstd_in, const void* dout,
    void* dy_out, void* dz_out, float* dw_out, int N, void* stream
) {
    int grid = (N < 1024) ? N : 1024;
    if (grid <= 0) return 0;
    gdn_v2_norm_silu_gate_bwd_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)y, (const __nv_bfloat16*)z, w, rstd_in, (const __nv_bfloat16*)dout,
        (__nv_bfloat16*)dy_out, (__nv_bfloat16*)dz_out, dw_out, N
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_online_ce_inplace_bf16(
    void* logits_bf16, const int64_t* targets, float* losses_out,
    int N, int V, float grad_scale, void* stream
) {
    if (N <= 0 || V <= 0) return 0;
    if ((V & 7) == 0 && (((uintptr_t)logits_bf16) & 15) == 0) {
        gdn_v2_online_ce_inplace_bf16_vec8_kernel<<<N, 256, 0, (cudaStream_t)stream>>>(
            (__nv_bfloat16*)logits_bf16, targets, losses_out, N, V, grad_scale
        );
    } else {
        gdn_v2_online_ce_inplace_bf16_kernel<<<N, 256, 0, (cudaStream_t)stream>>>(
            (__nv_bfloat16*)logits_bf16, targets, losses_out, N, V, grad_scale
        );
    }
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_rmsnorm_fwd(
    const void* x, const float* w, void* out, float* rstd_out,
    int N, int D, float eps, void* stream
) {
    if (N <= 0 || D <= 0) return 0;
    int grid = (N < 1024) ? N : 1024;
    gdn_v2_rmsnorm_fwd_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x, w, (__nv_bfloat16*)out, rstd_out, N, D, eps
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_rmsnorm_bwd(
    const void* x, const float* w, const float* rstd_in, const void* dout,
    void* dx_out, float* dw_out, int N, int D, void* stream
) {
    if (N <= 0 || D <= 0) return 0;
    int grid = (N < 512) ? N : 512;
    gdn_v2_rmsnorm_bwd_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x, w, rstd_in, (const __nv_bfloat16*)dout,
        (__nv_bfloat16*)dx_out, dw_out, N, D
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_swiglu_fwd(
    const void* gate, const void* up, void* out, int64_t N, void* stream
) {
    if (N <= 0) return 0;
    if ((N & 7) == 0 && ((((uintptr_t)gate | (uintptr_t)up | (uintptr_t)out) & 15) == 0)) {
        int64_t N8 = N >> 3;
        int64_t blocks = (N8 + 255) / 256;
        int grid = (int)(blocks < 4096 ? blocks : 4096);
        gdn_v2_swiglu_fwd_vec8_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)gate, (const __nv_bfloat16*)up, (__nv_bfloat16*)out, N8
        );
    } else {
        int64_t blocks = (N + 255) / 256;
        int grid = (int)(blocks < 4096 ? blocks : 4096);
        gdn_v2_swiglu_fwd_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)gate, (const __nv_bfloat16*)up, (__nv_bfloat16*)out, N
        );
    }
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_swiglu_bwd(
    const void* gate, const void* up, const void* dout,
    void* dgate, void* dup, int64_t N, void* stream
) {
    if (N <= 0) return 0;
    if ((N & 7) == 0 && ((((uintptr_t)gate | (uintptr_t)up | (uintptr_t)dout | (uintptr_t)dgate | (uintptr_t)dup) & 15) == 0)) {
        int64_t N8 = N >> 3;
        int64_t blocks = (N8 + 255) / 256;
        int grid = (int)(blocks < 4096 ? blocks : 4096);
        gdn_v2_swiglu_bwd_vec8_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)gate, (const __nv_bfloat16*)up, (const __nv_bfloat16*)dout,
            (__nv_bfloat16*)dgate, (__nv_bfloat16*)dup, N8
        );
    } else {
        int64_t blocks = (N + 255) / 256;
        int grid = (int)(blocks < 4096 ? blocks : 4096);
        gdn_v2_swiglu_bwd_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)gate, (const __nv_bfloat16*)up, (const __nv_bfloat16*)dout,
            (__nv_bfloat16*)dgate, (__nv_bfloat16*)dup, N
        );
    }
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_conv4_silu_l2norm_fwd(
    const void* qkv, const float* w, const uint8_t* reset_mask,
    void* q_out, void* k_out, void* v_out, float* rstd_out,
    int B, int T, int H_qk, int H_v, float eps, void* stream
) {
    if (B <= 0 || T <= 0) return 0;
    dim3 grid(B * T, 2 * H_qk + H_v);
    gdn_v2_conv4_silu_l2norm_fwd_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)qkv, w, reset_mask,
        (__nv_bfloat16*)q_out, (__nv_bfloat16*)k_out, (__nv_bfloat16*)v_out,
        rstd_out, B, T, H_qk, H_v, eps
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_conv4_silu_l2norm_bwd(
    const void* qkv, const float* w, const float* rstd_in, const uint8_t* reset_mask,
    const void* dq, const void* dk, const void* dv,
    float* du_scratch, void* dqkv_out, float* dw_out,
    int B, int T, int H_qk, int H_v, void* stream
) {
    if (B <= 0 || T <= 0) return 0;
    const int G_tot = 2 * H_qk + H_v;
    const int C = G_tot * 128;
    dim3 g1(B * T, G_tot);
    gdn_v2_conv4_silu_l2norm_bwd_du_kernel<<<g1, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)qkv, w, rstd_in, reset_mask,
        (const __nv_bfloat16*)dq, (const __nv_bfloat16*)dk, (const __nv_bfloat16*)dv,
        du_scratch, B, T, H_qk, H_v
    );
    dim3 g2((C + 127) / 128, B);
    gdn_v2_conv4_bwd_dx_dw_kernel<<<g2, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)qkv, w, du_scratch, reset_mask,
        (__nv_bfloat16*)dqkv_out, dw_out, B, T, C
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_quant_fp8_e4m3(
    const void* x_bf16, void* out_fp8, float* scale_out, int64_t N, void* stream
) {
    if (N <= 0) return 0;
    cudaMemsetAsync(scale_out, 0, sizeof(float), (cudaStream_t)stream);
    if ((N & 7) == 0 && (((uintptr_t)x_bf16) & 15) == 0 && (((uintptr_t)out_fp8) & 7) == 0) {
        int64_t N8 = N >> 3;
        int64_t blocks = (N8 + 255) / 256;
        int g_amax = (int)(blocks < 512 ? blocks : 512);
        int g_cast = (int)(blocks < 4096 ? blocks : 4096);
        gdn_v2_amax_bf16_vec8_kernel<<<g_amax, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)x_bf16, scale_out, N8
        );
        gdn_v2_cast_bf16_to_fp8_vec8_kernel<<<g_cast, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)x_bf16, scale_out, (uint8_t*)out_fp8, N8
        );
    } else {
        int64_t blocks = (N + 255) / 256;
        int g_amax = (int)(blocks < 512 ? blocks : 512);
        int g_cast = (int)(blocks < 4096 ? blocks : 4096);
        gdn_v2_amax_bf16_kernel<<<g_amax, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)x_bf16, scale_out, N
        );
        gdn_v2_cast_bf16_to_fp8_kernel<<<g_cast, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)x_bf16, scale_out, (uint8_t*)out_fp8, N
        );
    }
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_quant_fp8_dual_t(
    const void* x_bf16, void* out_row_fp8, void* out_t_fp8, float* scale_out,
    int M, int K, void* stream
) {
    int64_t N = (int64_t)M * (int64_t)K;
    if (N <= 0) return 0;
    cudaMemsetAsync(scale_out, 0, sizeof(float), (cudaStream_t)stream);
    if ((N & 7) == 0 && (((uintptr_t)x_bf16) & 15) == 0) {
        int64_t N8 = N >> 3;
        int64_t blocks = (N8 + 255) / 256;
        int g_amax = (int)(blocks < 512 ? blocks : 512);
        gdn_v2_amax_bf16_vec8_kernel<<<g_amax, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)x_bf16, scale_out, N8
        );
    } else {
        int64_t blocks = (N + 255) / 256;
        int g_amax = (int)(blocks < 512 ? blocks : 512);
        gdn_v2_amax_bf16_kernel<<<g_amax, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)x_bf16, scale_out, N
        );
    }
    dim3 grid((K + 31) / 32, (M + 31) / 32);
    dim3 block(32, 8);
    gdn_v2_quant_fp8_dual_t_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x_bf16, scale_out,
        (uint8_t*)out_row_fp8, (uint8_t*)out_t_fp8, M, K
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_quant_nvfp4(
    const void* x_bf16, void* out_fp4, void* out_scales_swiz, float* g_scale_out,
    int M, int K, uint32_t sr_seed, void* stream
) {
    int64_t N = (int64_t)M * (int64_t)K;
    if (N <= 0) return 0;
    cudaMemsetAsync(g_scale_out, 0, sizeof(float), (cudaStream_t)stream);
    int64_t N8 = N >> 3;
    int64_t blocks_a = (N8 + 255) / 256;
    int g_amax = (int)(blocks_a < 512 ? blocks_a : 512);
    gdn_v2_amax_nvfp4_vec8_kernel<<<g_amax, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x_bf16, g_scale_out, N8
    );
    int64_t total_blks = (int64_t)M * (int64_t)(K >> 4);
    int64_t blocks_q = (total_blks + 255) / 256;
    int g_q = (int)(blocks_q < 4096 ? blocks_q : 4096);
    gdn_v2_quant_nvfp4_kernel<<<g_q, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x_bf16, g_scale_out,
        (uint64_t*)out_fp4, (uint8_t*)out_scales_swiz,
        M, K, sr_seed
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_quant_nvfp4_t(
    const void* x_bf16, void* out_fp4_t, void* out_scales_t_swiz, float* g_scale_out,
    int M, int K, uint32_t sr_seed, void* stream
) {
    int64_t N = (int64_t)M * (int64_t)K;
    if (N <= 0) return 0;
    cudaMemsetAsync(g_scale_out, 0, sizeof(float), (cudaStream_t)stream);
    int64_t N8 = N >> 3;
    int64_t blocks_a = (N8 + 255) / 256;
    int g_amax = (int)(blocks_a < 512 ? blocks_a : 512);
    gdn_v2_amax_nvfp4_vec8_kernel<<<g_amax, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x_bf16, g_scale_out, N8
    );
    dim3 grid((K + 31) / 32, (M + 63) / 64);
    dim3 block(32, 4);
    gdn_v2_quant_nvfp4_t_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x_bf16, g_scale_out,
        (uint64_t*)out_fp4_t, (uint8_t*)out_scales_t_swiz,
        M, K, sr_seed
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_trig_cone_sparse_attn(
    const void* q_rot, const void* k_pre, const void* v_cache,
    const void* cos_tok, const void* sin_tok, const uint8_t* blk_mask, void* out,
    int B, int H, int H_kv, int T_k, int blk_size, int N_blk, void* stream
) {
    if (B <= 0 || H <= 0 || T_k <= 0) return 0;
    dim3 grid(B, H);
    gdn_v2_trig_cone_sparse_attn_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)q_rot, (const __nv_bfloat16*)k_pre, (const __nv_bfloat16*)v_cache,
        (const __nv_bfloat16*)cos_tok, (const __nv_bfloat16*)sin_tok, blk_mask, (__nv_bfloat16*)out,
        B, H, H_kv, T_k, blk_size, N_blk
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_adamw_bf16_state(
    void* w_bf16, float* w_master, const void* grad_bf16, void* m_bf16, void* v_bf16,
    int64_t N, float lr, float wd, float beta1, float beta2,
    float inv_bc1, float inv_bc2, float eps, float grad_scale, uint32_t sr_seed, void* stream
) {
    if (N <= 0) return 0;
    int64_t blocks = (N + 255) / 256;
    int grid = (int)(blocks < 4096 ? blocks : 4096);
    gdn_v2_adamw_bf16_state_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)w_bf16, w_master, (const __nv_bfloat16*)grad_bf16,
        (__nv_bfloat16*)m_bf16, (__nv_bfloat16*)v_bf16,
        N, lr, wd, beta1, beta2, inv_bc1, inv_bc2, eps, grad_scale, sr_seed
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_adamw_bitsplit_8bit(
    void* w_bf16, int16_t* w_res, const void* grad_bf16,
    int8_t* m_q8, uint8_t* v_q8, float* m_scale, float* v_scale,
    int64_t N, float lr, float wd, float beta1, float beta2,
    float inv_bc1, float inv_bc2, float eps, float grad_scale, void* stream
) {
    if (N <= 0) return 0;
    int64_t blocks = (N + 255) >> 8;
    int grid = (int)(blocks < 4096 ? blocks : 4096);
    gdn_v2_adamw_bitsplit_8bit_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)w_bf16, w_res, (const __nv_bfloat16*)grad_bf16,
        m_q8, v_q8, m_scale, v_scale,
        N, lr, wd, beta1, beta2, inv_bc1, inv_bc2, eps, grad_scale
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_region_sparse_ffn_fwd(
    const void* x, const void* w_gate, const void* w_up, const void* w_down_t,
    const int32_t* sel_regions, float* out_f32, int K, int R, void* stream
) {
    if (K <= 0 || R <= 0 || R > 64) return 0;
    cudaMemsetAsync(out_f32, 0, 2048 * sizeof(float), (cudaStream_t)stream);
    gdn_v2_region_sparse_ffn_b1_kernel<<<K, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)w_gate, (const __nv_bfloat16*)w_up,
        (const __nv_bfloat16*)w_down_t, sel_regions, out_f32, R
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_region_sparse_ffn_b6_fwd(
    const void* x6, const void* w_gate, const void* w_up, const void* w_down,
    const int32_t* sel_regions, float* act6_scratch, void* out6_bf16,
    int K, int R, int M, void* stream
) {
    if (K <= 0 || R <= 0) return 0;
    int g_up = (K * R + 7) / 8;
    gdn_v2_rs_ffn_b6_gate_up_kernel<<<g_up, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x6, (const __nv_bfloat16*)w_gate, (const __nv_bfloat16*)w_up,
        sel_regions, act6_scratch, K, R
    );
    gdn_v2_rs_ffn_b6_down_kernel<<<256, 256, 0, (cudaStream_t)stream>>>(
        act6_scratch, (const __nv_bfloat16*)w_down, sel_regions, (__nv_bfloat16*)out6_bf16, K, R, M
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_wy_prep_bf16(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    const float* g_in, const float* beta_in, const uint8_t* reset_m,
    void* q_c, void* k_c, void* v_c,
    void* k_tilde, void* v_tilde, void* q_dec, void* k_end,
    float* gamma_out, float* g_end_out, float* beta_c_out,
    int B, int T, int H_qk, int H_v, int D, int N_c, int tile_gqa, void* stream
) {
    if (D == 128 && ((((uintptr_t)q_ptr | (uintptr_t)k_ptr | (uintptr_t)v_ptr | (uintptr_t)q_c) & 15) == 0)) {
        gdn_v2_wy_prep_bf16_vec8_kernel<<<N_c * B * H_v, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)q_ptr, (const __nv_bfloat16*)k_ptr, (const __nv_bfloat16*)v_ptr,
            g_in, beta_in, reset_m,
            (__nv_bfloat16*)q_c, (__nv_bfloat16*)k_c, (__nv_bfloat16*)v_c,
            (__nv_bfloat16*)k_tilde, (__nv_bfloat16*)v_tilde, (__nv_bfloat16*)q_dec, (__nv_bfloat16*)k_end,
            gamma_out, g_end_out, beta_c_out,
            B, T, H_qk, H_v, N_c, tile_gqa
        );
    } else {
        gdn_v2_wy_prep_bf16_kernel<<<N_c * B * H_v, 128, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)q_ptr, (const __nv_bfloat16*)k_ptr, (const __nv_bfloat16*)v_ptr,
            g_in, beta_in, reset_m,
            (__nv_bfloat16*)q_c, (__nv_bfloat16*)k_c, (__nv_bfloat16*)v_c,
            (__nv_bfloat16*)k_tilde, (__nv_bfloat16*)v_tilde, (__nv_bfloat16*)q_dec, (__nv_bfloat16*)k_end,
            gamma_out, g_end_out, beta_c_out,
            B, T, H_qk, H_v, D, N_c, tile_gqa
        );
    }
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_tril_inv_bf16(
    const void* kk, const void* qk, const float* gamma_in, const float* beta_c, const uint8_t* reset_m,
    void* L_inv_out, void* M_out, int total_chunks, int B, int T, int H_v, float scale, void* stream
) {
    gdn_v2_tril_inv_bf16_kernel<<<total_chunks, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)kk, (const __nv_bfloat16*)qk, gamma_in, beta_c, reset_m,
        (__nv_bfloat16*)L_inv_out, (__nv_bfloat16*)M_out, B, T, H_v, scale
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_unpack_fwd_bf16(
    const void* y_c, void* y_out, int B, int T, int H_v, int D, int N_c, void* stream
) {
    if (D == 128) {
        gdn_v2_unpack_fwd_bf16_vec8_kernel<<<N_c * B * H_v, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)y_c, (__nv_bfloat16*)y_out, B, T, H_v, N_c
        );
    } else {
        gdn_v2_unpack_fwd_bf16_kernel<<<N_c * B * H_v, 128, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)y_c, (__nv_bfloat16*)y_out, B, T, H_v, D, N_c
        );
    }
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_pack_dy_bf16(
    const void* dy_in, void* dy_c, int B, int T, int H_v, int D, int N_c, void* stream
) {
    if (D == 128) {
        gdn_v2_pack_dy_bf16_vec8_kernel<<<N_c * B * H_v, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)dy_in, (__nv_bfloat16*)dy_c, B, T, H_v, N_c
        );
    } else {
        gdn_v2_pack_dy_bf16_kernel<<<N_c * B * H_v, 128, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)dy_in, (__nv_bfloat16*)dy_c, B, T, H_v, D, N_c
        );
    }
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_bwd_reduce_bf16(
    const void* dA, const void* dM, const void* kk, const void* qk,
    const float* gamma_in, const float* beta_c, const uint8_t* reset_m,
    const float* dg_end_s, const float* dg_qdec, const float* dg_ktil, const float* dg_kend, const float* db_vec,
    void* PM_out, void* PA_out, float* dg_out, float* dbeta_out,
    int B, int T, int H_v, int N_c, float scale, void* stream
) {
    gdn_v2_bwd_reduce_bf16_kernel<<<N_c * B * H_v, C_CHUNK, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)dA, (const __nv_bfloat16*)dM, (const __nv_bfloat16*)kk, (const __nv_bfloat16*)qk,
        gamma_in, beta_c, reset_m,
        dg_end_s, dg_qdec, dg_ktil, dg_kend, db_vec,
        (__nv_bfloat16*)PM_out, (__nv_bfloat16*)PA_out, dg_out, dbeta_out,
        B, T, H_v, N_c, scale
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_scatter_bwd_bf16(
    const void* dq_c, const void* dk_c, const void* dv_c,
    void* dq_out, void* dk_out, void* dv_out,
    int B, int T, int H_qk, int H_v, int D, int N_c, int tile_gqa, void* stream
) {
    gdn_v2_scatter_bwd_bf16_kernel<<<N_c * B * H_qk, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)dq_c, (const __nv_bfloat16*)dk_c, (const __nv_bfloat16*)dv_c,
        (__nv_bfloat16*)dq_out, (__nv_bfloat16*)dk_out, (__nv_bfloat16*)dv_out,
        B, T, H_qk, H_v, D, N_c, tile_gqa
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_rot3_bf16(
    const void* in3, void* out3,
    float r00, float r01, float r02,
    float r10, float r11, float r12,
    float r20, float r21, float r22,
    int64_t M, void* stream
) {
    if (M <= 0) return 0;
    if ((M & 7) == 0) {
        int64_t M8 = M >> 3;
        int64_t blks = (M8 + 255) / 256;
        int grid = (int)(blks < 4096 ? blks : 4096);
        gdn_v2_rot3_bf16_vec8_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)in3, (__nv_bfloat16*)out3,
            r00, r01, r02, r10, r11, r12, r20, r21, r22, M8
        );
    } else {
        int64_t blks = (M + 255) / 256;
        int grid = (int)(blks < 4096 ? blks : 4096);
        gdn_v2_rot3_bf16_scalar_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)in3, (__nv_bfloat16*)out3,
            r00, r01, r02, r10, r11, r12, r20, r21, r22, M
        );
    }
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_partial_rope_bf16(
    const void* x, const float* cos_t, const float* sin_t, void* out,
    int B, int T, int H, int inv, int cos_batched, void* stream
) {
    int grid = B * T * H;
    if (grid <= 0) return 0;
    gdn_v2_partial_rope_bf16_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x, cos_t, sin_t, (__nv_bfloat16*)out, T, H, inv, cos_batched
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_bwd_dots_bf16(
    const void* dQ_dec, const void* q_dec,
    const void* dk_tilde, const void* k_tilde,
    const void* dK_end, const void* k_end,
    const void* dv_tilde, const void* v_c, const void* k_c,
    const float* gamma_c, const uint8_t* reset_m,
    float* dg_qdec_out, float* dg_ktil_out, float* dg_kend_out, float* db_vec_out,
    int total_rows, int B, int T, int H_v, int D, void* stream
) {
    if (total_rows <= 0) return 0;
    gdn_v2_bwd_dots_bf16_kernel<<<total_rows, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)dQ_dec, (const __nv_bfloat16*)q_dec,
        (const __nv_bfloat16*)dk_tilde, (const __nv_bfloat16*)k_tilde,
        (const __nv_bfloat16*)dK_end, (const __nv_bfloat16*)k_end,
        (const __nv_bfloat16*)dv_tilde, (const __nv_bfloat16*)v_c, (const __nv_bfloat16*)k_c,
        gamma_c, reset_m, dg_qdec_out, dg_ktil_out, dg_kend_out, db_vec_out, B, T, H_v, D
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_scatter_bwd_fused_bf16(
    const void* dQ_dec, const void* pm_k,
    const void* dk_tilde, const void* dK_end,
    const void* pmt_q, const void* pa_k, const void* dv_tilde,
    const float* gamma_c, const float* beta_c, const uint8_t* reset_m,
    void* dq_out, void* dk_out, void* dv_out,
    int B, int T, int H_qk, int H_v, int D, int N_c, int tile_gqa, float scale, void* stream
) {
    if (D == 128 && (H_v / H_qk) <= 8) {
        gdn_v2_scatter_bwd_fused_bf16_vec8_kernel<<<N_c * B * H_qk, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)dQ_dec, (const __nv_bfloat16*)pm_k,
            (const __nv_bfloat16*)dk_tilde, (const __nv_bfloat16*)dK_end,
            (const __nv_bfloat16*)pmt_q, (const __nv_bfloat16*)pa_k, (const __nv_bfloat16*)dv_tilde,
            gamma_c, beta_c, reset_m,
            (__nv_bfloat16*)dq_out, (__nv_bfloat16*)dk_out, (__nv_bfloat16*)dv_out,
            B, T, H_qk, H_v, tile_gqa, scale
        );
    } else {
        gdn_v2_scatter_bwd_fused_bf16_kernel<<<N_c * B * H_qk, 128, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)dQ_dec, (const __nv_bfloat16*)pm_k,
            (const __nv_bfloat16*)dk_tilde, (const __nv_bfloat16*)dK_end,
            (const __nv_bfloat16*)pmt_q, (const __nv_bfloat16*)pa_k, (const __nv_bfloat16*)dv_tilde,
            gamma_c, beta_c, reset_m,
            (__nv_bfloat16*)dq_out, (__nv_bfloat16*)dk_out, (__nv_bfloat16*)dv_out,
            B, T, H_qk, H_v, D, tile_gqa, scale
        );
    }
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_online_topk_kd_inplace_bf16(
    void* logits_bf16, const int64_t* g_ids, const int64_t* t_ids, const float* t_lps,
    int N, int V, float ce_scale, float kl_scale, float inv_tau, float eos_weight,
    int64_t eos_id, int64_t stop1, int64_t stop2, void* stream
) {
    if (N <= 0 || V <= 0) return 0;
    gdn_v2_online_topk_kd_inplace_bf16_vec8_kernel<<<N, 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)logits_bf16, g_ids, t_ids, t_lps,
        N, V, ce_scale, kl_scale, inv_tau, eos_weight, eos_id, stop1, stop2
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_online_topk_tail_kd_inplace_bf16(
    void* logits_bf16, const int64_t* g_ids, const int64_t* t_ids, const float* t_lps,
    int N, int V, float ce_scale, float kl_scale, float rev_kl_frac, float eos_weight,
    int64_t eos_id, int64_t stop1, int64_t stop2, void* stream
) {
    if (N <= 0 || V <= 0) return 0;
    gdn_v2_online_topk_tail_kd_inplace_bf16_vec8_kernel<<<N, 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)logits_bf16, g_ids, t_ids, t_lps,
        N, V, ce_scale, kl_scale, rev_kl_frac, eos_weight, eos_id, stop1, stop2
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_gdn_interchunk_fwd_bf16(
    const void* W0, const void* U0, const void* M, const void* q_dec, const void* k_end,
    const float* g_end, const void* s_init,
    void* Y_c, void* U_eff_out, void* S_ckpts_out, void* S_final_out,
    int N_c, int BH, void* stream
) {
    if (N_c <= 0 || BH <= 0) return 0;
    dim3 grid(2, BH);
    gdn_v2_interchunk_fwd_wmma_bf16_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)W0, (const __nv_bfloat16*)U0, (const __nv_bfloat16*)M,
        (const __nv_bfloat16*)q_dec, (const __nv_bfloat16*)k_end, g_end, (const __nv_bfloat16*)s_init,
        (__nv_bfloat16*)Y_c, (__nv_bfloat16*)U_eff_out, (__nv_bfloat16*)S_ckpts_out, (__nv_bfloat16*)S_final_out,
        N_c, BH
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_gdn_interchunk_bwd_bf16(
    const void* W0, const void* k_end, const void* S_ckpts, const void* M_T_dY, const void* qT_dY,
    const float* g_end, const void* ds_final,
    void* dU0_out, void* dS_all_out, float* dg_end_out, void* ds_init_out,
    int N_c, int BH, void* stream
) {
    if (N_c <= 0 || BH <= 0) return 0;
    cudaMemsetAsync(dg_end_out, 0, (size_t)N_c * (size_t)BH * sizeof(float), (cudaStream_t)stream);
    dim3 grid(2, BH);
    gdn_v2_interchunk_bwd_wmma_bf16_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)W0, (const __nv_bfloat16*)k_end, (const __nv_bfloat16*)S_ckpts,
        (const __nv_bfloat16*)M_T_dY, (const __nv_bfloat16*)qT_dY, g_end, (const __nv_bfloat16*)ds_final,
        (__nv_bfloat16*)dU0_out, (__nv_bfloat16*)dS_all_out, dg_end_out, (__nv_bfloat16*)ds_init_out,
        N_c, BH
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_bwd_reduce_coalesced_bf16(
    const void* dA, const void* dM, const void* kk, const void* qk,
    const float* gamma_in, const float* beta_c, const uint8_t* reset_m,
    const float* dg_end_s, const float* dg_qdec, const float* dg_ktil, const float* dg_kend, const float* db_vec,
    void* PM_out, void* PA_sym_out, float* dg_out, float* dbeta_out,
    int B, int T, int H_v, int N_c, float scale, void* stream
) {
    gdn_v2_bwd_reduce_coalesced_bf16_kernel<<<N_c * B * H_v, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)dA, (const __nv_bfloat16*)dM, (const __nv_bfloat16*)kk, (const __nv_bfloat16*)qk,
        gamma_in, beta_c, reset_m,
        dg_end_s, dg_qdec, dg_ktil, dg_kend, db_vec,
        (__nv_bfloat16*)PM_out, (__nv_bfloat16*)PA_sym_out, dg_out, dbeta_out,
        B, T, H_v, N_c, scale
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_bwd_dots_slim_bf16(
    const void* dQ_dec, const void* q_c,
    const void* dk_tilde, const void* dK_end,
    const void* dv_tilde, const void* v_c, const void* k_c,
    const float* gamma_c, const float* beta_c, const uint8_t* reset_m,
    float* dg_qdec_out, float* dg_ktil_out, float* dg_kend_out, float* db_vec_out,
    int total_rows, int B, int T, int H_v, float scale, void* stream
) {
    if (total_rows <= 0) return 0;
    int grid = (total_rows + 7) / 8;
    gdn_v2_bwd_dots_bf16_vec8_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)dQ_dec, (const __nv_bfloat16*)q_c,
        (const __nv_bfloat16*)dk_tilde, (const __nv_bfloat16*)dK_end,
        (const __nv_bfloat16*)dv_tilde, (const __nv_bfloat16*)v_c, (const __nv_bfloat16*)k_c,
        gamma_c, beta_c, reset_m, dg_qdec_out, dg_ktil_out, dg_kend_out, db_vec_out,
        total_rows, B, T, H_v, scale
    );
    return (int)cudaGetLastError();
}

// =========================================================================
// Fused sm_120 Per-Head Symmetric INT8 GQA KV-Cache Write + Decode (D_h=128)
// - Cuts KV-cache VRAM & HBM read bandwidth by 1.94x (132 B vs 256 B/head-tok)
// - Native compatibility with Pass-1 Causal (mode=0), Pass-2 Block-4 (mode=2),
//   and in-kernel Fast-Switch Auto-Router (d_route pointer)!
// =========================================================================
__global__ void gqa128_kv_write_i8_bf16_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    int8_t* __restrict__ K_i8,
    int8_t* __restrict__ V_i8,
    float* __restrict__ K_scale,
    float* __restrict__ V_scale,
    int pos0, int qlen, int Hkv
) {
    int qi = blockIdx.x, hkv = blockIdx.y, tid = threadIdx.x;
    if (qi >= qlen || hkv >= Hkv || tid >= 128) return;
    size_t src_off = ((size_t)qi * Hkv + hkv) * 128 + tid;
    size_t dst_h = (size_t)(pos0 + qi) * Hkv + hkv;
    float kv = __bfloat162float(K_in[src_off]);
    float vv = __bfloat162float(V_in[src_off]);
    float ak = fabsf(kv), av = fabsf(vv);
    __shared__ float sk[4], sv[4];
    for (int off = 16; off > 0; off >>= 1) {
        ak = fmaxf(ak, __shfl_down_sync(0xffffffffu, ak, off));
        av = fmaxf(av, __shfl_down_sync(0xffffffffu, av, off));
    }
    if ((tid & 31) == 0) { sk[tid >> 5] = ak; sv[tid >> 5] = av; }
    __syncthreads();
    float kmax = fmaxf(fmaxf(sk[0], sk[1]), fmaxf(sk[2], sk[3]));
    float vmax = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3]));
    __syncthreads();
    float ks = fmaxf(kmax * (1.0f / 127.0f), 1e-8f);
    float vs = fmaxf(vmax * (1.0f / 127.0f), 1e-8f);
    if (tid == 0) { K_scale[dst_h] = ks; V_scale[dst_h] = vs; }
    float qk = fminf(127.0f, fmaxf(-127.0f, rintf(kv / ks)));
    float qv = fminf(127.0f, fmaxf(-127.0f, rintf(vv / vs)));
    K_i8[dst_h * 128 + tid] = (int8_t)qk;
    V_i8[dst_h * 128 + tid] = (int8_t)qv;
}

__global__ void gqa128_kv_decode_i8_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const int8_t* __restrict__ K_i8,
    const int8_t* __restrict__ V_i8,
    const float* __restrict__ K_scale,
    const float* __restrict__ V_scale,
    __nv_bfloat16* __restrict__ O,
    int pos0, int qlen, int Hq, int Hkv, int fixed_mode, const int* __restrict__ d_route
) {
    const int mode = (d_route != nullptr) ? d_route[0] : fixed_mode;
    const int qi = blockIdx.x, hq = blockIdx.y, tid = threadIdx.x;
    if (qi >= qlen || hq >= Hq || tid >= 128) return;
    const int hkv = hq / (Hq / Hkv);
    const float attn_scale = rsqrtf(128.0f);
    const float qv = __bfloat162float(Q[((size_t)qi * Hq + hq) * 128 + tid]);
    const int k_hi = (mode == 2) ? (pos0 + qlen) : (pos0 + qi + 1);

    __shared__ float ws[4];
    float m = -1e30f, l = 0.0f, acc = 0.0f;
    for (int k = 0; k < k_hi; ++k) {
        size_t h_idx = (size_t)k * Hkv + hkv;
        float ks = K_scale[h_idx];
        float dot = qv * ((float)K_i8[h_idx * 128 + tid] * ks);
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        if ((tid & 31) == 0) ws[tid >> 5] = dot;
        __syncthreads();
        float s = (ws[0] + ws[1] + ws[2] + ws[3]) * attn_scale;
        float nm = fmaxf(m, s);
        float alpha = __expf(m - nm);
        float p = __expf(s - nm);
        float vs = V_scale[h_idx];
        acc = acc * alpha + p * ((float)V_i8[h_idx * 128 + tid] * vs);
        l = l * alpha + p;
        m = nm;
        __syncthreads();
    }
    O[((size_t)qi * Hq + hq) * 128 + tid] = __float2bfloat16(acc / fmaxf(l, 1e-20f));
}

DRAKEYR_API int drakeyr_v2_kv_write_i8_bf16(
    const void* K_in, const void* V_in,
    int8_t* K_i8, int8_t* V_i8,
    float* K_scale, float* V_scale,
    int pos0, int qlen, int Hkv, void* stream
) {
    if (qlen <= 0 || Hkv <= 0) return 0;
    dim3 g(qlen, Hkv, 1);
    gqa128_kv_write_i8_bf16_kernel<<<g, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)K_in, (const __nv_bfloat16*)V_in,
        K_i8, V_i8, K_scale, V_scale, pos0, qlen, Hkv
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_v2_gqa128_kv_decode_i8_bf16(
    const void* Q,
    const int8_t* K_i8, const int8_t* V_i8,
    const float* K_scale, const float* V_scale,
    void* O,
    int pos0, int qlen, int Hq, int Hkv, int fixed_mode, const int* d_route, void* stream
) {
    if (qlen <= 0 || Hq <= 0 || Hkv <= 0) return 0;
    dim3 g(qlen, Hq, 1);
    gqa128_kv_decode_i8_bf16_kernel<<<g, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)Q, K_i8, V_i8, K_scale, V_scale,
        (__nv_bfloat16*)O, pos0, qlen, Hq, Hkv, fixed_mode, d_route
    );
    return (int)cudaGetLastError();
}
}
