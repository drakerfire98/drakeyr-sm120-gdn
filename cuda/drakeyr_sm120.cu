#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

#ifdef _WIN32
  #define DRAKEYR_API __declspec(dllexport)
#else
  #define DRAKEYR_API __attribute__((visibility("default")))
#endif

static constexpr int D_HEAD = 128;
static constexpr int S_STRIDE = 129; // +1 bank-conflict-free padding
static constexpr int CKPT_STEP = 16;

__device__ __forceinline__ float block_sum_128(float* s_red, int tid) {
    for (int offset = 64; offset > 0; offset >>= 1) {
        if (tid < offset) s_red[tid] += s_red[tid + offset];
        __syncthreads();
    }
    return s_red[0];
}

__global__ void gdn_fwd_sm120_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ y_out,
    float* __restrict__ r_out,
    float* __restrict__ delta_out,
    float* __restrict__ s_ckpt,
    int B, int T, int H, int n_ckpt, int save_ckpt
) {
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int h = bh % H;
    const int d = threadIdx.x; // 0..127
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    float s[D_HEAD];
    #pragma unroll
    for (int i = 0; i < D_HEAD; ++i) s[i] = 0.0f;

    __shared__ float sq[D_HEAD];
    __shared__ float sk[D_HEAD];
    __shared__ float sv[D_HEAD];

    for (int t = 0; t < T; ++t) {
        if (save_ckpt && (t % CKPT_STEP == 0)) {
            int c = t / CKPT_STEP;
            size_t ck_base = ((size_t)(bh * n_ckpt + c) * D_HEAD) * D_HEAD;
            for (int i = 0; i < D_HEAD; ++i) {
                s_ckpt[ck_base + (size_t)i * D_HEAD + d] = s[i];
            }
        }
        size_t base_s = (size_t)(b * T + t) * H + h;
        size_t base_v = base_s * D_HEAD;

        sq[d] = q[base_v + d] * scale;
        sk[d] = k[base_v + d];
        sv[d] = v[base_v + d];
        __syncthreads();

        float dec = expf(g[base_s]);
        float bt  = beta[base_s];

        float kv_mem = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < D_HEAD; ++i) {
            float si = s[i] * dec;
            s[i] = si;
            kv_mem = fmaf(si, sk[i], kv_mem);
        }
        float r_d = sv[d] - kv_mem;
        float delta_d = r_d * bt;
        if (save_ckpt) {
            r_out[base_v + d] = r_d;
            delta_out[base_v + d] = delta_d;
        }
        float y_d = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < D_HEAD; ++i) {
            float si = fmaf(sk[i], delta_d, s[i]);
            s[i] = si;
            y_d = fmaf(si, sq[i], y_d);
        }
        y_out[base_v + d] = y_d;
        __syncthreads();
    }
}

__global__ void gdn_bwd_sm120_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ r_in,
    const float* __restrict__ delta_in,
    const float* __restrict__ s_ckpt,
    const float* __restrict__ dy,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    float* __restrict__ dg,
    float* __restrict__ dbeta,
    int B, int T, int H, int n_ckpt
) {
    extern __shared__ float smem[];
    float* S     = smem;
    float* sq    = S + D_HEAD * S_STRIDE;
    float* sk    = sq + D_HEAD;
    float* s_del = sk + D_HEAD;
    float* s_dy  = s_del + D_HEAD;
    float* s_dm  = s_dy + D_HEAD;
    float* s_red = s_dm + D_HEAD;
    float* wsum  = s_red + D_HEAD;

    const int bh = blockIdx.x;
    const int b = bh / H;
    const int h = bh % H;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float scale = 0.08838834764831845f;

    float ds[D_HEAD];
    #pragma unroll
    for (int i = 0; i < D_HEAD; ++i) ds[i] = 0.0f;

    for (int c = n_ckpt - 1; c >= 0; --c) {
        int t_start = c * CKPT_STEP;
        int t_end = (t_start + CKPT_STEP < T) ? (t_start + CKPT_STEP) : T;
        size_t ck_base = ((size_t)(bh * n_ckpt + c) * D_HEAD) * D_HEAD;

        float prod_dec = 1.0f;
        for (int t = t_start; t < t_end; ++t) {
            prod_dec *= expf(g[(size_t)(b * T + t) * H + h]);
        }
        bool safe_rev = (prod_dec >= 0.05f);
        if (safe_rev) {
            for (int i = 0; i < D_HEAD; ++i) S[i * S_STRIDE + tid] = s_ckpt[ck_base + (size_t)i * D_HEAD + tid];
            __syncthreads();
            for (int t = t_start; t < t_end; ++t) {
                size_t base_s = (size_t)(b * T + t) * H + h;
                size_t base_v = base_s * D_HEAD;
                sk[tid] = k[base_v + tid];
                s_del[tid] = delta_in[base_v + tid];
                __syncthreads();
                float dec = expf(g[base_s]);
                float del_j = s_del[tid];
                for (int i = 0; i < D_HEAD; ++i) {
                    S[i * S_STRIDE + tid] = fmaf(sk[i], del_j, S[i * S_STRIDE + tid] * dec);
                }
                __syncthreads();
            }
        }

        for (int t = t_end - 1; t >= t_start; --t) {
            if (!safe_rev) {
                for (int i = 0; i < D_HEAD; ++i) S[i * S_STRIDE + tid] = s_ckpt[ck_base + (size_t)i * D_HEAD + tid];
                __syncthreads();
                for (int tt = t_start; tt <= t; ++tt) {
                    size_t bs2 = (size_t)(b * T + tt) * H + h;
                    size_t bv2 = bs2 * D_HEAD;
                    sk[tid] = k[bv2 + tid];
                    s_del[tid] = delta_in[bv2 + tid];
                    __syncthreads();
                    float dec2 = expf(g[bs2]);
                    float del2 = s_del[tid];
                    for (int i = 0; i < D_HEAD; ++i) {
                        S[i * S_STRIDE + tid] = fmaf(sk[i], del2, S[i * S_STRIDE + tid] * dec2);
                    }
                    __syncthreads();
                }
            }

            size_t base_s = (size_t)(b * T + t) * H + h;
            size_t base_v = base_s * D_HEAD;
            sq[tid]    = q[base_v + tid] * scale;
            sk[tid]    = k[base_v + tid];
            s_del[tid] = delta_in[base_v + tid];
            s_dy[tid]  = dy[base_v + tid];
            __syncthreads();

            float dec = expf(g[base_s]);
            float bt  = beta[base_s];

            // 1. dq[i] = scale * sum_j S_t[i, j] * dy[j]
            float acc_q = 0.0f;
            #pragma unroll 8
            for (int j = 0; j < D_HEAD; ++j) acc_q = fmaf(S[tid * S_STRIDE + j], s_dy[j], acc_q);
            dq[base_v + tid] = acc_q * scale;

            // 2. ds[i] += sq[i] * dy_j (register-local!)
            float dy_j = s_dy[tid];
            #pragma unroll 8
            for (int i = 0; i < D_HEAD; ++i) ds[i] = fmaf(sq[i], dy_j, ds[i]);

            // 3. d_delta[j] (register-local) & dk_1[i] (lock-free warp shuffle)
            float d_del_j = 0.0f;
            float del_j = s_del[tid];
            #pragma unroll 8
            for (int i = 0; i < D_HEAD; ++i) {
                d_del_j = fmaf(ds[i], sk[i], d_del_j);
                float p = ds[i] * del_j;
                p += __shfl_down_sync(0xffffffffu, p, 16);
                p += __shfl_down_sync(0xffffffffu, p, 8);
                p += __shfl_down_sync(0xffffffffu, p, 4);
                p += __shfl_down_sync(0xffffffffu, p, 2);
                p += __shfl_down_sync(0xffffffffu, p, 1);
                if (lane == 0) wsum[wid * D_HEAD + i] = p;
            }
            s_red[tid] = d_del_j * r_in[base_v + tid];
            float dv_j = bt * d_del_j;
            dv[base_v + tid] = dv_j;
            s_dm[tid] = -dv_j;
            __syncthreads();
            float dk_1_i = wsum[tid] + wsum[D_HEAD + tid] + wsum[2 * D_HEAD + tid] + wsum[3 * D_HEAD + tid];
            float db = block_sum_128(s_red, tid);
            if (tid == 0) dbeta[base_s] = db;

            // 4. S <- S_t^- = S_t - k_t * delta_t^T
            #pragma unroll 8
            for (int i = 0; i < D_HEAD; ++i) S[i * S_STRIDE + tid] = fmaf(-sk[i], del_j, S[i * S_STRIDE + tid]);
            __syncthreads();

            // 5. dk_2[i] = sum_j S_t^-[i, j] * dm[j]
            float dk_2_i = 0.0f;
            #pragma unroll 8
            for (int j = 0; j < D_HEAD; ++j) dk_2_i = fmaf(S[tid * S_STRIDE + j], s_dm[j], dk_2_i);
            dk[base_v + tid] = dk_1_i + dk_2_i;
            __syncthreads();

            // 6. ds_minus += k * dm^T, dg = sum(ds_minus * S_t^-), propagate ds & S
            float dm_j = s_dm[tid];
            float dg_col = 0.0f;
            float inv_dec = safe_rev ? (1.0f / dec) : 1.0f;
            #pragma unroll 8
            for (int i = 0; i < D_HEAD; ++i) {
                float dsm = fmaf(sk[i], dm_j, ds[i]);
                float sm  = S[i * S_STRIDE + tid];
                dg_col = fmaf(dsm, sm, dg_col);
                ds[i] = dsm * dec;
                if (safe_rev) S[i * S_STRIDE + tid] = sm * inv_dec;
            }
            s_red[tid] = dg_col;
            __syncthreads();
            float dg_val = block_sum_128(s_red, tid);
            if (tid == 0) dg[base_s] = dg_val;
            __syncthreads();
        }
    }
}

__global__ void ulp_mask_bf16_kernel(
    const uint16_t* __restrict__ w0_bf16,
    float* __restrict__ dw,
    float ulp_thresh,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint16_t bits = w0_bf16[idx];
    uint16_t exp_bits = (bits >> 7) & 0xFF;
    if ((bits & 0x8000u) && ((bits & 0x007Fu) == 0) && exp_bits > 1) exp_bits -= 1;
    float ulp = (exp_bits > 7) ? __int_as_float(((int)exp_bits - 7) << 23) : 1e-7f;
    if (ulp < 1e-7f) ulp = 1e-7f;
    float v = dw[idx];
    if (fabsf(v) < ulp_thresh * ulp) dw[idx] = 0.0f;
}

extern "C" {
DRAKEYR_API int drakeyr_gdn_fwd_f32(
    const float* q, const float* k, const float* v, const float* g, const float* beta,
    float* y_out, float* r_out, float* delta_out, float* s_ckpt,
    int B, int T, int H, int save_ckpt, void* stream
) {
    int n_ckpt = (T + CKPT_STEP - 1) / CKPT_STEP;
    gdn_fwd_sm120_kernel<<<B * H, D_HEAD, 0, (cudaStream_t)stream>>>(
        q, k, v, g, beta, y_out, r_out, delta_out, s_ckpt, B, T, H, n_ckpt, save_ckpt
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_gdn_bwd_f32(
    const float* q, const float* k, const float* g, const float* beta,
    const float* r_in, const float* delta_in, const float* s_ckpt, const float* dy,
    float* dq, float* dk, float* dv, float* dg, float* dbeta,
    int B, int T, int H, void* stream
) {
    int n_ckpt = (T + CKPT_STEP - 1) / CKPT_STEP;
    size_t smem = (D_HEAD * S_STRIDE + 10 * D_HEAD) * sizeof(float);
    cudaError_t err = cudaFuncSetAttribute(gdn_bwd_sm120_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (err != cudaSuccess) return (int)err;
    gdn_bwd_sm120_kernel<<<B * H, D_HEAD, smem, (cudaStream_t)stream>>>(
        q, k, g, beta, r_in, delta_in, s_ckpt, dy, dq, dk, dv, dg, dbeta, B, T, H, n_ckpt
    );
    return (int)cudaGetLastError();
}

DRAKEYR_API int drakeyr_ulp_mask_bf16(
    const uint16_t* w0_bf16, float* dw, float ulp_thresh, int64_t n, void* stream
) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    ulp_mask_bf16_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(w0_bf16, dw, ulp_thresh, n);
    return (int)cudaGetLastError();
}
}
