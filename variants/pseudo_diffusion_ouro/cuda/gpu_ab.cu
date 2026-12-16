#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <math.h>

static cublasHandle_t g_cublas = nullptr;

// Unified Attention Visibility Rule:
//   mode == 0 (Causal AR):           k <= q
//   mode == 1 (BD3-LM Staircase 2L): q < L  -> k <= q (clean causal half)
//                                    q >= L -> (k < qb*blk) || (k >= L + qb*blk && k < L + (qb+1)*blk)
//   mode == 2 (Block-4 Infer):       L = prefix_len; q < L -> k <= q; q >= L -> k < T
__device__ __forceinline__ bool attn_visible(int q, int k, int T, int L, int blk, int mode) {
    if (mode == 0) return k <= q;
    if (mode == 1) {
        if (q < L) return k <= q;
        int qb = (q - L) / blk;
        int start = qb * blk;
        return (k < start) || (k >= L + start && k < L + start + blk);
    }
    if (q < L) return k <= q;
    return k < T;
}

__global__ void k_embed_fwd(const uint16_t* ids, const __nv_bfloat16* w, __nv_bfloat16* out, int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D) return;
    int r = idx / D, c = idx % D;
    out[idx] = w[(size_t)ids[r] * D + c];
}
__global__ void k_embed_bwd(const uint16_t* ids, const __nv_bfloat16* dy, float* dw, int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D) return;
    int r = idx / D, c = idx % D;
    atomicAdd(&dw[(size_t)ids[r] * D + c], __bfloat162float(dy[idx]));
}
__global__ void k_f32_to_bf16(const float* src, __nv_bfloat16* dst, int64_t N) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2bfloat16(src[i]);
}
__global__ void k_add_bf16(__nv_bfloat16* a, const __nv_bfloat16* b, int64_t N) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) a[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}
__global__ void k_scale_add_bf16(__nv_bfloat16* dst, const __nv_bfloat16* a, float sa, const __nv_bfloat16* b, float sb, int64_t N) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2bfloat16(sa * __bfloat162float(a[i]) + sb * __bfloat162float(b[i]));
}
__global__ void k_adamw_f32(float* w, const float* g, float* m, float* v, int64_t N, float lr, float wd, float b1, float b2, float ib1, float ib2) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float gi = g[i];
    float mi = b1 * m[i] + (1.0f - b1) * gi;
    float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m[i] = mi; v[i] = vi;
    w[i] = w[i] * (1.0f - lr * wd) - lr * (mi * ib1) / (sqrtf(vi * ib2) + 1e-8f);
}
__global__ void k_rope_bf16(__nv_bfloat16* x, int B, int T, int L, int H, int Dh, int mode, int sign) {
    int half = Dh >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * H * half;
    if (idx >= total) return;
    int p = idx % half;
    int h = (idx / half) % H;
    int t = (idx / (half * H)) % T;
    int b = idx / (half * H * T);
    int pos = (mode == 1 && t >= L) ? (t - L) : t;
    float ang = (float)pos * powf(10000.0f, -2.0f * (float)p / (float)Dh) * (float)sign;
    float cs = cosf(ang), sn = sinf(ang);
    size_t base = ((size_t)(b * T + t) * H + h) * Dh + p;
    float x0 = __bfloat162float(x[base]);
    float x1 = __bfloat162float(x[base + half]);
    x[base]        = __float2bfloat16(x0 * cs - x1 * sn);
    x[base + half] = __float2bfloat16(x0 * sn + x1 * cs);
}
// Device-Side Fast-Switch Auto-Router (ZERO CPU branch, 1 block / 256 threads)
// Reads active token window & last logits in VRAM -> writes d_route_out[0] in {0=Pass1 Causal, 2=Pass2 Block4}
__global__ void k_fast_switch_router(
    const __nv_bfloat16* last_logits,
    const uint16_t* tok_flags,
    const uint16_t* recent_toks,
    int recent_len, int V, float conf_th, float margin_th,
    int* d_route_out, float* d_conf_out
) {
    int tid = threadIdx.x;
    __shared__ int sm_prec;
    if (tid == 0) {
        int prec = 0;
        int win = recent_len < 8 ? recent_len : 8;
        for (int i = recent_len - win; i < recent_len; ++i) {
            uint16_t tk = recent_toks[i];
            if (tk < V && (tok_flags[tk] & 3) != 0) prec = 1;
        }
        sm_prec = prec;
    }
    __syncthreads();
    if (last_logits == nullptr) {
        if (tid == 0) { d_route_out[0] = sm_prec ? 0 : 2; d_conf_out[0] = sm_prec ? 0.0f : 1.0f; }
        return;
    }
    float m1 = -1e30f, m2 = -1e30f;
    int idx1 = 259;
    for (int j = tid; j < V; j += blockDim.x) {
        if (j >= 256 && j < 264 && j != 259) continue;
        float v = __bfloat162float(last_logits[j]);
        if (v > m1) { m2 = m1; m1 = v; idx1 = j; }
        else if (v > m2) { m2 = v; }
    }
    __shared__ float sm_m1[8], sm_m2[8];
    __shared__ int sm_i1[8];
    for (int off = 16; off > 0; off >>= 1) {
        float om1 = __shfl_down_sync(0xffffffffu, m1, off);
        float om2 = __shfl_down_sync(0xffffffffu, m2, off);
        int oi1   = __shfl_down_sync(0xffffffffu, idx1, off);
        if (om1 > m1) { m2 = fmaxf(m1, om2); m1 = om1; idx1 = oi1; }
        else if (om1 > m2) { m2 = om1; }
    }
    if ((tid & 31) == 0) { sm_m1[tid >> 5] = m1; sm_m2[tid >> 5] = m2; sm_i1[tid >> 5] = idx1; }
    __syncthreads();
    if (tid == 0) {
        float gm1 = -1e30f, gm2 = -1e30f; int gi1 = 259;
        for (int w = 0; w < 8; ++w) {
            if (sm_m1[w] > gm1) { gm2 = fmaxf(gm1, sm_m2[w]); gm1 = sm_m1[w]; gi1 = sm_i1[w]; }
            else if (sm_m1[w] > gm2) { gm2 = sm_m1[w]; }
        }
        sm_m1[0] = gm1; sm_m2[0] = gm2; sm_i1[0] = gi1;
    }
    __syncthreads();
    float gm1 = sm_m1[0], gm2 = sm_m2[0];
    int gi1 = sm_i1[0];
    float sum = 0.0f;
    for (int j = tid; j < V; j += blockDim.x) {
        if (j >= 256 && j < 264 && j != 259) continue;
        sum += __expf(__bfloat162float(last_logits[j]) - gm1);
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if ((tid & 31) == 0) sm_m1[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float gsum = 0.0f;
        for (int w = 0; w < 8; ++w) gsum += sm_m1[w];
        float p1 = 1.0f / fmaxf(gsum, 1e-20f);
        float p2 = __expf(gm2 - gm1) * p1;
        int next_prec = (gi1 < V && (tok_flags[gi1] & 3) != 0) ? 1 : 0;
        d_route_out[0] = (sm_prec || next_prec || p1 < conf_th || (p1 - p2) < margin_th) ? 0 : 2;
        d_conf_out[0] = p1;
    }
}

__global__ void k_attn_fwd(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    __nv_bfloat16* O, float* lse, int B, int T, int L, int H, int Dh, int blk, int fixed_mode, const int* d_route
) {
    int mode = (d_route != nullptr) ? d_route[0] : fixed_mode;
    int b = blockIdx.z, h = blockIdx.y, q = blockIdx.x, tid = threadIdx.x;
    float scale = rsqrtf((float)Dh);
    size_t q_off = ((size_t)(b * T + q) * H + h) * Dh;
    float qv = __bfloat162float(Q[q_off + tid]);
    __shared__ float scores[256];
    __shared__ float warp_sum[2];
    for (int k = 0; k < T; ++k) {
        float dot = -1e30f;
        if (attn_visible(q, k, T, L, blk, mode)) {
            size_t k_off = ((size_t)(b * T + k) * H + h) * Dh;
            float prod = qv * __bfloat162float(K[k_off + tid]);
            for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xffffffffu, prod, off);
            if ((tid & 31) == 0) warp_sum[tid >> 5] = prod;
            __syncthreads();
            dot = (warp_sum[0] + warp_sum[1]) * scale;
        }
        if (tid == 0) scores[k] = dot;
        __syncthreads();
    }
    __shared__ float sm_s;
    if (tid == 0) {
        float mx = -1e30f;
        for (int k = 0; k < T; ++k) if (scores[k] > mx) mx = scores[k];
        float s = 0.0f;
        for (int k = 0; k < T; ++k) {
            float e = (scores[k] > -1e20f) ? expf(scores[k] - mx) : 0.0f;
            scores[k] = e;
            s += e;
        }
        sm_s = s;
        lse[((size_t)b * H + h) * T + q] = mx + logf(fmaxf(s, 1e-20f));
    }
    __syncthreads();
    float inv_s = 1.0f / fmaxf(sm_s, 1e-20f);
    float acc = 0.0f;
    for (int k = 0; k < T; ++k) {
        float p = scores[k] * inv_s;
        if (p > 0.0f) {
            size_t v_off = ((size_t)(b * T + k) * H + h) * Dh;
            acc += p * __bfloat162float(V[v_off + tid]);
        }
    }
    O[q_off + tid] = __float2bfloat16(acc);
}
__global__ void k_attn_bwd(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const __nv_bfloat16* O, const __nv_bfloat16* dO, const float* lse,
    __nv_bfloat16* dQ, float* dK_f32, float* dV_f32,
    int B, int T, int L, int H, int Dh, int blk, int mode
) {
    int b = blockIdx.z, h = blockIdx.y, q = blockIdx.x, tid = threadIdx.x;
    float scale = rsqrtf((float)Dh);
    size_t q_off = ((size_t)(b * T + q) * H + h) * Dh;
    float qv = __bfloat162float(Q[q_off + tid]);
    float ov = __bfloat162float(O[q_off + tid]);
    float dov = __bfloat162float(dO[q_off + tid]);
    float lseq = lse[((size_t)b * H + h) * T + q];
    __shared__ float ws[2], ws1[2], ws2[2];
    float dp0 = dov * ov;
    for (int off = 16; off > 0; off >>= 1) dp0 += __shfl_down_sync(0xffffffffu, dp0, off);
    if ((tid & 31) == 0) ws[tid >> 5] = dp0;
    __syncthreads();
    float Dq = ws[0] + ws[1];
    float dq_acc = 0.0f;
    for (int k = 0; k < T; ++k) {
        if (!attn_visible(q, k, T, L, blk, mode)) continue;
        size_t k_off = ((size_t)(b * T + k) * H + h) * Dh;
        float kv = __bfloat162float(K[k_off + tid]);
        float vv = __bfloat162float(V[k_off + tid]);
        float s_dot = qv * kv, dv_dot = dov * vv;
        for (int off = 16; off > 0; off >>= 1) {
            s_dot += __shfl_down_sync(0xffffffffu, s_dot, off);
            dv_dot += __shfl_down_sync(0xffffffffu, dv_dot, off);
        }
        if ((tid & 31) == 0) { ws1[tid >> 5] = s_dot; ws2[tid >> 5] = dv_dot; }
        __syncthreads();
        float p = expf((ws1[0] + ws1[1]) * scale - lseq);
        float ds = p * ((ws2[0] + ws2[1]) - Dq) * scale;
        dq_acc += ds * kv;
        atomicAdd(&dK_f32[k_off + tid], ds * qv);
        atomicAdd(&dV_f32[k_off + tid], p * dov);
        __syncthreads();
    }
    dQ[q_off + tid] = __float2bfloat16(dq_acc);
}
__global__ void k_masked_ce(
    __nv_bfloat16* logits, const int32_t* targets, float* losses, int N, int V, float inv_active
) {
    int row = blockIdx.x, tid = threadIdx.x, tgt = targets[row];
    __nv_bfloat16* rowp = logits + (size_t)row * V;
    if (tgt < 0 || tgt >= V) {
        for (int j = tid; j < V; j += blockDim.x) rowp[j] = __float2bfloat16(0.0f);
        if (tid == 0) losses[row] = 0.0f;
        return;
    }
    float mx = -1e30f;
    for (int j = tid; j < V; j += blockDim.x) { float v = __bfloat162float(rowp[j]); if (v > mx) mx = v; }
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) { float g = -1e30f; for (int w = 0; w < 8; ++w) g = fmaxf(g, sm[w]); sm[0] = g; }
    __syncthreads();
    float gmax = sm[0], sum = 0.0f;
    for (int j = tid; j < V; j += blockDim.x) sum += expf(__bfloat162float(rowp[j]) - gmax);
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if ((tid & 31) == 0) sm[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float g = 0.0f; for (int w = 0; w < 8; ++w) g += sm[w]; sm[0] = g;
        losses[row] = (gmax + logf(fmaxf(g, 1e-20f))) - __bfloat162float(rowp[tgt]);
    }
    __syncthreads();
    float inv_sum = 1.0f / fmaxf(sm[0], 1e-20f);
    for (int j = tid; j < V; j += blockDim.x) {
        float p = expf(__bfloat162float(rowp[j]) - gmax) * inv_sum;
        rowp[j] = __float2bfloat16((p - (j == tgt ? 1.0f : 0.0f)) * inv_active);
    }
}

extern "C" {
void ab_init() { if (!g_cublas) cublasCreate(&g_cublas); }
void ab_gemm(int ta, int tb, int m, int n, int k, const void* a, int lda, const void* b, int ldb, void* c, int ldc, float beta) {
    float alpha = 1.0f;
    cublasGemmEx(g_cublas,
        ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
        m, n, k, &alpha, a, CUDA_R_16BF, lda, b, CUDA_R_16BF, ldb, &beta, c, CUDA_R_16BF, ldc,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
void ab_embed_fwd(const uint16_t* ids, const void* w, void* out, int N, int D) {
    k_embed_fwd<<<(N * D + 255) / 256, 256>>>(ids, (const __nv_bfloat16*)w, (__nv_bfloat16*)out, N, D);
}
void ab_embed_bwd(const uint16_t* ids, const void* dy, float* dw, int N, int D) {
    k_embed_bwd<<<(N * D + 255) / 256, 256>>>(ids, (const __nv_bfloat16*)dy, dw, N, D);
}
void ab_f32_to_bf16(const float* src, void* dst, int64_t N) {
    k_f32_to_bf16<<<(int)((N + 255) / 256), 256>>>(src, (__nv_bfloat16*)dst, N);
}
void ab_add_bf16(void* a, const void* b, int64_t N) {
    k_add_bf16<<<(int)((N + 255) / 256), 256>>>((__nv_bfloat16*)a, (const __nv_bfloat16*)b, N);
}
void ab_scale_add_bf16(void* dst, const void* a, float sa, const void* b, float sb, int64_t N) {
    k_scale_add_bf16<<<(int)((N + 255) / 256), 256>>>((__nv_bfloat16*)dst, (const __nv_bfloat16*)a, sa, (const __nv_bfloat16*)b, sb, N);
}
void ab_adamw_f32(float* w, const float* g, float* m, float* v, int64_t N, float lr, float wd, float b1, float b2, float ib1, float ib2) {
    k_adamw_f32<<<(int)((N + 255) / 256), 256>>>(w, g, m, v, N, lr, wd, b1, b2, ib1, ib2);
}
void ab_rope(void* x, int B, int T, int L, int H, int Dh, int mode, int sign) {
    int tot = B * T * H * (Dh >> 1);
    k_rope_bf16<<<(tot + 255) / 256, 256>>>((__nv_bfloat16*)x, B, T, L, H, Dh, mode, sign);
}
void ab_fast_switch(const void* last_logits, const uint16_t* tok_flags, const uint16_t* recent_toks, int recent_len, int V, float conf_th, float margin_th, int* d_route_out, float* d_conf_out) {
    k_fast_switch_router<<<1, 256>>>((const __nv_bfloat16*)last_logits, tok_flags, recent_toks, recent_len, V, conf_th, margin_th, d_route_out, d_conf_out);
}
void ab_attn_fwd(const void* Q, const void* K, const void* V, void* O, float* lse, int B, int T, int L, int H, int Dh, int blk, int fixed_mode, const int* d_route) {
    dim3 g(T, H, B);
    k_attn_fwd<<<g, Dh>>>((const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V, (__nv_bfloat16*)O, lse, B, T, L, H, Dh, blk, fixed_mode, d_route);
}
void ab_attn_bwd(const void* Q, const void* K, const void* V, const void* O, const void* dO, const float* lse, void* dQ, float* dK, float* dV, int B, int T, int L, int H, int Dh, int blk, int mode) {
    dim3 g(T, H, B);
    k_attn_bwd<<<g, Dh>>>((const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V, (const __nv_bfloat16*)O, (const __nv_bfloat16*)dO, lse, (__nv_bfloat16*)dQ, dK, dV, B, T, L, H, Dh, blk, mode);
}
void ab_masked_ce(void* logits, const int32_t* targets, float* losses, int N, int V, float inv_active) {
    k_masked_ce<<<N, 256>>>((__nv_bfloat16*)logits, targets, losses, N, V, inv_active);
}
}
