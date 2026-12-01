// src/gigachat4/gc4_engine.cu - strata-gc4: GigaChat4-37B-A4B (GGUF architecture `gigachat4`) CUDA+CPU hybrid engine.
//
// Reuses Strata's existing infrastructure maximally:
//   * strata_artifact (GgufFile): mmap GGUF v3 reader
//   * strata_kernels (native_mmvq, iq_kernels, fused_gdn_conv_l2, native_expert_grouped, native_moe_combine_multi)
//   * strata_kernels_cpu (ExpertPool, native_expert): row-split multi-token CPU MoE execution
//   * strata/qwen35/sampling.hpp: host sampling & penalties
//
// Features:
//   * Batched FP16 absorbed MLA (9 KB/tok KV cache, 16 launches/tok instead of 1,024)
//   * Hybrid VRAM + PCIe-DMA + row-split CPU MoE with full GPU/CPU overlap
//   * Expert frequency profiling (--expert-profile / --expert-profile-save)
//   * Built-in blk.32.nextn Recurrent MTP speculative decoding (--spec K, batched verify ncols = K+1)
//   * CLI (--tokens) and Strata --serve protocol
#include "strata/gigachat4/engine.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/qwen35/sampling.hpp"
#if defined(STRATA_GC4_CPU_POOL)
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace K = strata::kernels;
#if defined(STRATA_GC4_CPU_POOL)
namespace CPU = strata::kernels::cpu;
#endif

#define CK(x)                                                                                                      \
    do {                                                                                                           \
        cudaError_t e_ = (x);                                                                                      \
        if (e_ != cudaSuccess) {                                                                                   \
            std::fprintf(stderr, "strata-gc4: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__,      \
                         __LINE__);                                                                                \
            std::exit(1);                                                                                          \
        }                                                                                                          \
    } while (0)

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr int kMaxT = 8;        // max tokens per decode/verify window (matches native_mmvq ncols <= 8)
constexpr int kAttnT = 128;     // sub-chunk size for Attention / Dense FFN / Shared Expert during prefill
constexpr int kPrefillT = 4096; // batched prefill chunk size (all 192 MoE experts streamed ONCE per 4096 tokens!)
constexpr int kMaxKvSplits = 16;// Split-K parallelism for 4K..32K MLA decode/verify/DFlash2 attention

enum KvMode {
    KV_F16 = 0,
    KV_INT8 = 1,
    KV_K8V4 = 2,   // absorbed MLA aliases K & V into one c_kv[512] -> stored as shared INT8 (smaller & better than split K8+V4)
    KV_K4V4 = 3,   // Walsh-Hadamard 32-pt rotated Q4_0 c_kv[512] + INT8 k_rope[64]
};

__host__ __device__ constexpr size_t kv_row_bytes_for(KvMode m) {
    return (m == KV_F16) ? 1152 : (m == KV_K4V4 ? 368 : 624);
}

const char* kv_mode_name(KvMode m) {
    switch (m) {
    case KV_F16:  return "f16";
    case KV_INT8: return "int8";
    case KV_K8V4: return "k8v4(shared-int8)";
    case KV_K4V4: return "k4v4";
    }
    return "int8";
}

KvMode parse_kv_mode(const std::string& s) {
    if (s == "f16" || s == "fp16") return KV_F16;
    if (s == "int8" || s == "q8_0" || s == "q8" || s == "k8v8") return KV_INT8;
    if (s == "k8v4") return KV_K8V4;
    if (s == "k4v4" || s == "q4_0" || s == "q4" || s == "int4") return KV_K4V4;
    std::fprintf(stderr, "strata-gc4: unknown --kv '%s' (expected f16|int8|k8v4|k4v4)\n", s.c_str());
    std::exit(1);
}

// ---- CUDA kernels (all support batched T tokens in [1..kMaxT]) ----

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 32);
    return v;
}

__device__ __forceinline__ float warp_max_abs(float v) {
    v = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o, 32));
    return v;
}

/// Orthonormal 32-point Walsh-Hadamard transform within a warp (H^T = H, H^2 = I).
__device__ __forceinline__ float warp_wht32(float v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        float other = __shfl_xor_sync(0xffffffffu, v, stride, 32);
        v = (lane & stride) ? (other - v) : (v + other);
    }
    return v * 0.17677669529663689f;   // 1 / sqrt(32)
}

__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float sm[8];
    const int tid = threadIdx.x;
    v = warp_sum(v);
    if ((tid & 31) == 0) sm[tid >> 5] = v;
    __syncthreads();
    float out = (tid < 8) ? sm[tid] : 0.0f;
    if (tid < 32) out = warp_sum(out);
    if (tid == 0) sm[0] = out;
    __syncthreads();
    return sm[0];
}

/// GigaChat4GatedNorm over T tokens (grid.x = T, block.x = 256).
/// Supports D <= 2560, rank <= 32, optional stride_in != D (e.g. kv_raw stride 576, D=512).
/// Parallel 8-warp rank projection: zero barriers inside the rank loop (only 1 sync after all rows!).
__global__ void k_gated_norm(const float* __restrict__ x, const float* __restrict__ weight,
                             const float* __restrict__ gate_up, const float* __restrict__ gate_down,
                             float* __restrict__ out, int D, int stride_in, int stride_out, int rank, float eps,
                             float gate_scale, float post_scale) {
    __shared__ float sy[2560];
    __shared__ float sgh[32];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xt = x + (size_t) t * stride_in;
    float* ot = out + (size_t) t * stride_out;

    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    float inv_rms = rsqrtf(block_sum_256(ss) / (float) D + eps);
    for (int i = tid; i < D; i += blockDim.x) {
        sy[i] = xt[i] * inv_rms * weight[i];
    }
    __syncthreads();

    for (int r = warp; r < rank; r += 8) {
        const float* wu = gate_up + (size_t) r * D;
        float acc = 0.0f;
        for (int i = lane; i < D; i += 32) acc = fmaf(sy[i], wu[i], acc);
        float s = warp_sum(acc);
        if (lane == 0) sgh[r] = s / (1.0f + __expf(-s));
    }
    __syncthreads();

    const float mult = gate_scale * post_scale;
    for (int i = tid; i < D; i += blockDim.x) {
        const float* wd = gate_down + (size_t) i * rank;
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) acc = fmaf(sgh[r], wd[r], acc);
        float sig = 1.0f / (1.0f + __expf(-acc));
        ot[i] = sy[i] * mult * sig;
    }
}

__global__ void k_add_vec(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

/// Control vector on residual stream `x [T, D]` (grid.x = T, block.x = 256), reading scale from device memory.
/// The directions live on the device as F16 (half the bytes of F32; the projection is a dot product, so the
/// half mantissa costs ~0.1% of the component removed, verified by the F32-vs-F16 A/B).
/// mode 0 (project): x <- x - scale * (x . v1) * v1  [- scale * (x . v2) * v2 if v2 != nullptr]
/// mode 1 (add):     x <- x + scale * v1
__global__ void k_cvec_apply(float* __restrict__ x, const half* __restrict__ v1, const half* __restrict__ v2,
                             int D, const float* __restrict__ scale_ptr, int mode) {
    const float scale = *scale_ptr;
    if (scale <= 0.0f) return;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    float* xt = x + (size_t) t * D;
    if (mode == 1) {
        for (int i = tid; i < D; i += blockDim.x) xt[i] += scale * __half2float(v1[i]);
        return;
    }
    float dot1 = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) dot1 += xt[i] * __half2float(v1[i]);
    dot1 = block_sum_256(dot1) * scale;
    if (v2) {
        float dot2 = 0.0f;
        for (int i = tid; i < D; i += blockDim.x) dot2 += xt[i] * __half2float(v2[i]);
        dot2 = block_sum_256(dot2) * scale;
        for (int i = tid; i < D; i += blockDim.x) xt[i] -= dot1 * __half2float(v1[i]) + dot2 * __half2float(v2[i]);
    } else {
        for (int i = tid; i < D; i += blockDim.x) xt[i] -= dot1 * __half2float(v1[i]);
    }
}

/// Batched GDN alpha/beta -> (gate, beta) for T tokens. Grid: ((T * h_v + 255) / 256), Block: 256.
__global__ void k_gc4_gdn_ab_batch(const float* __restrict__ alpha, const float* __restrict__ beta_raw,
                                   const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                                   float* __restrict__ gb_out, int T, int h_v) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * h_v) return;
    const int t = idx / h_v;
    const int i = idx - t * h_v;
    const float a = alpha[idx] + dt_bias[i];
    const float sp = (a > 20.0f) ? a : log1pf(__expf(a));
    gb_out[(size_t) t * (2 * h_v) + i] = sp * ssm_a[i];
    gb_out[(size_t) t * (2 * h_v) + h_v + i] = 1.0f / (1.0f + __expf(-beta_raw[idx]));
}

/// Batched conv1d (width=4, SiLU) + L2 norm on Q/K heads for T tokens in 1 launch (supports in-place out == in!).
/// Grid: 64 (= 8192 / 128), Block: 128. Bit-exact with fused_gdn_conv_l2.
__global__ void __launch_bounds__(128) k_gc4_conv1d_l2_batch(float* __restrict__ hist, const float* __restrict__ qkv_in,
                                                             const float* __restrict__ w, float* __restrict__ qkv_out,
                                                             int T, int qk_heads, float eps) {
    __shared__ float part[4];
    const int c = blockIdx.x * 128 + threadIdx.x;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const bool do_l2 = ((int) blockIdx.x < qk_heads);

    for (int t = 0; t < T; ++t) {
        const float x = qkv_in[(size_t) t * 8192 + c];
        const float sum = fmaf(v0, w0, fmaf(v1, w1, fmaf(v2, w2, x * w3)));
        v0 = v1;
        v1 = v2;
        v2 = x;
        float y = sum / (1.0f + __expf(-sum));
        if (do_l2) {
            float sq = y * y;
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
            __syncthreads();
            const float ss = part[0] + part[1] + part[2] + part[3];
            y *= rsqrtf(ss + eps);
        }
        qkv_out[(size_t) t * 8192 + c] = y;
    }
    hist[c * 3] = v0;
    hist[c * 3 + 1] = v1;
    hist[c * 3 + 2] = v2;
}

/// Batched register-resident GigaChat4 GDN step + gated_rmsnorm_sigmoid (scale=2.0) for T tokens in ONE launch!
/// Loads `state` ONCE into registers, updates across all T tokens in registers, stores `state` ONCE at the end!
/// Grid: h_v (32), Block: (128, 4). Eliminates T*24 launches and T*24 global state round-trips!
__global__ void __launch_bounds__(128 * 4) k_gc4_gdn_step_batch(
    float* __restrict__ state, const float* __restrict__ qkv_conv, const float* __restrict__ gb,
    const float* __restrict__ z, const float* __restrict__ gamma, float eps, float gate_scale, float* __restrict__ y,
    int T, int h_k, int h_v) {
    constexpr int S = 128, RG = 4, RPG = 32;
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][S], red_o[RG][S], wsum[S * RG / 32];
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int tid = rg * S + col;
    const int qh = head / (h_v / h_k);

    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];

    for (int t = 0; t < T; ++t) {
        const float* q = qkv_conv + (size_t) t * 8192;
        const float* k = q + 2048;
        const float* v = q + 4096;
        const float* gbt = gb + (size_t) t * (2 * h_v);
        if (tid < S) {
            sk[tid] = k[qh * S + tid];
            sq[tid] = q[qh * S + tid];
        }
        __syncthreads();

        const float g = __expf(gbt[head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();

        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (v[head * S + col] - g * kv_col) * gbt[h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        __syncthreads();

        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * 4096 + head * S + col];
            y[(size_t) t * 4096 + head * S + col] = oc * scale * gamma[col] * (gate_scale / (1.0f + __expf(-zz)));
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

/// High-throughput 128-block software-pipelined GDN recurrence for prefill (`T > kMaxT`):
/// Splits 128 columns across 4 blocks/head -> 128 blocks total (saturates all 68 SMs on RTX 3080!).
/// Grid: h_v * 4 (128), Block: (32, 4). Followed by `k_gc4_gdn_out_norm`.
__global__ void __launch_bounds__(128) k_gc4_gdn_cols_batch(
    float* __restrict__ state, const float* __restrict__ qkv_conv, const float* __restrict__ gb,
    float* __restrict__ oc_out, int T, int h_k, int h_v) {
    constexpr int S = 128, CB = 32, NCB = 4, RG = 4, RPG = 32;
    __shared__ float sk[S], sq[S], red[RG][CB];
    const int head = blockIdx.x / NCB;
    const int cb = blockIdx.x % NCB;
    const int c = threadIdx.x;
    const int rg = threadIdx.y;
    const int tid = rg * CB + c;
    const int col = cb * CB + c;
    const int qh = head / (h_v / h_k);

    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];

    float nq = 0.0f, nk = 0.0f, nv = 0.0f, ng = 0.0f, nb = 0.0f;
    auto fetch = [&](int t) {
        const float* q = qkv_conv + (size_t) t * 8192;
        nq = q[qh * S + tid];
        nk = q[2048 + qh * S + tid];
        nv = q[4096 + head * S + col];
        const float* gbt = gb + (size_t) t * (2 * h_v);
        ng = gbt[head];
        nb = gbt[h_v + head];
    };
    if (T > 0) fetch(0);

    for (int t = 0; t < T; ++t) {
        const float cq = nq, ck = nk, cv = nv, cg = ng, cbt = nb;
        __syncthreads();
        sq[tid] = cq;
        sk[tid] = ck;
        __syncthreads();
        if (t + 1 < T) fetch(t + 1);

        const float g = __expf(cg);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][c] = kv;
        __syncthreads();

        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (cv - g * kv_col) * cbt;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][c] = o;
        __syncthreads();
        if (rg == 0) {
            oc_out[(size_t) t * (h_v * S) + head * S + col] =
                (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * rsqrtf((float) S);
        }
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

/// In-place per-head RMSNorm + sigmoid(z) gate for prefill GDN output: Grid = (T, h_v), Block = 128.
__global__ void __launch_bounds__(128) k_gc4_gdn_out_norm(
    float* __restrict__ y, const float* __restrict__ z, const float* __restrict__ gamma, float eps, float gate_scale,
    int h_v) {
    __shared__ float wsum[4];
    const int t = blockIdx.x;
    const int head = blockIdx.y;
    const int col = threadIdx.x;
    const size_t idx = (size_t) t * (h_v * 128) + head * 128 + col;
    const float oc = y[idx];
    float sq = oc * oc;
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if ((col & 31) == 0) wsum[col >> 5] = sq;
    __syncthreads();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float scale = rsqrtf(ss / 128.0f + eps);
    y[idx] = oc * scale * gamma[col] * (gate_scale / (1.0f + __expf(-z[idx])));
}

/// Batched register-resident state-only GDN update for fast bit-exact rollback replay (1 launch for all `n_keep` tokens!).
__global__ void __launch_bounds__(128 * 4) k_gc4_gdn_state_batch(
    float* __restrict__ state, const float* __restrict__ qkv_conv, const float* __restrict__ gb, int T, int h_k,
    int h_v) {
    constexpr int S = 128, RG = 4, RPG = 32;
    __shared__ float sk[S];
    __shared__ float red_kv[RG][S];
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int tid = rg * S + col;
    const int qh = head / (h_v / h_k);

    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];

    for (int t = 0; t < T; ++t) {
        const float* k = qkv_conv + (size_t) t * 8192 + 2048;
        const float* v = qkv_conv + (size_t) t * 8192 + 4096;
        const float* gbt = gb + (size_t) t * (2 * h_v);
        if (tid < S) sk[tid] = k[qh * S + tid];
        __syncthreads();
        const float g = __expf(gbt[head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (v[head * S + col] - g * kv_col) * gbt[h_v + head];
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

__global__ void k_swiglu_clamp(const float* __restrict__ gate, const float* __restrict__ up,
                               float* __restrict__ out, float limit, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float u = up[i];
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fmaxf(-limit, fminf(limit, u));
        }
        out[i] = (g / (1.0f + expf(-g))) * u;
    }
}

__global__ void k_mul_sigmoid(float* __restrict__ dst, const float* __restrict__ gate, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

/// Prep & cache for T tokens starting at `pos0`. Grid: (n_heads + 1, T), Block: 256.
/// If pos < kv_res, writes directly to kv_vram[pos]; else writes to kv_spill_tmp[t] for D2H to pinned RAM.
template <KvMode M>
__global__ void k_mla_prep_and_cache(const float* __restrict__ q_full, const float* __restrict__ c_kv,
                                     const float* __restrict__ kv_raw, const float* __restrict__ inv_freq,
                                     float* __restrict__ q_nope, float* __restrict__ q_rot,
                                     uint8_t* __restrict__ kv_vram, uint8_t* __restrict__ kv_spill_tmp, int pos0,
                                     int kv_res, int n_heads) {
    __shared__ float sk_rope[64];
    const int b = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int pos = pos0 + t;

    if (b < n_heads) {
        const float* qh = q_full + ((size_t) t * n_heads + b) * 192;
        if (tid < 128) {
            q_nope[((size_t) t * n_heads + b) * 128 + tid] = qh[tid];
        }
        if (tid < 32) {
            float ang = (float) pos * inv_freq[tid];
            float c = cosf(ang), s = sinf(ang);
            float x0 = qh[128 + 2 * tid];
            float x1 = qh[128 + 2 * tid + 1];
            q_rot[((size_t) t * n_heads + b) * 64 + 2 * tid] = x0 * c - x1 * s;
            q_rot[((size_t) t * n_heads + b) * 64 + 2 * tid + 1] = x0 * s + x1 * c;
        }
    } else if (b == n_heads) {
        constexpr size_t kRowBytes = kv_row_bytes_for(M);
        uint8_t* kv_row = (pos < kv_res) ? (kv_vram + (size_t) pos * kRowBytes)
                                         : (kv_spill_tmp + (size_t) t * kRowBytes);
        const float* ck = c_kv + (size_t) t * 512;
        const float* kr = kv_raw + (size_t) t * 576 + 512;

        if (tid < 32) {
            float ang = (float) pos * inv_freq[tid];
            float c = cosf(ang), s = sinf(ang);
            float x0 = kr[2 * tid];
            float x1 = kr[2 * tid + 1];
            sk_rope[2 * tid] = x0 * c - x1 * s;
            sk_rope[2 * tid + 1] = x0 * s + x1 * c;
        }
        __syncthreads();

        float v0 = ck[tid];
        float v1 = ck[tid + 256];
        const int warp = tid >> 5;
        const int lane = tid & 31;

        if constexpr (M == KV_F16) {
            half* dst = reinterpret_cast<half*>(kv_row);
            dst[tid] = __float2half(v0);
            dst[tid + 256] = __float2half(v1);
            if (tid < 64) dst[512 + tid] = __float2half(sk_rope[tid]);
        } else if constexpr (M == KV_INT8 || M == KV_K8V4) {
            int8_t* dst = reinterpret_cast<int8_t*>(kv_row);
            half* sc = reinterpret_cast<half*>(kv_row + 576);
            float am0 = warp_max_abs(v0);
            float s0 = (am0 > 0.0f) ? (am0 / 127.0f) : 0.0f;
            float inv0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
            dst[tid] = (int8_t) __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v0 * inv0)));
            if (lane == 0) sc[warp] = __float2half(s0);

            float am1 = warp_max_abs(v1);
            float s1 = (am1 > 0.0f) ? (am1 / 127.0f) : 0.0f;
            float inv1 = (s1 > 0.0f) ? (1.0f / s1) : 0.0f;
            dst[tid + 256] = (int8_t) __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v1 * inv1)));
            if (lane == 0) sc[8 + warp] = __float2half(s1);

            if (tid < 64) {
                float rv = sk_rope[tid];
                float amr = warp_max_abs(rv);
                float sr = (amr > 0.0f) ? (amr / 127.0f) : 0.0f;
                float invr = (sr > 0.0f) ? (1.0f / sr) : 0.0f;
                dst[512 + tid] = (int8_t) __float2int_rn(fmaxf(-127.0f, fminf(127.0f, rv * invr)));
                if (lane == 0) sc[16 + warp] = __float2half(sr);
            }
        } else {   // KV_K4V4: 32-pt Walsh-Hadamard rotated Q4_0 c_kv[512] + INT8 k_rope[64]
            v0 = warp_wht32(v0);
            v1 = warp_wht32(v1);
            half* sc = reinterpret_cast<half*>(kv_row + 320);

            float am0 = warp_max_abs(v0);
            float s0 = (am0 > 0.0f) ? (am0 / 7.0f) : 0.0f;
            float inv0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
            int q0 = __float2int_rn(fmaxf(-7.0f, fminf(7.0f, v0 * inv0)));
            if (lane == 0) sc[warp] = __float2half(s0);

            float am1 = warp_max_abs(v1);
            float s1 = (am1 > 0.0f) ? (am1 / 7.0f) : 0.0f;
            float inv1 = (s1 > 0.0f) ? (1.0f / s1) : 0.0f;
            int q1 = __float2int_rn(fmaxf(-7.0f, fminf(7.0f, v1 * inv1)));
            if (lane == 0) sc[8 + warp] = __float2half(s1);

            kv_row[tid] = (uint8_t) (((q1 + 8) << 4) | ((q0 + 8) & 0xF));

            if (tid < 64) {
                int8_t* dst_r = reinterpret_cast<int8_t*>(kv_row + 256);
                float rv = sk_rope[tid];
                float amr = warp_max_abs(rv);
                float sr = (amr > 0.0f) ? (amr / 127.0f) : 0.0f;
                float invr = (sr > 0.0f) ? (1.0f / sr) : 0.0f;
                dst_r[tid] = (int8_t) __float2int_rn(fmaxf(-127.0f, fminf(127.0f, rv * invr)));
                if (lane == 0) sc[16 + warp] = __float2half(sr);
            }
        }
    }
}

/// KV-only cache write for DFlash2 context observation (T tokens starting at pos0). Grid: (1, T), Block: 256.
template <KvMode M>
__global__ void k_mla_kv_only(const float* __restrict__ c_kv, const float* __restrict__ kv_raw,
                              const float* __restrict__ inv_freq, uint8_t* __restrict__ kv_vram,
                              uint8_t* __restrict__ kv_spill_tmp, int pos0, int kv_res) {
    __shared__ float sk_rope[64];
    constexpr size_t kRowBytes = kv_row_bytes_for(M);
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int pos = pos0 + t;
    uint8_t* kv_row = (pos < kv_res) ? (kv_vram + (size_t) pos * kRowBytes)
                                     : (kv_spill_tmp + (size_t) t * kRowBytes);
    const float* ck = c_kv + (size_t) t * 512;
    const float* kr = kv_raw + (size_t) t * 576 + 512;

    if (tid < 32) {
        float ang = (float) pos * inv_freq[tid];
        float c = cosf(ang), s = sinf(ang);
        float x0 = kr[2 * tid];
        float x1 = kr[2 * tid + 1];
        sk_rope[2 * tid] = x0 * c - x1 * s;
        sk_rope[2 * tid + 1] = x0 * s + x1 * c;
    }
    __syncthreads();

    float v0 = ck[tid];
    float v1 = ck[tid + 256];
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if constexpr (M == KV_F16) {
        half* dst = reinterpret_cast<half*>(kv_row);
        dst[tid] = __float2half(v0);
        dst[tid + 256] = __float2half(v1);
        if (tid < 64) dst[512 + tid] = __float2half(sk_rope[tid]);
    } else if constexpr (M == KV_INT8 || M == KV_K8V4) {
        int8_t* dst = reinterpret_cast<int8_t*>(kv_row);
        half* sc = reinterpret_cast<half*>(kv_row + 576);
        float am0 = warp_max_abs(v0);
        float s0 = (am0 > 0.0f) ? (am0 / 127.0f) : 0.0f;
        float inv0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
        dst[tid] = (int8_t) __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v0 * inv0)));
        if (lane == 0) sc[warp] = __float2half(s0);

        float am1 = warp_max_abs(v1);
        float s1 = (am1 > 0.0f) ? (am1 / 127.0f) : 0.0f;
        float inv1 = (s1 > 0.0f) ? (1.0f / s1) : 0.0f;
        dst[tid + 256] = (int8_t) __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v1 * inv1)));
        if (lane == 0) sc[8 + warp] = __float2half(s1);

        if (tid < 64) {
            float rv = sk_rope[tid];
            float amr = warp_max_abs(rv);
            float sr = (amr > 0.0f) ? (amr / 127.0f) : 0.0f;
            float invr = (sr > 0.0f) ? (1.0f / sr) : 0.0f;
            dst[512 + tid] = (int8_t) __float2int_rn(fmaxf(-127.0f, fminf(127.0f, rv * invr)));
            if (lane == 0) sc[16 + warp] = __float2half(sr);
        }
    } else {
        v0 = warp_wht32(v0);
        v1 = warp_wht32(v1);
        half* sc = reinterpret_cast<half*>(kv_row + 320);

        float am0 = warp_max_abs(v0);
        float s0 = (am0 > 0.0f) ? (am0 / 7.0f) : 0.0f;
        float inv0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
        int q0 = __float2int_rn(fmaxf(-7.0f, fminf(7.0f, v0 * inv0)));
        if (lane == 0) sc[warp] = __float2half(s0);

        float am1 = warp_max_abs(v1);
        float s1 = (am1 > 0.0f) ? (am1 / 7.0f) : 0.0f;
        float inv1 = (s1 > 0.0f) ? (1.0f / s1) : 0.0f;
        int q1 = __float2int_rn(fmaxf(-7.0f, fminf(7.0f, v1 * inv1)));
        if (lane == 0) sc[8 + warp] = __float2half(s1);

        kv_row[tid] = (uint8_t) (((q1 + 8) << 4) | ((q0 + 8) & 0xF));

        if (tid < 64) {
            int8_t* dst_r = reinterpret_cast<int8_t*>(kv_row + 256);
            float rv = sk_rope[tid];
            float amr = warp_max_abs(rv);
            float sr = (amr > 0.0f) ? (amr / 127.0f) : 0.0f;
            float invr = (sr > 0.0f) ? (1.0f / sr) : 0.0f;
            dst_r[tid] = (int8_t) __float2int_rn(fmaxf(-127.0f, fminf(127.0f, rv * invr)));
            if (lane == 0) sc[16 + warp] = __float2half(sr);
        }
    }
}

/// DFlash2 dynamic grouped convolution (kernel_size=2, group_size=16, side=0 or 1).
/// Grid: (D / 256, T), Block: 256.
__global__ void k_df_conv_apply(const float* __restrict__ x, const float* __restrict__ base_k,
                                const float* __restrict__ delta, float* __restrict__ out, int D, int side) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (ch >= D) return;
    const int groups = D >> 4;
    const int grp = ch >> 4;
    const int r0 = side * 2;
    const int r1 = side * 2 + 1;
    const float k0 = base_k[(size_t) r0 * D + ch] + delta[((size_t) t * 4 + r0) * groups + grp];
    float v = x[(size_t) t * D + ch] * k0;
    if (t > 0) {
        const float k1 = base_k[(size_t) r1 * D + ch] + delta[((size_t) t * 4 + r1) * groups + grp];
        v = fmaf(x[(size_t) (t - 1) * D + ch], k1, v);
    }
    out[(size_t) t * D + ch] = v;
}

/// Copy target layer tap [T, D] into packed taps [T, 5 * D] at slot `tap_idx`. Grid: (D / 256, T), Block: 256.
__global__ void k_copy_tap(float* __restrict__ taps, const float* __restrict__ x, int tap_idx, int D) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (ch < D) taps[((size_t) t * 5 + tap_idx) * D + ch] = x[(size_t) t * D + ch];
}

/// Exact GPU top-16 over [slots, vocab] logits with optional softcap on winning unary scores.
/// Tie-break: lower token ID wins (matches DFlash2 reference selector). Grid: slots, Block: 256.
__global__ void k_topk16_f32(const float* __restrict__ logits, int32_t* __restrict__ out_ids,
                             float* __restrict__ out_vals, int vocab, float softcap) {
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ int32_t sm_t[8];
    __shared__ int32_t sm_win_t;

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = logits + (size_t) s * vocab;

    float tv[16];
    int32_t ti[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        tv[k] = -1e30f;
        ti[k] = 0;
    }

    for (int i = tid; i < vocab; i += blockDim.x) {
        float v = row[i];
        if (v > tv[15] || (v == tv[15] && i < ti[15])) {
            int pos = 15;
            while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && i < ti[pos - 1]))) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                --pos;
            }
            tv[pos] = v;
            ti[pos] = i;
        }
    }

    int ptr = 0;
    for (int k = 0; k < 16; ++k) {
        float bv = (ptr < 16) ? tv[ptr] : -1e30f;
        int32_t bi = (ptr < 16) ? ti[ptr] : 0;
        int32_t bt = tid;

        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o, 32);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o, 32);
            int32_t ot = __shfl_xor_sync(0xffffffffu, bt, o, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bt = ot;
            }
        }
        if ((tid & 31) == 0) {
            sm_v[tid >> 5] = bv;
            sm_i[tid >> 5] = bi;
            sm_t[tid >> 5] = bt;
        }
        __syncthreads();

        if (tid == 0) {
            float fv = sm_v[0];
            int32_t fi = sm_i[0];
            int32_t ft = sm_t[0];
            for (int w = 1; w < 8; ++w) {
                if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                    fv = sm_v[w];
                    fi = sm_i[w];
                    ft = sm_t[w];
                }
            }
            out_ids[s * 16 + k] = fi;
            out_vals[s * 16 + k] = (softcap > 0.0f) ? (softcap * tanhf(fv / softcap)) : fv;
            sm_win_t = ft;
        }
        __syncthreads();
        if (tid == sm_win_t) ++ptr;
    }
}

/// Batched FP16 matrix-vector across H heads and T tokens:
///   y[t, h, row] = sum_{i=0..K-1} W[h, row, i] * x[t, h, i]
/// Grid: (H, (N + 7) / 8, T), Block: 256 (8 warps, 1 warp per output row).
__global__ void k_batched_mv_f16(const half* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                 int H, int K, int N) {
    const int h = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.y * 8 + warp;
    const int t = blockIdx.z;
    if (row >= N) return;

    const half2* wh = reinterpret_cast<const half2*>(W + ((size_t) h * N + row) * K);
    const float2* xh = reinterpret_cast<const float2*>(x + ((size_t) t * H + h) * K);
    const int K2 = K >> 1;
    float acc = 0.0f;
    for (int i = lane; i < K2; i += 32) {
        float2 wv = __half22float2(wh[i]);
        float2 xv = xh[i];
        acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, acc));
    }
    acc = warp_sum(acc);
    if (lane == 0) y[((size_t) t * H + h) * N + row] = acc;
}

/// 16-token tiled FP16 matrix-matrix across H heads (reads W[h, row, :] ONCE for 16 tokens -> 16x less VRAM BW!).
/// Grid: (H, (N + 7) / 8, (T + 15) / 16), Block: 256 (8 warps, 1 warp per output row).
__global__ void k_batched_mm_f16_t16(const half* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                     int H, int K, int N, int T) {
    const int h = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.y * 8 + warp;
    const int t0 = blockIdx.z * 16;
    const int nt = min(16, T - t0);
    if (row >= N || nt <= 0) return;

    const half2* wh = reinterpret_cast<const half2*>(W + ((size_t) h * N + row) * K);
    const int K2 = K >> 1;
    float acc[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) acc[j] = 0.0f;

    for (int i = lane; i < K2; i += 32) {
        float2 wv = __half22float2(wh[i]);
        const float* xbase = x + ((size_t) t0 * H + h) * K + (i << 1);
        const size_t xstride = (size_t) H * K;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (j < nt) {
                float2 xv = *reinterpret_cast<const float2*>(xbase + (size_t) j * xstride);
                acc[j] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, acc[j]));
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        if (j < nt) {
            float s = warp_sum(acc[j]);
            if (lane == 0) y[((size_t) (t0 + j) * H + h) * N + row] = s;
        }
    }
}

/// FP16 Tensor Core (WMMA 16x16x16) FlashMLA prefill attention for T >= 16!
/// Tiles 16 queries x 16 KV tokens in 45 KB SMEM -> ~50x faster than scalar FP32 MLA!
/// Grid: (n_heads, (T + 15) / 16), Block: 256 (8 warps).
template <KvMode M>
__global__ void __launch_bounds__(256) k_mla_attn_wmma(
    const float* __restrict__ q_abs, const float* __restrict__ q_rot, const uint8_t* __restrict__ kv_chunk,
    float* __restrict__ o_lat, float* __restrict__ state_m, float* __restrict__ state_l, int pos0, int chunk_start,
    int chunk_len, int n_heads, int T, float scale, int init_state, int finalize_state, int noncausal) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr size_t kRowBytes = kv_row_bytes_for(M);
    __shared__ half sm_q[16][576];
    __shared__ half sm_k[16][576];
    __shared__ float sm_s[8][256];
    __shared__ half sm_p[16][16];
    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_eold[16];

    const int h = blockIdx.x;
    const int q0 = blockIdx.y * 16;
    const int nq = min(16, T - q0);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 1) Load 16 queries [q_abs(512) | q_rot(64)] into sm_q[16][576] (applying WHT32 once if KV_K4V4)
    for (int q = 0; q < 16; ++q) {
        if (q < nq) {
            const size_t q_off = (size_t) (q0 + q) * n_heads + h;
            float qa0 = q_abs[q_off * 512 + tid];
            float qa1 = q_abs[q_off * 512 + tid + 256];
            if constexpr (M == KV_K4V4) {
                qa0 = warp_wht32(qa0);
                qa1 = warp_wht32(qa1);
            }
            sm_q[q][tid] = __float2half(qa0);
            sm_q[q][tid + 256] = __float2half(qa1);
            if (tid < 64) sm_q[q][512 + tid] = __float2half(q_rot[q_off * 64 + tid]);
        } else {
            sm_q[q][tid] = __float2half(0.0f);
            sm_q[q][tid + 256] = __float2half(0.0f);
            if (tid < 64) sm_q[q][512 + tid] = __float2half(0.0f);
        }
    }

    if (tid < 16) {
        if (tid < nq && !init_state) {
            const size_t q_off = (size_t) (q0 + tid) * n_heads + h;
            sm_m[tid] = state_m[q_off];
            sm_l[tid] = state_l[q_off];
        } else {
            sm_m[tid] = -1e30f;
            sm_l[tid] = 0.0f;
        }
    }

    // 2) Initialize 4 WMMA accumulator tiles per warp (8 warps x 4 tiles x 16 cols = 512 latent dims!)
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[4];
#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        if (init_state) {
            wmma::fill_fragment(o_frag[tile], 0.0f);
        } else {
            const int col0 = (warp * 4 + tile) * 16;
            for (int idx = lane; idx < 256; idx += 32) {
                const int q = idx >> 4;
                const int c = idx & 15;
                sm_s[warp][idx] = (q < nq) ? o_lat[((size_t) (q0 + q) * n_heads + h) * 512 + col0 + c] : 0.0f;
            }
            __syncwarp();
            wmma::load_matrix_sync(o_frag[tile], sm_s[warp], 16, wmma::mem_row_major);
        }
    }
    __syncthreads();

    const int max_kv_all = noncausal ? (pos0 + T - 1) : (pos0 + q0 + nq - 1);
    const int valid_end = min(chunk_len, max_kv_all - chunk_start + 1);

    for (int tk0 = 0; tk0 < valid_end; tk0 += 16) {
        const int nk = min(16, valid_end - tk0);

        // 3) Cooperatively dequantize 16 KV rows into sm_k[16][576] FP16
        for (int r = 0; r < 16; ++r) {
            if (r < nk) {
                const uint8_t* row = kv_chunk + (size_t) (tk0 + r) * kRowBytes;
                if constexpr (M == KV_F16) {
                    const half* kv = reinterpret_cast<const half*>(row);
                    sm_k[r][tid] = kv[tid];
                    sm_k[r][tid + 256] = kv[tid + 256];
                    if (tid < 64) sm_k[r][512 + tid] = kv[512 + tid];
                } else if constexpr (M == KV_INT8 || M == KV_K8V4) {
                    const int8_t* kv = reinterpret_cast<const int8_t*>(row);
                    const half* sc = reinterpret_cast<const half*>(row + 576);
                    sm_k[r][tid] = __float2half((float) kv[tid] * __half2float(sc[warp]));
                    sm_k[r][tid + 256] = __float2half((float) kv[tid + 256] * __half2float(sc[8 + warp]));
                    if (tid < 64) sm_k[r][512 + tid] = __float2half((float) kv[512 + tid] * __half2float(sc[16 + warp]));
                } else {   // KV_K4V4
                    const uint8_t b = row[tid];
                    const half* sc = reinterpret_cast<const half*>(row + 320);
                    sm_k[r][tid] = __float2half((float) ((int) (b & 0xF) - 8) * __half2float(sc[warp]));
                    sm_k[r][tid + 256] = __float2half((float) ((int) (b >> 4) - 8) * __half2float(sc[8 + warp]));
                    if (tid < 64) {
                        const int8_t* kr_q = reinterpret_cast<const int8_t*>(row + 256);
                        sm_k[r][512 + tid] = __float2half((float) kr_q[tid] * __half2float(sc[16 + warp]));
                    }
                }
            } else {
                sm_k[r][tid] = __float2half(0.0f);
                sm_k[r][tid + 256] = __float2half(0.0f);
                if (tid < 64) sm_k[r][512 + tid] = __float2half(0.0f);
            }
        }
        __syncthreads();

        // 4) Q @ K^T [16, 576] x [16, 576]^T -> [16, 16] split across 8 warps (36 K-tiles of 16)
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
        wmma::fill_fragment(s_frag, 0.0f);
        for (int kb = warp; kb < 36; kb += 8) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &sm_q[0][kb * 16], 576);
            wmma::load_matrix_sync(fb, &sm_k[0][kb * 16], 576);
            wmma::mma_sync(s_frag, fa, fb, s_frag);
        }
        wmma::store_matrix_sync(sm_s[warp], s_frag, 16, wmma::mem_row_major);
        __syncthreads();

        // 5) Reduce across 8 warps + apply causal mask & scale
        {
            const int q = tid >> 4;
            const int r = tid & 15;
            float sum = sm_s[0][tid] + sm_s[1][tid] + sm_s[2][tid] + sm_s[3][tid] +
                        sm_s[4][tid] + sm_s[5][tid] + sm_s[6][tid] + sm_s[7][tid];
            const int kv_pos = chunk_start + tk0 + r;
            const bool valid = (q < nq) && (r < nk) && (noncausal || kv_pos <= pos0 + q0 + q);
            sm_s[0][tid] = valid ? (sum * scale) : -1e30f;
        }
        __syncthreads();

        // 6) Online softmax over 16 KV positions for each of the 16 queries
        if (tid < 16) {
            const int q = tid;
            float m_tile = -1e30f;
#pragma unroll
            for (int r = 0; r < 16; ++r) m_tile = fmaxf(m_tile, sm_s[0][q * 16 + r]);
            if (m_tile > -1e29f) {
                const float m_old = sm_m[q];
                const float m_new = fmaxf(m_old, m_tile);
                const float e_old = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
                float l_tile = 0.0f;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const float sv = sm_s[0][q * 16 + r];
                    const float p = (sv > -1e29f) ? __expf(sv - m_new) : 0.0f;
                    sm_p[q][r] = __float2half(p);
                    l_tile += p;
                }
                sm_l[q] = sm_l[q] * e_old + l_tile;
                sm_m[q] = m_new;
                sm_eold[q] = e_old;
            } else {
                sm_eold[q] = 1.0f;
#pragma unroll
                for (int r = 0; r < 16; ++r) sm_p[q][r] = __float2half(0.0f);
            }
        }
        __syncthreads();

        // 7) O = e_old * O + P @ V [16, 16] x [16, 512] on Tensor Cores (4 tiles per warp)
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fp;
        wmma::load_matrix_sync(fp, &sm_p[0][0], 16);
#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            wmma::store_matrix_sync(sm_s[warp], o_frag[tile], 16, wmma::mem_row_major);
            __syncwarp();
#pragma unroll
            for (int idx = lane; idx < 256; idx += 32) {
                sm_s[warp][idx] *= sm_eold[idx >> 4];
            }
            __syncwarp();
            wmma::load_matrix_sync(o_frag[tile], sm_s[warp], 16, wmma::mem_row_major);
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fv;
            wmma::load_matrix_sync(fv, &sm_k[0][(warp * 4 + tile) * 16], 576);
            wmma::mma_sync(o_frag[tile], fp, fv, o_frag[tile]);
        }
        __syncthreads();
    }

    // 8) Store O [nq, 512] to global memory (+ inverse WHT32 if KV_K4V4 && finalize_state)
#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        wmma::store_matrix_sync(sm_s[warp], o_frag[tile], 16, wmma::mem_row_major);
        __syncwarp();
        const int col0 = (warp * 4 + tile) * 16;
        for (int idx = lane; idx < 256; idx += 32) {
            const int q = idx >> 4;
            const int c = idx & 15;
            if (q < nq) {
                float val = sm_s[warp][idx];
                if (finalize_state) {
                    const float lq = sm_l[q];
                    val = (lq > 0.0f) ? (val / lq) : 0.0f;
                }
                o_lat[((size_t) (q0 + q) * n_heads + h) * 512 + col0 + c] = val;
            }
        }
        __syncwarp();
    }
    if (!finalize_state && tid < nq) {
        const size_t q_off = (size_t) (q0 + tid) * n_heads + h;
        state_m[q_off] = sm_m[tid];
        state_l[q_off] = sm_l[tid];
    }
    if constexpr (M == KV_K4V4) {
        if (finalize_state) {
            __syncthreads();
            for (int q = 0; q < nq; ++q) {
                const size_t q_off = (size_t) (q0 + q) * n_heads + h;
                o_lat[q_off * 512 + tid] = warp_wht32(o_lat[q_off * 512 + tid]);
                o_lat[q_off * 512 + tid + 256] = warp_wht32(o_lat[q_off * 512 + tid + 256]);
            }
        }
    }
#endif
}

/// Chunked causal absorbed MLA attention for T query tokens at positions [pos0 .. pos0 + T - 1]
/// over KV chunk `[chunk_start .. chunk_start + chunk_len)` stored at `kv_chunk`.
/// Supports streaming across VRAM resident window + DMA-staged pinned RAM chunks via online softmax `(m, l, o_lat)`.
/// Grid: (n_heads, T), Block: 256.
template <KvMode M>
__global__ void k_mla_attn_chunk(const float* __restrict__ q_abs, const float* __restrict__ q_rot,
                                 const uint8_t* __restrict__ kv_chunk, float* __restrict__ o_lat,
                                 float* __restrict__ state_m, float* __restrict__ state_l, int pos0, int chunk_start,
                                 int chunk_len, int n_heads, float scale, int init_state, int finalize_state,
                                 int noncausal) {
    constexpr size_t kRowBytes = kv_row_bytes_for(M);
    const int h = blockIdx.x;
    const int tq = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int max_kv_pos = noncausal ? (pos0 + (int) gridDim.y - 1) : (pos0 + tq);
    const size_t q_off = (size_t) tq * n_heads + h;
    float qa0 = q_abs[q_off * 512 + tid];
    float qa1 = q_abs[q_off * 512 + tid + 256];
    const float qr = (tid < 64) ? q_rot[q_off * 64 + tid] : 0.0f;
    if constexpr (M == KV_K4V4) {
        qa0 = warp_wht32(qa0);
        qa1 = warp_wht32(qa1);
    }

    float m = init_state ? -1e30f : state_m[q_off];
    float l = init_state ? 0.0f : state_l[q_off];
    float acc0 = init_state ? 0.0f : o_lat[q_off * 512 + tid];
    float acc1 = init_state ? 0.0f : o_lat[q_off * 512 + tid + 256];

    const int valid_end = min(chunk_len, max_kv_pos - chunk_start + 1);
    for (int tk = 0; tk < valid_end; ++tk) {
        const uint8_t* row = kv_chunk + (size_t) tk * kRowBytes;
        float k0, k1, kr = 0.0f;
        if constexpr (M == KV_F16) {
            const half* kv = reinterpret_cast<const half*>(row);
            k0 = __half2float(kv[tid]);
            k1 = __half2float(kv[tid + 256]);
            if (tid < 64) kr = __half2float(kv[512 + tid]);
        } else if constexpr (M == KV_INT8 || M == KV_K8V4) {
            const int8_t* kv = reinterpret_cast<const int8_t*>(row);
            const half* sc = reinterpret_cast<const half*>(row + 576);
            k0 = (float) kv[tid] * __half2float(sc[warp]);
            k1 = (float) kv[tid + 256] * __half2float(sc[8 + warp]);
            if (tid < 64) kr = (float) kv[512 + tid] * __half2float(sc[16 + warp]);
        } else {   // KV_K4V4
            const uint8_t b = row[tid];
            const half* sc = reinterpret_cast<const half*>(row + 320);
            k0 = (float) ((int) (b & 0xF) - 8) * __half2float(sc[warp]);
            k1 = (float) ((int) (b >> 4) - 8) * __half2float(sc[8 + warp]);
            if (tid < 64) {
                const int8_t* kr_q = reinterpret_cast<const int8_t*>(row + 256);
                kr = (float) kr_q[tid] * __half2float(sc[16 + warp]);
            }
        }
        float p = qa0 * k0 + qa1 * k1 + qr * kr;
        float s = block_sum_256(p) * scale;

        float m_new = fmaxf(m, s);
        float e_old = __expf(m - m_new);
        float e_s = __expf(s - m_new);
        l = l * e_old + e_s;
        acc0 = fmaf(acc0, e_old, e_s * k0);
        acc1 = fmaf(acc1, e_old, e_s * k1);
        m = m_new;
    }

    if (finalize_state) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float out0 = acc0 * inv_l;
        float out1 = acc1 * inv_l;
        if constexpr (M == KV_K4V4) {
            out0 = warp_wht32(out0);
            out1 = warp_wht32(out1);
        }
        o_lat[q_off * 512 + tid] = out0;
        o_lat[q_off * 512 + tid + 256] = out1;
    } else {
        if (tid == 0) {
            state_m[q_off] = m;
            state_l[q_off] = l;
        }
        o_lat[q_off * 512 + tid] = acc0;
        o_lat[q_off * 512 + tid + 256] = acc1;
    }
}

/// 8-query tiled causal/noncausal absorbed MLA attention for prefill (`T >= 8`):
/// 1 block of 256 threads processes 8 queries simultaneously -> 8x fewer KV VRAM reads & 8x fewer barriers!
/// Grid: (n_heads, (T + 7) / 8), Block: 256.
template <KvMode M>
__global__ void k_mla_attn_chunk_q8(const float* __restrict__ q_abs, const float* __restrict__ q_rot,
                                    const uint8_t* __restrict__ kv_chunk, float* __restrict__ o_lat,
                                    float* __restrict__ state_m, float* __restrict__ state_l, int pos0, int chunk_start,
                                    int chunk_len, int n_heads, int T, float scale, int init_state, int finalize_state,
                                    int noncausal) {
    __shared__ float sm[8][8];
    constexpr size_t kRowBytes = kv_row_bytes_for(M);
    const int h = blockIdx.x;
    const int q0 = blockIdx.y * 8;
    const int nq = min(8, T - q0);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float qa0[8], qa1[8], qr[8], m[8], l[8], acc0[8], acc1[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        if (q < nq) {
            const size_t q_off = (size_t) (q0 + q) * n_heads + h;
            qa0[q] = q_abs[q_off * 512 + tid];
            qa1[q] = q_abs[q_off * 512 + tid + 256];
            qr[q] = (tid < 64) ? q_rot[q_off * 64 + tid] : 0.0f;
            if constexpr (M == KV_K4V4) {
                qa0[q] = warp_wht32(qa0[q]);
                qa1[q] = warp_wht32(qa1[q]);
            }
            m[q] = init_state ? -1e30f : state_m[q_off];
            l[q] = init_state ? 0.0f : state_l[q_off];
            acc0[q] = init_state ? 0.0f : o_lat[q_off * 512 + tid];
            acc1[q] = init_state ? 0.0f : o_lat[q_off * 512 + tid + 256];
        } else {
            qa0[q] = qa1[q] = qr[q] = 0.0f;
            m[q] = -1e30f;
            l[q] = acc0[q] = acc1[q] = 0.0f;
        }
    }

    const int max_kv_all = noncausal ? (pos0 + T - 1) : (pos0 + q0 + nq - 1);
    const int valid_end = min(chunk_len, max_kv_all - chunk_start + 1);
    for (int tk = 0; tk < valid_end; ++tk) {
        const uint8_t* row = kv_chunk + (size_t) tk * kRowBytes;
        float k0, k1, kr = 0.0f;
        if constexpr (M == KV_F16) {
            const half* kv = reinterpret_cast<const half*>(row);
            k0 = __half2float(kv[tid]);
            k1 = __half2float(kv[tid + 256]);
            if (tid < 64) kr = __half2float(kv[512 + tid]);
        } else if constexpr (M == KV_INT8 || M == KV_K8V4) {
            const int8_t* kv = reinterpret_cast<const int8_t*>(row);
            const half* sc = reinterpret_cast<const half*>(row + 576);
            k0 = (float) kv[tid] * __half2float(sc[warp]);
            k1 = (float) kv[tid + 256] * __half2float(sc[8 + warp]);
            if (tid < 64) kr = (float) kv[512 + tid] * __half2float(sc[16 + warp]);
        } else {
            const uint8_t b = row[tid];
            const half* sc = reinterpret_cast<const half*>(row + 320);
            k0 = (float) ((int) (b & 0xF) - 8) * __half2float(sc[warp]);
            k1 = (float) ((int) (b >> 4) - 8) * __half2float(sc[8 + warp]);
            if (tid < 64) {
                const int8_t* kr_q = reinterpret_cast<const int8_t*>(row + 256);
                kr = (float) kr_q[tid] * __half2float(sc[16 + warp]);
            }
        }
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            float p = warp_sum(fmaf(qa0[q], k0, fmaf(qa1[q], k1, qr[q] * kr)));
            if (lane == 0) sm[q][warp] = p;
        }
        __syncthreads();

        const int kv_pos = chunk_start + tk;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            if (q < nq && (noncausal || kv_pos <= pos0 + q0 + q)) {
                float s = (sm[q][0] + sm[q][1] + sm[q][2] + sm[q][3] + sm[q][4] + sm[q][5] + sm[q][6] + sm[q][7]) *
                          scale;
                float m_new = fmaxf(m[q], s);
                float e_old = __expf(m[q] - m_new);
                float e_s = __expf(s - m_new);
                l[q] = l[q] * e_old + e_s;
                acc0[q] = fmaf(acc0[q], e_old, e_s * k0);
                acc1[q] = fmaf(acc1[q], e_old, e_s * k1);
                m[q] = m_new;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int q = 0; q < 8; ++q) {
        if (q >= nq) break;
        const size_t q_off = (size_t) (q0 + q) * n_heads + h;
        if (finalize_state) {
            float inv_l = (l[q] > 0.0f) ? (1.0f / l[q]) : 0.0f;
            float out0 = acc0[q] * inv_l;
            float out1 = acc1[q] * inv_l;
            if constexpr (M == KV_K4V4) {
                out0 = warp_wht32(out0);
                out1 = warp_wht32(out1);
            }
            o_lat[q_off * 512 + tid] = out0;
            o_lat[q_off * 512 + tid + 256] = out1;
        } else {
            if (tid == 0) {
                state_m[q_off] = m[q];
                state_l[q_off] = l[q];
            }
            o_lat[q_off * 512 + tid] = acc0[q];
            o_lat[q_off * 512 + tid + 256] = acc1[q];
        }
    }
}

/// Split-K parallel MLA attention for T <= kMaxT over long KV chunks (>= 512 tok).
/// Grid: (n_heads, T, n_splits), Block: 256. Saturates all SMs on RTX 3080 at 4K..32K context!
template <KvMode M>
__global__ void k_mla_attn_split(const float* __restrict__ q_abs, const float* __restrict__ q_rot,
                                 const uint8_t* __restrict__ kv_chunk, float* __restrict__ split_o,
                                 float* __restrict__ split_m, float* __restrict__ split_l, int pos0, int chunk_start,
                                 int chunk_len, int n_heads, float scale, int n_splits, int noncausal) {
    constexpr size_t kRowBytes = kv_row_bytes_for(M);
    const int h = blockIdx.x;
    const int tq = blockIdx.y;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int max_kv_pos = noncausal ? (pos0 + (int) gridDim.y - 1) : (pos0 + tq);
    const int valid_end = min(chunk_len, max_kv_pos - chunk_start + 1);

    const int per = (chunk_len + n_splits - 1) / n_splits;
    const int tk0 = sp * per;
    const int tk1 = min(tk0 + per, valid_end);

    const size_t q_off = (size_t) tq * n_heads + h;
    const size_t sp_off = q_off * (size_t) n_splits + (size_t) sp;

    if (tk0 >= tk1) {
        if (tid == 0) {
            split_m[sp_off] = -1e30f;
            split_l[sp_off] = 0.0f;
        }
        return;
    }

    float qa0 = q_abs[q_off * 512 + tid];
    float qa1 = q_abs[q_off * 512 + tid + 256];
    const float qr = (tid < 64) ? q_rot[q_off * 64 + tid] : 0.0f;
    if constexpr (M == KV_K4V4) {
        qa0 = warp_wht32(qa0);
        qa1 = warp_wht32(qa1);
    }

    float m = -1e30f, l = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    for (int tk = tk0; tk < tk1; ++tk) {
        const uint8_t* row = kv_chunk + (size_t) tk * kRowBytes;
        float k0, k1, kr = 0.0f;
        if constexpr (M == KV_F16) {
            const half* kv = reinterpret_cast<const half*>(row);
            k0 = __half2float(kv[tid]);
            k1 = __half2float(kv[tid + 256]);
            if (tid < 64) kr = __half2float(kv[512 + tid]);
        } else if constexpr (M == KV_INT8 || M == KV_K8V4) {
            const int8_t* kv = reinterpret_cast<const int8_t*>(row);
            const half* sc = reinterpret_cast<const half*>(row + 576);
            k0 = (float) kv[tid] * __half2float(sc[warp]);
            k1 = (float) kv[tid + 256] * __half2float(sc[8 + warp]);
            if (tid < 64) kr = (float) kv[512 + tid] * __half2float(sc[16 + warp]);
        } else {
            const uint8_t b = row[tid];
            const half* sc = reinterpret_cast<const half*>(row + 320);
            k0 = (float) ((int) (b & 0xF) - 8) * __half2float(sc[warp]);
            k1 = (float) ((int) (b >> 4) - 8) * __half2float(sc[8 + warp]);
            if (tid < 64) {
                const int8_t* kr_q = reinterpret_cast<const int8_t*>(row + 256);
                kr = (float) kr_q[tid] * __half2float(sc[16 + warp]);
            }
        }
        float p = qa0 * k0 + qa1 * k1 + qr * kr;
        float s = block_sum_256(p) * scale;

        float m_new = fmaxf(m, s);
        float e_old = __expf(m - m_new);
        float e_s = __expf(s - m_new);
        l = l * e_old + e_s;
        acc0 = fmaf(acc0, e_old, e_s * k0);
        acc1 = fmaf(acc1, e_old, e_s * k1);
        m = m_new;
    }

    if (tid == 0) {
        split_m[sp_off] = m;
        split_l[sp_off] = l;
    }
    split_o[sp_off * 512 + tid] = acc0;
    split_o[sp_off * 512 + tid + 256] = acc1;
}

/// Multi-query Split-K parallel MLA attention for 2 <= T <= kMaxT over long KV chunks (>= 512 tok):
/// reads and dequantizes each KV row ONCE across all T speculative verify tokens -> ~6-8x less KV bandwidth!
/// Grid: (n_heads, 1, n_splits), Block: 256.
template <KvMode M>
__global__ void __launch_bounds__(256) k_mla_attn_split_qt(
    const float* __restrict__ q_abs, const float* __restrict__ q_rot, const uint8_t* __restrict__ kv_chunk,
    float* __restrict__ split_o, float* __restrict__ split_m, float* __restrict__ split_l, int pos0, int chunk_start,
    int chunk_len, int n_heads, int T, float scale, int n_splits, int noncausal) {
    constexpr size_t kRowBytes = kv_row_bytes_for(M);
    __shared__ half sm_q[kMaxT][576];
    __shared__ float sm_dot[kMaxT][8];
    __shared__ float sm_m[kMaxT], sm_l[kMaxT], sm_eold[kMaxT], sm_es[kMaxT];

    const int h = blockIdx.x;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int max_kv_all = noncausal ? (pos0 + T - 1) : (pos0 + T - 1);
    const int valid_end = min(chunk_len, max_kv_all - chunk_start + 1);
    const int per = (chunk_len + n_splits - 1) / n_splits;
    const int tk0 = sp * per;
    const int tk1 = min(tk0 + per, valid_end);

    if (tk0 >= tk1) {
        if (tid < T) {
            const size_t sp_off = ((size_t) tid * n_heads + h) * (size_t) n_splits + (size_t) sp;
            split_m[sp_off] = -1e30f;
            split_l[sp_off] = 0.0f;
        }
        return;
    }

    for (int q = 0; q < T; ++q) {
        const size_t q_off = (size_t) q * n_heads + h;
        float qa0 = q_abs[q_off * 512 + tid];
        float qa1 = q_abs[q_off * 512 + tid + 256];
        if constexpr (M == KV_K4V4) {
            qa0 = warp_wht32(qa0);
            qa1 = warp_wht32(qa1);
        }
        sm_q[q][tid] = __float2half(qa0);
        sm_q[q][tid + 256] = __float2half(qa1);
        if (tid < 64) sm_q[q][512 + tid] = __float2half(q_rot[q_off * 64 + tid]);
    }
    if (tid < T) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc0[kMaxT], acc1[kMaxT];
#pragma unroll
    for (int q = 0; q < kMaxT; ++q) {
        acc0[q] = 0.0f;
        acc1[q] = 0.0f;
    }

    for (int tk = tk0; tk < tk1; ++tk) {
        const uint8_t* row = kv_chunk + (size_t) tk * kRowBytes;
        float k0, k1, kr = 0.0f;
        if constexpr (M == KV_F16) {
            const half* kv = reinterpret_cast<const half*>(row);
            k0 = __half2float(kv[tid]);
            k1 = __half2float(kv[tid + 256]);
            if (tid < 64) kr = __half2float(kv[512 + tid]);
        } else if constexpr (M == KV_INT8 || M == KV_K8V4) {
            const int8_t* kv = reinterpret_cast<const int8_t*>(row);
            const half* sc = reinterpret_cast<const half*>(row + 576);
            k0 = (float) kv[tid] * __half2float(sc[warp]);
            k1 = (float) kv[tid + 256] * __half2float(sc[8 + warp]);
            if (tid < 64) kr = (float) kv[512 + tid] * __half2float(sc[16 + warp]);
        } else {   // KV_K4V4
            const uint8_t b = row[tid];
            const half* sc = reinterpret_cast<const half*>(row + 320);
            k0 = (float) ((int) (b & 0xF) - 8) * __half2float(sc[warp]);
            k1 = (float) ((int) (b >> 4) - 8) * __half2float(sc[8 + warp]);
            if (tid < 64) {
                const int8_t* kr_q = reinterpret_cast<const int8_t*>(row + 256);
                kr = (float) kr_q[tid] * __half2float(sc[16 + warp]);
            }
        }

        for (int q = 0; q < T; ++q) {
            float p = fmaf(__half2float(sm_q[q][tid]), k0, __half2float(sm_q[q][tid + 256]) * k1);
            if (tid < 64) p = fmaf(__half2float(sm_q[q][512 + tid]), kr, p);
            p = warp_sum(p);
            if (lane == 0) sm_dot[q][warp] = p;
        }
        __syncthreads();

        const int kv_pos = chunk_start + tk;
        if (tid < T) {
            const int q = tid;
            if (noncausal || kv_pos <= pos0 + q) {
                float s = (sm_dot[q][0] + sm_dot[q][1] + sm_dot[q][2] + sm_dot[q][3] +
                           sm_dot[q][4] + sm_dot[q][5] + sm_dot[q][6] + sm_dot[q][7]) * scale;
                float m_old = sm_m[q];
                float m_new = fmaxf(m_old, s);
                float e_old = __expf(m_old - m_new);
                float e_s = __expf(s - m_new);
                sm_m[q] = m_new;
                sm_l[q] = sm_l[q] * e_old + e_s;
                sm_eold[q] = e_old;
                sm_es[q] = e_s;
            } else {
                sm_eold[q] = 1.0f;
                sm_es[q] = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int q = 0; q < kMaxT; ++q) {
            if (q < T) {
                const float e_old = sm_eold[q];
                const float e_s = sm_es[q];
                acc0[q] = fmaf(acc0[q], e_old, e_s * k0);
                acc1[q] = fmaf(acc1[q], e_old, e_s * k1);
            }
        }
        __syncthreads();
    }

    for (int q = 0; q < T; ++q) {
        const size_t sp_off = ((size_t) q * n_heads + h) * (size_t) n_splits + (size_t) sp;
        if (tid == 0) {
            split_m[sp_off] = sm_m[q];
            split_l[sp_off] = sm_l[q];
        }
        split_o[sp_off * 512 + tid] = acc0[q];
        split_o[sp_off * 512 + tid + 256] = acc1[q];
    }
}

/// Merge `n_splits` online-softmax partials into `(state_m, state_l, o_lat)`. Grid: (n_heads, T), Block: 256.
template <KvMode M>
__global__ void k_mla_split_combine(const float* __restrict__ split_o, const float* __restrict__ split_m,
                                    const float* __restrict__ split_l, float* __restrict__ o_lat,
                                    float* __restrict__ state_m, float* __restrict__ state_l, int n_heads, int n_splits,
                                    int init_state, int finalize_state) {
    const int h = blockIdx.x;
    const int tq = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t q_off = (size_t) tq * n_heads + h;

    float m_all = init_state ? -1e30f : state_m[q_off];
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t sp_off = q_off * (size_t) n_splits + (size_t) sp;
        if (split_l[sp_off] > 0.0f) m_all = fmaxf(m_all, split_m[sp_off]);
    }

    float l_all = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    if (!init_state && state_l[q_off] > 0.0f) {
        float w = __expf(state_m[q_off] - m_all);
        l_all = state_l[q_off] * w;
        acc0 = o_lat[q_off * 512 + tid] * w;
        acc1 = o_lat[q_off * 512 + tid + 256] * w;
    }
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t sp_off = q_off * (size_t) n_splits + (size_t) sp;
        float ls = split_l[sp_off];
        if (ls > 0.0f) {
            float w = __expf(split_m[sp_off] - m_all);
            l_all += ls * w;
            acc0 = fmaf(split_o[sp_off * 512 + tid], w, acc0);
            acc1 = fmaf(split_o[sp_off * 512 + tid + 256], w, acc1);
        }
    }

    if (finalize_state) {
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float out0 = acc0 * inv_l;
        float out1 = acc1 * inv_l;
        if constexpr (M == KV_K4V4) {
            out0 = warp_wht32(out0);
            out1 = warp_wht32(out1);
        }
        o_lat[q_off * 512 + tid] = out0;
        o_lat[q_off * 512 + tid + 256] = out1;
    } else {
        if (tid == 0) {
            state_m[q_off] = m_all;
            state_l[q_off] = l_all;
        }
        o_lat[q_off * 512 + tid] = acc0;
        o_lat[q_off * 512 + tid + 256] = acc1;
    }
}

/// GigaChat4 router for T tokens with optional VRAM route_prior: Grid = T, Block = 256.
__global__ void k_gc4_router(const float* __restrict__ x, const float* __restrict__ w,
                             const float* __restrict__ bias, const uint8_t* __restrict__ vram_mask,
                             int32_t* __restrict__ top_idx, float* __restrict__ top_w, int n_embd, int n_exp,
                             int top_k, float route_scale, float route_prior) {
    __shared__ float scores[256];
    __shared__ float choice[256];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xt = x + (size_t) t * n_embd;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    for (int e = warp; e < n_exp; e += n_warps) {
        const float* we = w + (size_t) e * n_embd;
        float acc = 0.0f;
        for (int i = lane; i < n_embd; i += 32) acc = fmaf(xt[i], we[i], acc);
        float logit = warp_sum(acc);
        if (lane == 0) {
            float sc = 1.0f / (1.0f + __expf(-logit));
            scores[e] = sc;
            float pr = (route_prior != 0.0f && vram_mask && vram_mask[e]) ? route_prior : 0.0f;
            choice[e] = sc + bias[e] + pr;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t* oi = top_idx + t * top_k;
        float* ow = top_w + t * top_k;
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best = 0;
            float best_v = -1e30f;
            for (int e = 0; e < n_exp; ++e) {
                if (choice[e] > best_v) {
                    best_v = choice[e];
                    best = e;
                }
            }
            choice[best] = -1e30f;
            oi[k] = best;
            ow[k] = scores[best];
            sum += scores[best];
        }
        float inv = route_scale / (sum + 1e-20f);
        for (int k = 0; k < top_k; ++k) ow[k] *= inv;
    }
}

__global__ void k_softcap(float* __restrict__ logits, float cap, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) logits[i] = cap * tanhf(logits[i] / cap);
}

__global__ void k_f32_to_f16(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        half h = __float2half(src[i]);
        dst[i] = *reinterpret_cast<const uint16_t*>(&h);
    }
}

/// Gather `nt` float32 rows from `src` by `tok_idx[0..nt-1]` and convert to FP16 `dst [nt, D]`.
/// Grid: (D / 256, nt), Block: 256.
__global__ void k_gather_f32_to_f16(const float* __restrict__ src, const int32_t* __restrict__ tok_idx,
                                    uint16_t* __restrict__ dst, int D) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (ch < D) {
        half h = __float2half(src[(size_t) tok_idx[r] * D + ch]);
        dst[(size_t) r * D + ch] = *reinterpret_cast<const uint16_t*>(&h);
    }
}

/// Fused SwiGLU + clamp on fused [nt, 2 * n_ff] gate|up output -> FP16 [nt, n_ff]. Grid: (n_ff / 256, nt), Block: 256.
__global__ void k_swiglu_split_to_f16(const float* __restrict__ gu, uint16_t* __restrict__ out_f16, int n_ff,
                                      float limit) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c < n_ff) {
        const float* row = gu + (size_t) r * (2 * n_ff);
        float g = row[c];
        float u = row[n_ff + c];
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fmaxf(-limit, fminf(limit, u));
        }
        half h = __float2half((g / (1.0f + __expf(-g))) * u);
        out_f16[(size_t) r * n_ff + c] = *reinterpret_cast<const uint16_t*>(&h);
    }
}

/// Direct weighted row accumulation for 2048-tok MoE prefill: `dst[tok_idx[r]] += weights[r] * src[r]`.
/// All `tok_idx[0..rc-1]` for a single expert are distinct -> 100% race-free, ZERO `d_moe_parts` needed!
/// Grid: (D / 256, rc), Block: 256.
__global__ void k_accum_weighted_rows(float* __restrict__ dst, const float* __restrict__ src,
                                      const int32_t* __restrict__ tok_idx, const float* __restrict__ weights, int D) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (ch < D) {
        dst[(size_t) tok_idx[r] * D + ch] = fmaf(weights[r], src[(size_t) r * D + ch],
                                                 dst[(size_t) tok_idx[r] * D + ch]);
    }
}

/// Scatter contiguous CPU expert output rows into `d_moe_parts[dst[i]]`: Grid = (n_embd / 256, n_rows), Block = 256.
__global__ void k_scatter_rows(float* __restrict__ dst_parts, const float* __restrict__ src_rows,
                               const int32_t* __restrict__ dst_idx, int n_embd) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (ch < n_embd) {
        dst_parts[(size_t) dst_idx[r] * n_embd + ch] = src_rows[(size_t) r * n_embd + ch];
    }
}

/// GPU greedy argmax over 1 logit row (128256 floats) -> avoids 512 KB D2H copy per draft step!
__global__ void k_argmax_f32(const float* __restrict__ x, int32_t* __restrict__ out_id, int n) {
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    const int tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, o, 32);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, o, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((tid & 31) == 0) {
        sm_v[tid >> 5] = best_v;
        sm_i[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sm_v[0];
        int32_t bi = sm_i[0];
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi)) {
                bv = sm_v[w];
                bi = sm_i[w];
            }
        }
        *out_id = bi;
    }
}

void mmvq_dispatch(int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                   cudaStream_t st) {
    if (ncols >= 4 && K::dense_i8_tc_type_ok(ggml_type) &&
        K::dense_i8_tc_mmvq(ggml_type, w, x_q8_1, y, n_in, n_out, ncols, st)) {
        return;
    }
    switch (ggml_type) {
    case 12: K::native_q4_k_mmvq(w, x_q8_1, y, n_in, n_out, ncols, st); break;
    case 14: K::native_q6_k_mmvq(w, x_q8_1, y, n_in, n_out, ncols, st); break;
    case 6:  K::native_q5_0_mmvq(w, x_q8_1, y, n_in, n_out, ncols, st); break;
    case 8:  K::native_q8_0_mmvq(w, x_q8_1, y, n_in, n_out, ncols, st); break;
    case 13: K::native_q5_k_mmvq(w, x_q8_1, y, n_in, n_out, ncols, st); break;
    case 11: K::native_q3_k_mmvq(w, x_q8_1, y, n_in, n_out, ncols, st); break;
    case 2:  K::native_q4_0_mmvq(w, x_q8_1, y, n_in, n_out, ncols, st); break;
    case 20: K::native_iq4_nl_mmvq(w, x_q8_1, y, n_in, n_out, ncols, st); break;
    case 23: K::native_iq4_xs_mmvq(w, x_q8_1, y, n_in, n_out, ncols, st); break;
    default:
        std::fprintf(stderr, "strata-gc4: unsupported dense quant type %d (%s)\n", ggml_type,
                     strata::ggml_type_name((uint32_t) ggml_type));
        std::exit(1);
    }
}

struct DevTensor {
    void* ptr = nullptr;
    int type = -1;
    size_t bytes = 0;
};

struct GatedNormW {
    float* w = nullptr;
    float* gate_up = nullptr;
    float* gate_down = nullptr;
};

struct LayerW {
    bool is_gdn = true;
    bool is_moe = true;
    int mla_idx = -1;
    int gdn_idx = -1;

    GatedNormW attn_norm, post_attn_norm, ffn_norm, post_ffw_norm;

    // GDN weights
    DevTensor attn_qkv, attn_gate, ssm_alpha, ssm_beta, ssm_out;
    float* ssm_a = nullptr;
    float* ssm_dt = nullptr;
    float* ssm_conv = nullptr;
    float* ssm_norm = nullptr;

    // MLA weights
    DevTensor q_a, q_b, kv_a_mqa, mla_gate, attn_output;
    half* k_b_f16 = nullptr;   // [32, 512, 128] FP16
    half* v_b_f16 = nullptr;   // [32, 128, 512] FP16
    GatedNormW q_a_norm, kv_a_norm;

    // Dense FFN (layer 0 and MTP layer 32)
    DevTensor ffn_gate, ffn_up, ffn_down;

    // MoE layers 1..31
    DevTensor shexp_gate, shexp_up, shexp_down;
    float* router_w = nullptr;
    float* router_bias = nullptr;
    K::NativeExpertLayout exp_layout{};
#if defined(STRATA_GC4_CPU_POOL)
    CPU::NativeFmt cpu_fmt{};
#endif
    std::vector<uint64_t> vram_ptrs;
    std::vector<const uint8_t*> host_ptrs;
    uint8_t* d_vram_mask = nullptr;   // [n_experts] 1 if resident in VRAM, 0 otherwise (for route_prior)
    // Dynamic LRU VRAM expert cache state (self-adapts to RU / EN / code domains on the fly!)
    int n_vram_slots = 0;
    uint8_t* d_vram_slab = nullptr;
    std::vector<int> slot_exp;        // [n_vram_slots] -> expert currently in slot s
    std::vector<int> exp_slot;        // [n_experts] -> slot s, or -1 if RAM-only
    std::vector<uint64_t> slot_lru;   // [n_vram_slots] -> last-used tick
    uint64_t lru_clock = 0;
    uint8_t h_vram_mask[192] = {};
    cudaEvent_t ev_layer_done = nullptr;
};

struct KvTier {
    uint8_t* d_vram = nullptr;   // [kv_res * kv_row_bytes] in VRAM
    uint8_t* h_ram = nullptr;    // [(max_ctx - kv_res) * kv_row_bytes] in pinned host RAM (nullptr if max_ctx <= kv_res)
};

struct MtpW {
    bool loaded = false;
    GatedNormW enorm, hnorm, shared_head_norm;
    DevTensor eh_proj;
    DevTensor shared_head_head;
    LayerW blk;          // blk.32 (MLA + dense 8192 FFN)
    KvTier kv;
};

struct DflashConvW {
    float* base = nullptr;    // [2, 2, 2560] F32
    DevTensor proj;           // [640, 2560] Q8_0
};

struct DflashLayerW {
    GatedNormW input_norm, post_self_attn_norm, ffn_norm, post_ffw_norm;
    DflashConvW attn_conv, mlp_conv;
    LayerW mla_ffn;           // reuses LayerW's MLA + dense FFN fields
};

struct Dflash2W {
    static constexpr int kLayers = 5;
    static constexpr int kBlock = 8;
    static constexpr int kSlots = 7;
    static constexpr int kTopK = 16;
    static constexpr int kRank = 256;
    static constexpr int32_t kMaskTok = 128016;
    bool loaded = false;
    int depth = 7;
    std::unique_ptr<strata::GgufFile> file;   // kept open so host codebooks stay zero-copy mmapped (0 MiB VRAM!)
    DevTensor fc;                             // [2560, 12800]
    GatedNormW hidden_norm, output_norm;
    DevTensor selector_proj;                  // [256, 2560]
    const uint16_t* h_pred_cb = nullptr;      // [vocab, 256] F16 in host RAM
    const uint16_t* h_succ_cb = nullptr;      // [vocab, 256] F16 in host RAM
    DflashLayerW layers[kLayers];
    KvTier kv[kLayers];
};

inline float f16_to_f32_host(uint16_t h) {
    uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            e = 1;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            u = s | ((e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

struct Gc4Engine {
    int n_embd = 2560;
    int n_layers = 32;
    int vocab_size = 128256;
    int n_ff_dense = 8192;
    int n_ff_moe = 768;
    int n_experts = 192;
    int top_k = 8;
    int norm_rank = 16;
    int n_heads = 32;
    int q_lora = 1536;
    int kv_lora = 512;
    int qk_nope = 128;
    int qk_rope = 64;
    int v_dim = 128;
    int gdn_hk = 16;
    int gdn_hv = 32;
    int gdn_dk = 128;
    int gdn_dv = 128;
    int max_ctx = 131072;
    int kv_res = 16384;
    int eos_id = 2;
    int spec_k = 0;

    float rms_eps = 1e-6f;
    float norm_gate_weight = 2.0f;
    float route_scale = 2.5f;
    float swiglu_limit = 10.0f;
    float logit_softcap = 30.0f;
    float alpha_q = 1.0f;
    float alpha_kv = 1.0f;
    float attn_scale = 1.0f;
    float pcie_frac = 0.45f;
    float route_prior = 0.0f;
    bool exact_mmvq = false;

    cudaStream_t st = nullptr;
    cudaStream_t st_dma = nullptr;
    cudaEvent_t ev_route = nullptr;
    cudaEvent_t ev_dma_lru = nullptr;
    cudaEvent_t ev_dma[2] = {nullptr, nullptr};
    cudaEvent_t ev_dma_free[2] = {nullptr, nullptr};
    std::vector<void*> gpu_allocs;
    std::vector<std::pair<uint8_t*, bool>> host_expert_slabs;
    uint64_t exp_counts[32][192] = {};

    std::unique_ptr<strata::GgufFile> model_file;
    const uint8_t* h_tok_embd_raw = nullptr;   // kept in mmapped host RAM (-180 MiB VRAM!)
    int tok_embd_type = -1;
    size_t embd_row_bytes = 0;
    uint8_t* d_embd_tmp = nullptr;             // [kMaxT * embd_row_bytes] tiny VRAM staging
    uint8_t* h_embd_tmp = nullptr;             // [kMaxT * embd_row_bytes] pinned host staging
    int32_t* d_seq_idx = nullptr;              // [0, 1, ..., kMaxT - 1]
    DevTensor lm_head;
    GatedNormW output_norm;
    float* d_inv_freq = nullptr;

    std::vector<LayerW> layers;
    MtpW mtp;
    Dflash2W dflash2;

    // Control vector (Strata-compatible GGUF `direction.<l>` + optional 2D `direction2.<l>`)
    int cvec_mode = 0;            // 0 = project, 1 = add
    int cvec_first = 1, cvec_last = 31;
    float cvec_base_scale = 0.0f; // base scale from CLI (--control-vector-scaled)
    float cvec_scale = 0.0f;      // active effective scale = cvec_base_scale * frac
    float* d_cvec_scale = nullptr;// device float read directly by k_cvec_apply (CUDA Graph-safe!)
    std::vector<half*> d_cvec1;    // [n_layers] F16 directions (half the bytes of F32)
    std::vector<half*> d_cvec2;    // [n_layers] (optional 2nd orthonormal basis vector), also F16

    // Multi-turn pinned host GDN prefix cache + live KV token ledger
    struct GdnCheckpoint {
        int pos = 0;
        uint64_t stamp = 0;
        std::vector<int32_t> toks;
        float* h_conv = nullptr;   // pinned [n_gdn * 8192 * 3]
        float* h_ssm = nullptr;    // pinned [n_gdn * gdn_hv * gdn_dk * gdn_dv]
    };
    static constexpr int kMaxCkpts = 6;
    std::vector<GdnCheckpoint> ckpts;
    std::vector<int32_t> kv_toks;
    uint64_t ckpt_clock = 0;

    // Hidden-state capture for --dump-hidden-mean
    bool capture_hidden = false;
    std::vector<float> captured_hidden; // [n_layers * n_embd] at last prompt token

    // Recurrent & 2-tier streaming KV state
    KvMode kv_mode = KV_INT8;
    size_t kv_row_bytes = kv_row_bytes_for(KV_INT8);
    KvMode df_kv_mode = KV_INT8;          // DFlash2 keeps >= int8 KV (recovers +3-5% draft acceptance!)
    size_t df_kv_row_bytes = kv_row_bytes_for(KV_INT8);
    int df_kv_res = 16384;                // capped at min(kv_res, 16384) -> saves ~9.5 MiB VRAM vs 32K k4v4!
    int n_gdn = 0, n_mla = 0;
    std::vector<float*> d_conv_hist;      // [n_gdn], 8192 * 3 floats
    std::vector<float*> d_ssm_state;      // [n_gdn], 32 * 128 * 128 floats
    std::vector<KvTier> kv_tiers;         // [n_mla], VRAM [0..kv_res) + pinned RAM [kv_res..max_ctx)
    static constexpr int kKvStageToks = 4096;
    uint8_t* d_kv_stage = nullptr;        // [kKvStageToks * max(kv_row_bytes, df_kv_row_bytes)]
    uint8_t* d_kv_spill_tmp = nullptr;    // [kPrefillT * max(kv_row_bytes, df_kv_row_bytes)]
    float* d_mla_m = nullptr;
    float* d_mla_l = nullptr;

    // 1-slot pre-verify GDN rollback snapshot + replay inputs (54 MiB total for ANY spec depth!)
    std::vector<int> gdn_layer_idx;
    std::vector<float*> d_conv_snap;
    std::vector<float*> d_ssm_snap;
    std::vector<float*> d_gdn_raw_qkv;
    std::vector<float*> d_gdn_gb_hist;

    // Double-buffered DMA staging in VRAM (2 banks x 8 experts = exact same 52.8 MiB VRAM, 100% DMA/compute overlap!)
    static constexpr int kDmaBankExperts = 8;
    uint8_t* d_pcie_stage[2] = {nullptr, nullptr};
    size_t expert_blob_bytes = 0;

    // DFlash2 GPU & pinned host scratch
    float* d_df_taps = nullptr;            // kAttnT * 5 * 2560 (6.4 MiB VRAM)
    float* h_df_taps_layer[5] = {};        // pinned [kPrefillT * 2560] per tap layer for T > kAttnT (0 MiB VRAM!)
    float* h_df_taps_chunk = nullptr;      // pinned [kAttnT * 5 * 2560] for H2D staging into d_df_taps
    float* d_df_x = nullptr;               // 8 * 2560
    float* d_df_conv_in = nullptr;         // 8 * 2560
    float* d_df_delta = nullptr;           // 8 * 640
    int32_t* d_df_cand_ids = nullptr;      // 7 * 16
    float* d_df_cand_vals = nullptr;       // 7 * 16
    float* d_df_sel_proj = nullptr;        // 7 * 256
    int32_t* h_df_cand_ids = nullptr;      // pinned 7 * 16
    float* h_df_cand_vals = nullptr;       // pinned 7 * 16
    float* h_df_sel_proj = nullptr;        // pinned 7 * 256

    // Captured CUDA Graphs for steady-state verify window (T_graph = dflash2.depth + 1)
    int graph_T = 0;
    bool graphs_captured = false;
    std::vector<cudaGraphExec_t> g_gdn_verify;     // [n_layers] GDN block + snapshot (save_gdn_snaps=true)
    std::vector<cudaGraphExec_t> g_moe_router;     // [n_layers] ffn_norm + q8 + router + 2 D2H
    std::vector<cudaGraphExec_t> g_moe_shexp;      // [n_layers] shexp + quantize_q8_1_rows
    std::vector<cudaGraphExec_t> g_post_ffn;       // [n_layers] post_ffw_norm + add_vec + cvec + copy_tap

    // Batched scratch buffers on GPU (kPrefillT=2048 MoE direct-accum; kAttnT=128 Attn/FFN sub-chunks!)
    int32_t* d_toks = nullptr;         // kPrefillT
    int32_t* d_argmax = nullptr;       // 1
    float* d_x = nullptr;              // kPrefillT * 2560 (20 MiB)
    float* d_h = nullptr;              // kPrefillT * 2560 (20 MiB)
    float* d_out = nullptr;            // kPrefillT * 2560 (20 MiB; also accumulates MoE directly during prefill!)
    float* d_shared = nullptr;         // kMaxT * 2560 (80 KB, decode/verify only)
    float* d_qkv_conv = nullptr;       // kMaxT * 8192
    float* d_alpha = nullptr;          // kAttnT * 32
    float* d_beta = nullptr;           // kAttnT * 32
    float* d_gdn_gb = nullptr;         // kAttnT * 64
    float* d_kv_raw = nullptr;         // kAttnT * 576
    float* d_c_kv = nullptr;           // kAttnT * 512
    float* d_q_lat = nullptr;          // kAttnT * 1536
    float* d_logits = nullptr;         // kMaxT * vocab_size
    float* d_mtp_eh = nullptr;         // 5120
    float* d_mtp_h = nullptr;          // 2560
    float* d_last_h = nullptr;         // kPrefillT * 2560 (allocated only when mtp.loaded!)
    uint16_t* d_f16_act = nullptr;     // kAttnT * 12800 (for dense_i8_tc_prefill)
    void* d_q8 = nullptr;              // max(native_q8_1, dense_i8_tc_prefill scratch)
    size_t d_q8_bytes = 0;

    // Shared work arena (~38.1 MiB total; Attn never overlaps FFN/MoE!)
    uint8_t* d_arena = nullptr;
    float* d_qkv = nullptr;            // kAttnT * 8192 (4 MiB)
    float* d_z = nullptr;              // kAttnT * 4096 (2 MiB)
    float* d_gdn_y = nullptr;          // kAttnT * 4096 (2 MiB)
    float* d_q_full = nullptr;         // kAttnT * 6144 (3 MiB)
    float* d_q_nope = nullptr;         // kAttnT * 4096 (2 MiB)
    float* d_q_rot = nullptr;          // kAttnT * 2048 (1 MiB)
    float* d_q_abs = nullptr;          // kAttnT * 16384 (8 MiB)
    float* d_o_lat = nullptr;          // kAttnT * 16384 (8 MiB)
    float* d_split_o = nullptr;        // kMaxT * 32 * kMaxKvSplits * 512 (8 MiB)
    float* d_split_m = nullptr;        // kMaxT * 32 * kMaxKvSplits
    float* d_split_l = nullptr;        // kMaxT * 32 * kMaxKvSplits
    // FFN / MoE overlay on d_arena:
    float* d_ff_g = nullptr;           // kAttnT * 8192 (4 MiB)
    float* d_ff_u = nullptr;           // kAttnT * 8192 (4 MiB)
    float* d_ff_h = nullptr;           // kAttnT * 8192 (4 MiB)
    float* d_moe_parts = nullptr;      // kMaxT * 8 * 2560 (0.64 MiB, decode/verify only!)
    float* d_cpu_parts_tmp = nullptr;  // kMaxT * 8 * 2560 (0.64 MiB, decode/verify only!)
    uint16_t* d_exp_x_f16 = nullptr;   // 256 * 2560 (1.25 MiB, prefill INT8 TC MoE)
    float* d_exp_gu_f32 = nullptr;     // 256 * 1536 (1.5 MiB)
    uint16_t* d_exp_h_f16 = nullptr;   // 256 * 768 (0.375 MiB)
    float* d_exp_out_f32 = nullptr;    // 256 * 2560 (2.5 MiB)

    // MoE GPU scratch (decode/verify up to kMaxT*8 = 64 entries; prefill up to kPrefillT*8 = 16384 routed pairs!)
    static constexpr int kMaxEntries = kPrefillT * 8;
    static constexpr int kMaxDecEntries = kMaxT * 8;
    static constexpr int kMaxWaves = 32;
    int32_t* d_top_idx = nullptr;
    float* d_top_w = nullptr;
    unsigned long long* d_grp_ptr = nullptr;
    int32_t* d_grp_start = nullptr;
    int32_t* d_n_groups = nullptr;     // kMaxWaves slots
    int32_t* d_ent_dst = nullptr;
    int32_t* d_ent_tok = nullptr;
    float* d_ent_w = nullptr;          // kMaxEntries (for direct weighted prefill accumulation)
    int32_t* d_cpu_dst = nullptr;
    void* d_moe_scratch = nullptr;     // sized for decode (kMaxDecEntries = 64 -> only 0.4 MiB!)

    // Pinned host staging
    int32_t* h_top_idx = nullptr;
    float* h_top_w = nullptr;
    float* h_x_norm = nullptr;         // kMaxT * 2560 (decode/verify CPU pool only!)
    float* h_cpu_parts = nullptr;      // kMaxDecEntries * 2560
    int32_t* h_cpu_dst = nullptr;      // kMaxDecEntries
    unsigned long long* h_grp_ptr = nullptr;
    int32_t* h_grp_start = nullptr;
    int32_t* h_n_groups = nullptr;     // kMaxWaves
    int32_t* h_ent_dst = nullptr;
    int32_t* h_ent_tok = nullptr;
    float* h_ent_w = nullptr;          // kMaxEntries
    int32_t* h_argmax = nullptr;
    std::vector<float> h_logits;       // kMaxT * vocab_size
    // Heap-allocated CPU MoE scratch (decode/verify only!)
    std::vector<uint8_t> cpu_act_q;    // kMaxT * 4096
    std::vector<float> cpu_ff_buf;     // kMaxDecEntries * 768
    std::vector<uint8_t> cpu_hq_buf;   // kMaxDecEntries * 1024

#if defined(STRATA_GC4_CPU_POOL)
    std::unique_ptr<CPU::ExpertPool> cpu_pool;
#endif

    // Profiling stats
    bool profile = false;
    double prof_attn_ms = 0, prof_gdn_ms = 0, prof_mla_ms = 0, prof_shexp_ms = 0, prof_moe_ms = 0, prof_head_ms = 0,
           prof_mtp_ms = 0, prof_df_obs_ms = 0;
    int64_t prof_vram_hits = 0, prof_pcie_hits = 0, prof_cpu_misses = 0, prof_toks = 0;
    int64_t prof_drafts_proposed = 0, prof_drafts_accepted = 0;

    void* gpu_alloc(size_t bytes) {
        void* p = nullptr;
        CK(cudaMalloc(&p, bytes));
        gpu_allocs.push_back(p);
        return p;
    }

    static size_t tensor_nbytes(const strata::TensorInfo& t) {
        const uint64_t ne = t.elements();
        if (t.type == 0) return (size_t) ne * 4;
        if (t.type == 1 || t.type == 30) return (size_t) ne * 2;
        if (t.shape.empty()) return 0;
        const int64_t row_ne = (int64_t) t.shape[0];
        const size_t n_rows = (size_t) (ne / t.shape[0]);
        return n_rows * K::iq_row_bytes((int) t.type, row_ne);
    }

    DevTensor upload_tensor(const strata::GgufFile& f, const std::string& name) {
        const auto* t = f.find(name);
        if (!t) {
            std::fprintf(stderr, "strata-gc4: missing tensor %s\n", name.c_str());
            std::exit(1);
        }
        DevTensor dt;
        dt.type = (int) t->type;
        dt.bytes = tensor_nbytes(*t);
        dt.ptr = gpu_alloc(dt.bytes);
        CK(cudaMemcpy(dt.ptr, f.tensor_data(*t), dt.bytes, cudaMemcpyHostToDevice));
        return dt;
    }

    float* upload_f32(const strata::GgufFile& f, const std::string& name) {
        DevTensor dt = upload_tensor(f, name);
        if (dt.type != 0) {
            std::fprintf(stderr, "strata-gc4: expected F32 for %s, got %s\n", name.c_str(),
                         strata::ggml_type_name((uint32_t) dt.type));
            std::exit(1);
        }
        return (float*) dt.ptr;
    }

    GatedNormW upload_gated_norm(const strata::GgufFile& f, const std::string& stem) {
        GatedNormW g;
        g.w = upload_f32(f, stem + ".weight");
        g.gate_up = upload_f32(f, stem + "_gate_up.weight");
        g.gate_down = upload_f32(f, stem + "_gate_down.weight");
        return g;
    }

    half* upload_dequant_f16(const strata::GgufFile& f, const std::string& name) {
        const auto* t = f.find(name);
        if (!t) {
            std::fprintf(stderr, "strata-gc4: missing tensor %s\n", name.c_str());
            std::exit(1);
        }
        const size_t raw_bytes = tensor_nbytes(*t);
        const int64_t ne = (int64_t) t->elements();
        void* d_raw = nullptr;
        CK(cudaMalloc(&d_raw, raw_bytes));
        CK(cudaMemcpy(d_raw, f.tensor_data(*t), raw_bytes, cudaMemcpyHostToDevice));
        half* d_f16 = (half*) gpu_alloc((size_t) ne * sizeof(half));
        K::iq_dequant_f16((int) t->type, d_raw, ne, reinterpret_cast<uint16_t*>(d_f16), st);
        CK(cudaStreamSynchronize(st));
        CK(cudaFree(d_raw));
        return d_f16;
    }

    void init_yarn_inv_freq() {
        const float base = 100000.0f, factor = 32.0f, orig_ctx = 32768.0f, beta_fast = 32.0f, beta_slow = 1.0f;
        const int dim = qk_rope;
        const float pi = 3.14159265358979323846f;
        auto find_rot = [&](float n_rot) {
            return (dim * std::log(orig_ctx / (n_rot * 2.0f * pi))) / (2.0f * std::log(base));
        };
        float low = std::max(std::floor(find_rot(beta_fast)), 0.0f);
        float high = std::min(std::ceil(find_rot(beta_slow)), (float) (dim - 1));
        if (std::fabs(low - high) < 1e-3f) high += 1e-3f;

        std::vector<float> inv_freq(dim / 2);
        for (int i = 0; i < dim / 2; ++i) {
            float pos_freq = std::pow(base, (2.0f * i) / (float) dim);
            float ramp = std::min(std::max(((float) i - low) / (high - low), 0.0f), 1.0f);
            inv_freq[i] = (1.0f / (factor * pos_freq)) * ramp + (1.0f / pos_freq) * (1.0f - ramp);
        }
        d_inv_freq = (float*) gpu_alloc(inv_freq.size() * sizeof(float));
        CK(cudaMemcpy(d_inv_freq, inv_freq.data(), inv_freq.size() * sizeof(float), cudaMemcpyHostToDevice));

        const float mscale = 0.1f * 1.0f * std::log(factor) + 1.0f;
        attn_scale = (mscale * mscale) / std::sqrt((float) (qk_nope + qk_rope));
        alpha_q = std::sqrt((float) n_embd / (float) q_lora);
        alpha_kv = std::sqrt((float) n_embd / (float) kv_lora);
    }

    void load_profile_file(const std::string& path) {
        if (path.empty()) return;
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) return;
        size_t got = std::fread(exp_counts, sizeof(exp_counts), 1, fp);
        std::fclose(fp);
        if (got == 1) std::fprintf(stderr, "strata-gc4: loaded expert profile from %s\n", path.c_str());
    }

    void save_profile_file(const std::string& path) const {
        if (path.empty()) return;
        FILE* fp = std::fopen(path.c_str(), "wb");
        if (!fp) return;
        std::fwrite(exp_counts, sizeof(exp_counts), 1, fp);
        std::fclose(fp);
    }

    void load_mla_weights(const strata::GgufFile& f, const std::string& p, LayerW& L) {
        L.q_a = upload_tensor(f, p + "attn_q_a.weight");
        L.q_a_norm = upload_gated_norm(f, p + "attn_q_a_norm");
        L.q_b = upload_tensor(f, p + "attn_q_b.weight");
        L.kv_a_mqa = upload_tensor(f, p + "attn_kv_a_mqa.weight");
        L.kv_a_norm = upload_gated_norm(f, p + "attn_kv_a_norm");
        L.k_b_f16 = upload_dequant_f16(f, p + "attn_k_b.weight");
        L.v_b_f16 = upload_dequant_f16(f, p + "attn_v_b.weight");
        L.mla_gate = upload_tensor(f, p + "attn_gate.weight");
        L.attn_output = upload_tensor(f, p + "attn_output.weight");
    }

    void alloc_kv_tier_for(KvTier& kt, int res_toks, size_t row_bytes) {
        kt.d_vram = (uint8_t*) gpu_alloc((size_t) res_toks * row_bytes);
        if (max_ctx > res_toks) {
            const size_t ram_bytes = (size_t) (max_ctx - res_toks) * row_bytes;
            CK(cudaHostAlloc(&kt.h_ram, ram_bytes, cudaHostAllocDefault));
        }
    }

    void alloc_kv_tier(KvTier& kt) { alloc_kv_tier_for(kt, kv_res, kv_row_bytes); }

    void load_dflash2_weights(const std::string& path, int req_depth) {
        dflash2.file = std::make_unique<strata::GgufFile>(path);
        const auto& df = *dflash2.file;
        auto upload_df_norm = [&](const std::string& stem) -> GatedNormW {
            GatedNormW g;
            g.w = upload_f32(df, stem + ".weight");
            g.gate_up = upload_f32(df, stem + ".gate_up_projection.weight");
            g.gate_down = upload_f32(df, stem + ".gate_down_projection.weight");
            return g;
        };
        auto upload_df_conv = [&](const std::string& stem) -> DflashConvW {
            DflashConvW c;
            c.base = upload_f32(df, stem + ".base_kernel");
            c.proj = upload_tensor(df, stem + ".kernel_projection.weight");
            return c;
        };
        dflash2.fc = upload_tensor(df, "fc.weight");
        dflash2.hidden_norm = upload_df_norm("hidden_norm");
        dflash2.output_norm = upload_df_norm("norm");
        dflash2.selector_proj = upload_tensor(df, "candidate_selector.hidden_projection.weight");

        const auto* t_pred = df.find("candidate_selector.predecessor_codebook");
        const auto* t_succ = df.find("candidate_selector.successor_codebook");
        if (!t_pred || !t_succ || t_pred->type != 1 || t_succ->type != 1) {
            std::fprintf(stderr, "strata-gc4: missing/invalid F16 DFlash2 selector codebooks in %s\n", path.c_str());
            std::exit(1);
        }
        dflash2.h_pred_cb = reinterpret_cast<const uint16_t*>(df.tensor_data(*t_pred));
        dflash2.h_succ_cb = reinterpret_cast<const uint16_t*>(df.tensor_data(*t_succ));

        for (int i = 0; i < Dflash2W::kLayers; ++i) {
            auto& DL = dflash2.layers[i];
            std::string p = "layers." + std::to_string(i) + ".";
            DL.input_norm = upload_df_norm(p + "input_layernorm");
            DL.post_self_attn_norm = upload_df_norm(p + "post_self_attn_layernorm");
            DL.ffn_norm = upload_df_norm(p + "post_attention_layernorm");
            DL.post_ffw_norm = upload_df_norm(p + "post_feedforward_layernorm");
            DL.attn_conv = upload_df_conv(p + "attention_conv");
            DL.mlp_conv = upload_df_conv(p + "mlp_conv");

            auto& M = DL.mla_ffn;
            M.is_gdn = false;
            M.is_moe = false;
            std::string a = p + "self_attn.";
            M.q_a = upload_tensor(df, a + "q_a_proj.weight");
            M.q_a_norm = upload_df_norm(a + "q_a_layernorm");
            M.q_b = upload_tensor(df, a + "q_b_proj.weight");
            M.kv_a_mqa = upload_tensor(df, a + "kv_a_proj_with_mqa.weight");
            M.kv_a_norm = upload_df_norm(a + "kv_a_layernorm");
            M.k_b_f16 = (half*) upload_tensor(df, a + "k_b.weight").ptr;
            M.v_b_f16 = (half*) upload_tensor(df, a + "v_b.weight").ptr;
            M.mla_gate = upload_tensor(df, a + "gate_proj.weight");
            M.attn_output = upload_tensor(df, a + "o_proj.weight");
            M.ffn_gate = upload_tensor(df, p + "mlp.gate_proj.weight");
            M.ffn_up = upload_tensor(df, p + "mlp.up_proj.weight");
            M.ffn_down = upload_tensor(df, p + "mlp.down_proj.weight");
            alloc_kv_tier_for(dflash2.kv[i], df_kv_res, df_kv_row_bytes);
        }
        dflash2.depth = std::min(std::max(req_depth, 1), Dflash2W::kSlots);
        dflash2.loaded = true;
    }

    void load(const std::string& gguf_path, int vram_reserve_mib, int ctx_limit, int kv_resident_limit, int req_spec_k,
              KvMode req_kv_mode = KV_INT8, const std::string& dflash2_path = "", int dflash2_depth = 7,
              const std::string& profile_path = "") {
        auto t0 = Clock::now();
        K::native_mmvq_set_multi_exact(exact_mmvq);
        CK(cudaStreamCreate(&st));
        CK(cudaStreamCreate(&st_dma));
        CK(cudaEventCreateWithFlags(&ev_route, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_dma_lru, cudaEventDisableTiming));
        for (int b = 0; b < 2; ++b) {
            CK(cudaEventCreateWithFlags(&ev_dma[b], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&ev_dma_free[b], cudaEventDisableTiming));
        }
        max_ctx = ctx_limit;
        kv_res = std::min(std::max(kv_resident_limit, 1), max_ctx);
        kv_mode = req_kv_mode;
        kv_row_bytes = kv_row_bytes_for(kv_mode);
        df_kv_mode = (kv_mode == KV_F16) ? KV_F16 : KV_INT8;
        df_kv_row_bytes = kv_row_bytes_for(df_kv_mode);
        df_kv_res = std::min(kv_res, 16384);
        spec_k = dflash2_path.empty() ? std::min(std::max(req_spec_k, 0), kMaxT - 1) : 0;
        load_profile_file(profile_path);

        model_file = std::make_unique<strata::GgufFile>(gguf_path);
        const strata::GgufFile& f = *model_file;
        const auto* arch_mv = f.get("general.architecture");
        if (!arch_mv || arch_mv->s != "gigachat4") {
            std::fprintf(stderr, "strata-gc4: expected architecture gigachat4, got %s\n",
                         arch_mv ? arch_mv->s.c_str() : "(none)");
            std::exit(1);
        }
        if (const auto* mv = f.get("tokenizer.ggml.eos_token_id")) eos_id = (int) mv->u;

        init_yarn_inv_freq();

        // 1. Embeddings (kept in mmapped host RAM -> saves ~180 MiB VRAM!) & LM head (VRAM)
        {
            const auto* te = f.find("token_embd.weight");
            if (!te) { std::fprintf(stderr, "strata-gc4: missing token_embd.weight\n"); std::exit(1); }
            tok_embd_type = (int) te->type;
            embd_row_bytes = K::iq_row_bytes(tok_embd_type, n_embd);
            h_tok_embd_raw = f.tensor_data(*te);
            d_embd_tmp = (uint8_t*) gpu_alloc((size_t) kPrefillT * embd_row_bytes);
            CK(cudaMallocHost(&h_embd_tmp, (size_t) kPrefillT * embd_row_bytes));
            int32_t seq[kPrefillT];
            for (int i = 0; i < kPrefillT; ++i) seq[i] = i;
            d_seq_idx = (int32_t*) gpu_alloc((size_t) kPrefillT * sizeof(int32_t));
            CK(cudaMemcpy(d_seq_idx, seq, sizeof(seq), cudaMemcpyHostToDevice));
        }
        lm_head = upload_tensor(f, "output.weight");
        output_norm = upload_gated_norm(f, "output_norm");

        // 2. Dense layer weights (32 decoder layers)
        layers.resize(n_layers);
        for (int l = 0; l < n_layers; ++l) {
            auto& L = layers[l];
            std::string p = "blk." + std::to_string(l) + ".";
            L.is_gdn = (l % 4 != 3);
            L.is_moe = (l >= 1);

            L.attn_norm = upload_gated_norm(f, p + "attn_norm");
            L.post_attn_norm = upload_gated_norm(f, p + "post_attention_norm");
            L.ffn_norm = upload_gated_norm(f, p + "ffn_norm");
            L.post_ffw_norm = upload_gated_norm(f, p + "post_ffw_norm");

            if (L.is_gdn) {
                L.gdn_idx = n_gdn++;
                gdn_layer_idx.push_back(l);
                L.attn_qkv = upload_tensor(f, p + "attn_qkv.weight");
                L.attn_gate = upload_tensor(f, p + "attn_gate.weight");
                L.ssm_alpha = upload_tensor(f, p + "ssm_alpha.weight");
                L.ssm_beta = upload_tensor(f, p + "ssm_beta.weight");
                L.ssm_out = upload_tensor(f, p + "ssm_out.weight");
                L.ssm_a = upload_f32(f, p + "ssm_a");
                L.ssm_dt = upload_f32(f, p + "ssm_dt.bias");
                L.ssm_conv = upload_f32(f, p + "ssm_conv1d.weight");
                L.ssm_norm = upload_f32(f, p + "ssm_norm.weight");
            } else {
                L.mla_idx = n_mla++;
                load_mla_weights(f, p, L);
            }

            if (!L.is_moe) {
                L.ffn_gate = upload_tensor(f, p + "ffn_gate.weight");
                L.ffn_up = upload_tensor(f, p + "ffn_up.weight");
                L.ffn_down = upload_tensor(f, p + "ffn_down.weight");
            } else {
                L.shexp_gate = upload_tensor(f, p + "ffn_gate_shexp.weight");
                L.shexp_up = upload_tensor(f, p + "ffn_up_shexp.weight");
                L.shexp_down = upload_tensor(f, p + "ffn_down_shexp.weight");
                L.router_w = upload_f32(f, p + "ffn_gate_inp.weight");
                L.router_bias = upload_f32(f, p + "exp_probs_b.bias");
            }
        }

        // 2b. Optional DFlash2 drafter OR built-in Recurrent MTP layer (blk.32.nextn)
        if (!dflash2_path.empty()) {
            load_dflash2_weights(dflash2_path, dflash2_depth);
            spec_k = 0;
        } else if (spec_k > 0 && f.find("blk.32.nextn.eh_proj.weight")) {
            std::string p = "blk.32.";
            mtp.enorm = upload_gated_norm(f, p + "nextn.enorm");
            mtp.hnorm = upload_gated_norm(f, p + "nextn.hnorm");
            mtp.eh_proj = upload_tensor(f, p + "nextn.eh_proj.weight");
            mtp.shared_head_norm = upload_gated_norm(f, p + "nextn.shared_head_norm");
            if (f.find(p + "nextn.shared_head_head.weight")) {
                mtp.shared_head_head = upload_tensor(f, p + "nextn.shared_head_head.weight");
            } else {
                mtp.shared_head_head = lm_head;
            }
            mtp.blk.is_gdn = false;
            mtp.blk.is_moe = false;
            mtp.blk.attn_norm = upload_gated_norm(f, p + "attn_norm");
            mtp.blk.post_attn_norm = upload_gated_norm(f, p + "post_attention_norm");
            mtp.blk.ffn_norm = upload_gated_norm(f, p + "ffn_norm");
            mtp.blk.post_ffw_norm = upload_gated_norm(f, p + "post_ffw_norm");
            load_mla_weights(f, p, mtp.blk);
            mtp.blk.ffn_gate = upload_tensor(f, p + "ffn_gate.weight");
            mtp.blk.ffn_up = upload_tensor(f, p + "ffn_up.weight");
            mtp.blk.ffn_down = upload_tensor(f, p + "ffn_down.weight");
            alloc_kv_tier(mtp.kv);
            mtp.loaded = true;
        } else {
            spec_k = 0;
        }

        // 3. Allocate recurrent state, 1-slot pre-verify GDN snapshot + replay buffers, KV cache, DMA staging, and scratch
        d_conv_hist.resize(n_gdn);
        d_ssm_state.resize(n_gdn);
        for (int i = 0; i < n_gdn; ++i) {
            d_conv_hist[i] = (float*) gpu_alloc(8192 * 3 * sizeof(float));
            d_ssm_state[i] = (float*) gpu_alloc((size_t) gdn_hv * gdn_dk * gdn_dv * sizeof(float));
        }
        if (spec_k > 0 || dflash2.loaded) {
            d_conv_snap.resize(n_gdn);
            d_ssm_snap.resize(n_gdn);
            d_gdn_raw_qkv.resize(n_gdn);
            d_gdn_gb_hist.resize(n_gdn);
            for (int i = 0; i < n_gdn; ++i) {
                d_conv_snap[i] = (float*) gpu_alloc(8192 * 3 * sizeof(float));
                d_ssm_snap[i] = (float*) gpu_alloc((size_t) gdn_hv * gdn_dk * gdn_dv * sizeof(float));
                d_gdn_raw_qkv[i] = (float*) gpu_alloc((size_t) kMaxT * 8192 * sizeof(float));
                d_gdn_gb_hist[i] = (float*) gpu_alloc((size_t) kMaxT * 64 * sizeof(float));
            }
        }
        if (dflash2.loaded) {
            d_df_taps = (float*) gpu_alloc((size_t) kAttnT * Dflash2W::kLayers * n_embd * sizeof(float));
            for (int k = 0; k < Dflash2W::kLayers; ++k) {
                CK(cudaMallocHost(&h_df_taps_layer[k], (size_t) kPrefillT * n_embd * sizeof(float)));
            }
            CK(cudaMallocHost(&h_df_taps_chunk, (size_t) kAttnT * Dflash2W::kLayers * n_embd * sizeof(float)));
            d_df_x = (float*) gpu_alloc((size_t) Dflash2W::kBlock * n_embd * sizeof(float));
            d_df_conv_in = (float*) gpu_alloc((size_t) Dflash2W::kBlock * n_embd * sizeof(float));
            d_df_delta = (float*) gpu_alloc((size_t) Dflash2W::kBlock * 4 * (n_embd / 16) * sizeof(float));
            d_df_cand_ids = (int32_t*) gpu_alloc((size_t) Dflash2W::kSlots * Dflash2W::kTopK * sizeof(int32_t));
            d_df_cand_vals = (float*) gpu_alloc((size_t) Dflash2W::kSlots * Dflash2W::kTopK * sizeof(float));
            d_df_sel_proj = (float*) gpu_alloc((size_t) Dflash2W::kSlots * Dflash2W::kRank * sizeof(float));
            CK(cudaMallocHost(&h_df_cand_ids, (size_t) Dflash2W::kSlots * Dflash2W::kTopK * sizeof(int32_t)));
            CK(cudaMallocHost(&h_df_cand_vals, (size_t) Dflash2W::kSlots * Dflash2W::kTopK * sizeof(float)));
            CK(cudaMallocHost(&h_df_sel_proj, (size_t) Dflash2W::kSlots * Dflash2W::kRank * sizeof(float)));
        }
        kv_tiers.resize(n_mla);
        for (int i = 0; i < n_mla; ++i) alloc_kv_tier(kv_tiers[i]);
        const size_t max_kv_rb = std::max(kv_row_bytes, df_kv_row_bytes);
        d_kv_spill_tmp = (uint8_t*) gpu_alloc((size_t) kAttnT * max_kv_rb);
        d_mla_m = (float*) gpu_alloc((size_t) kAttnT * n_heads * sizeof(float));
        d_mla_l = (float*) gpu_alloc((size_t) kAttnT * n_heads * sizeof(float));
        if (max_ctx > kv_res || (dflash2.loaded && max_ctx > df_kv_res)) {
            d_kv_stage = (uint8_t*) gpu_alloc((size_t) kKvStageToks * max_kv_rb);
        }
        reset_state();

        d_toks = (int32_t*) gpu_alloc(kPrefillT * sizeof(int32_t));
        d_argmax = (int32_t*) gpu_alloc(sizeof(int32_t));
        d_x = (float*) gpu_alloc((size_t) kPrefillT * n_embd * sizeof(float));
        d_h = (float*) gpu_alloc((size_t) kPrefillT * n_embd * sizeof(float));
        d_out = (float*) gpu_alloc((size_t) kPrefillT * n_embd * sizeof(float));
        d_shared = (float*) gpu_alloc((size_t) kMaxT * n_embd * sizeof(float));
        d_qkv_conv = (float*) gpu_alloc((size_t) kMaxT * 8192 * sizeof(float));
        d_alpha = (float*) gpu_alloc((size_t) kAttnT * gdn_hv * sizeof(float));
        d_beta = (float*) gpu_alloc((size_t) kAttnT * gdn_hv * sizeof(float));
        d_gdn_gb = (float*) gpu_alloc((size_t) kAttnT * 64 * sizeof(float));
        d_q_lat = (float*) gpu_alloc((size_t) kAttnT * q_lora * sizeof(float));
        d_kv_raw = (float*) gpu_alloc((size_t) kAttnT * (kv_lora + qk_rope) * sizeof(float));
        d_c_kv = (float*) gpu_alloc((size_t) kAttnT * kv_lora * sizeof(float));
        d_logits = (float*) gpu_alloc((size_t) kMaxT * vocab_size * sizeof(float));
        d_mtp_eh = (float*) gpu_alloc((size_t) 2 * n_embd * sizeof(float));
        d_mtp_h = (float*) gpu_alloc((size_t) n_embd * sizeof(float));
        if (mtp.loaded) d_last_h = (float*) gpu_alloc((size_t) kPrefillT * n_embd * sizeof(float));
        const int max_k = std::max(n_ff_dense, Dflash2W::kLayers * n_embd);
        d_f16_act = (uint16_t*) gpu_alloc((size_t) kAttnT * max_k * sizeof(uint16_t));
        d_q8_bytes = std::max((size_t) kAttnT * (size_t) (max_k / 32) * 36ULL,
                              std::max(K::dense_i8_tc_prefill_scratch_bytes(256, n_embd),
                                       K::dense_i8_tc_prefill_scratch_bytes(kAttnT, max_k)));
        d_q8 = gpu_alloc(d_q8_bytes);

        // Aliased 38 MiB arena shared between Attn (kAttnT=128 + Split-K) and FFN/MoE (decode + prefill INT8 TC)!
        auto align256 = [](size_t v) { return (v + 255) & ~size_t(255); };
        size_t off_a = 0;
        size_t o_qkv = off_a;    off_a += align256((size_t) kAttnT * 8192 * sizeof(float));
        size_t o_z = off_a;      off_a += align256((size_t) kAttnT * 4096 * sizeof(float));
        size_t o_gdny = off_a;   off_a += align256((size_t) kAttnT * 4096 * sizeof(float));
        size_t o_qfull = off_a;  off_a += align256((size_t) kAttnT * n_heads * (qk_nope + qk_rope) * sizeof(float));
        size_t o_qnope = off_a;  off_a += align256((size_t) kAttnT * n_heads * qk_nope * sizeof(float));
        size_t o_qrot = off_a;   off_a += align256((size_t) kAttnT * n_heads * qk_rope * sizeof(float));
        size_t o_qabs = off_a;   off_a += align256((size_t) kAttnT * n_heads * kv_lora * sizeof(float));
        size_t o_olat = off_a;   off_a += align256((size_t) kAttnT * n_heads * kv_lora * sizeof(float));
        size_t o_spo = off_a;    off_a += align256((size_t) kMaxT * n_heads * kMaxKvSplits * kv_lora * sizeof(float));
        size_t o_spm = off_a;    off_a += align256((size_t) kMaxT * n_heads * kMaxKvSplits * sizeof(float));
        size_t o_spl = off_a;    off_a += align256((size_t) kMaxT * n_heads * kMaxKvSplits * sizeof(float));

        size_t off_f = 0;
        size_t o_ffg = off_f;    off_f += align256((size_t) kAttnT * n_ff_dense * sizeof(float));
        size_t o_ffu = off_f;    off_f += align256((size_t) kAttnT * n_ff_dense * sizeof(float));
        size_t o_ffh = off_f;    off_f += align256((size_t) kAttnT * n_ff_dense * sizeof(float));
        size_t o_moep = off_f;   off_f += align256((size_t) kMaxDecEntries * n_embd * sizeof(float));
        size_t o_cput = off_f;   off_f += align256((size_t) kMaxDecEntries * n_embd * sizeof(float));
        size_t o_expx = off_f;   off_f += align256((size_t) 256 * n_embd * sizeof(uint16_t));
        size_t o_expgu = off_f;  off_f += align256((size_t) 256 * (2 * n_ff_moe) * sizeof(float));
        size_t o_exph = off_f;   off_f += align256((size_t) 256 * n_ff_moe * sizeof(uint16_t));
        size_t o_expo = off_f;   off_f += align256((size_t) 256 * n_embd * sizeof(float));

        d_arena = (uint8_t*) gpu_alloc(std::max(off_a, off_f));
        d_qkv = (float*) (d_arena + o_qkv);
        d_z = (float*) (d_arena + o_z);
        d_gdn_y = (float*) (d_arena + o_gdny);
        d_q_full = (float*) (d_arena + o_qfull);
        d_q_nope = (float*) (d_arena + o_qnope);
        d_q_rot = (float*) (d_arena + o_qrot);
        d_q_abs = (float*) (d_arena + o_qabs);
        d_o_lat = (float*) (d_arena + o_olat);
        d_split_o = (float*) (d_arena + o_spo);
        d_split_m = (float*) (d_arena + o_spm);
        d_split_l = (float*) (d_arena + o_spl);
        d_ff_g = (float*) (d_arena + o_ffg);
        d_ff_u = (float*) (d_arena + o_ffu);
        d_ff_h = (float*) (d_arena + o_ffh);
        d_moe_parts = (float*) (d_arena + o_moep);
        d_cpu_parts_tmp = (float*) (d_arena + o_cput);
        d_exp_x_f16 = (uint16_t*) (d_arena + o_expx);
        d_exp_gu_f32 = (float*) (d_arena + o_expgu);
        d_exp_h_f16 = (uint16_t*) (d_arena + o_exph);
        d_exp_out_f32 = (float*) (d_arena + o_expo);

        d_top_idx = (int32_t*) gpu_alloc(kMaxEntries * sizeof(int32_t));
        d_top_w = (float*) gpu_alloc(kMaxEntries * sizeof(float));
        d_grp_ptr = (unsigned long long*) gpu_alloc((size_t) (n_experts + kMaxWaves) * sizeof(unsigned long long));
        d_grp_start = (int32_t*) gpu_alloc((size_t) (n_experts + 2 * kMaxWaves) * sizeof(int32_t));
        d_n_groups = (int32_t*) gpu_alloc(kMaxWaves * sizeof(int32_t));
        d_ent_dst = (int32_t*) gpu_alloc(kMaxEntries * sizeof(int32_t));
        d_ent_tok = (int32_t*) gpu_alloc(kMaxEntries * sizeof(int32_t));
        d_ent_w = (float*) gpu_alloc(kMaxEntries * sizeof(float));
        d_cpu_dst = (int32_t*) gpu_alloc(kMaxDecEntries * sizeof(int32_t));
        d_moe_scratch = gpu_alloc(K::native_expert_scratch_bytes(kMaxDecEntries, n_ff_moe));

        CK(cudaMallocHost(&h_top_idx, kMaxEntries * sizeof(int32_t)));
        CK(cudaMallocHost(&h_top_w, kMaxEntries * sizeof(float)));
        CK(cudaMallocHost(&h_x_norm, (size_t) kMaxT * n_embd * sizeof(float)));
        CK(cudaMallocHost(&h_cpu_parts, (size_t) kMaxDecEntries * n_embd * sizeof(float)));
        CK(cudaMallocHost(&h_cpu_dst, kMaxDecEntries * sizeof(int32_t)));
        CK(cudaMallocHost(&h_grp_ptr, (size_t) (n_experts + kMaxWaves) * sizeof(unsigned long long)));
        CK(cudaMallocHost(&h_grp_start, (size_t) (n_experts + 2 * kMaxWaves) * sizeof(int32_t)));
        CK(cudaMallocHost(&h_n_groups, kMaxWaves * sizeof(int32_t)));
        CK(cudaMallocHost(&h_ent_dst, kMaxEntries * sizeof(int32_t)));
        CK(cudaMallocHost(&h_ent_tok, kMaxEntries * sizeof(int32_t)));
        CK(cudaMallocHost(&h_ent_w, kMaxEntries * sizeof(float)));
        CK(cudaMallocHost(&h_argmax, sizeof(int32_t)));
        h_logits.resize((size_t) kMaxT * vocab_size);
        cpu_act_q.resize((size_t) kMaxT * 4096);
        cpu_ff_buf.resize((size_t) kMaxDecEntries * 768);
        cpu_hq_buf.resize((size_t) kMaxDecEntries * 1024);

        // Allocate DMA staging buffer in VRAM sized to the LARGEST expert blob across all MoE layers
        {
            expert_blob_bytes = 0;
            for (int l = 1; l < n_layers; ++l) {
                std::string p = "blk." + std::to_string(l) + ".";
                const auto* tg = f.find(p + "ffn_gate_exps.weight");
                const auto* td = f.find(p + "ffn_down_exps.weight");
                size_t b = K::native_expert_layout((int) tg->type, (int) td->type, n_embd, n_ff_moe).bytes;
                if (b > expert_blob_bytes) expert_blob_bytes = b;
            }
            if (pcie_frac > 0.0f && expert_blob_bytes > 0) {
                for (int b = 0; b < 2; ++b) {
                    d_pcie_stage[b] = (uint8_t*) gpu_alloc((size_t) kDmaBankExperts * expert_blob_bytes);
                }
            }
        }

        // 4. Pack MoE experts [gate | up | down]: hottest into VRAM, rest in pinned host RAM (for fast DMA + CPU)
        size_t free_vram = 0, total_vram = 0;
        CK(cudaMemGetInfo(&free_vram, &total_vram));
        const size_t reserve = (size_t) vram_reserve_mib * 1024ULL * 1024ULL;
        size_t vram_budget = (free_vram > reserve) ? (free_vram - reserve) : 0;

        int total_vram_exps = 0, total_host_exps = 0;
        for (int l = 1; l < n_layers; ++l) {
            auto& L = layers[l];
            std::string p = "blk." + std::to_string(l) + ".";
            const auto* tg = f.find(p + "ffn_gate_exps.weight");
            const auto* tu = f.find(p + "ffn_up_exps.weight");
            const auto* td = f.find(p + "ffn_down_exps.weight");
            L.exp_layout = K::native_expert_layout((int) tg->type, (int) td->type, n_embd, n_ff_moe);
#if defined(STRATA_GC4_CPU_POOL)
            std::string err;
            if (!CPU::native_fmt((int) tg->type, (int) td->type, n_embd, n_ff_moe, L.cpu_fmt, err)) {
                std::fprintf(stderr, "strata-gc4: CPU native_fmt failed at layer %d: %s\n", l, err.c_str());
                std::exit(1);
            }
#endif
            const size_t blob_bytes = L.exp_layout.bytes;
            const size_t gu_slice = L.exp_layout.up_off;
            const size_t d_slice = blob_bytes - L.exp_layout.down_off;
            const uint8_t* g_base = f.tensor_data(*tg);
            const uint8_t* u_base = f.tensor_data(*tu);
            const uint8_t* d_base = f.tensor_data(*td);

            // Keep ALL 192 experts in pinned host RAM so dynamic LRU can evict & reload any expert cleanly!
            const size_t all_host_bytes = (size_t) n_experts * blob_bytes;
            uint8_t* host_slab = nullptr;
            bool is_pinned = false;
            if (pcie_frac > 0.0f && cudaHostAlloc(&host_slab, all_host_bytes, cudaHostAllocDefault) == cudaSuccess) {
                is_pinned = true;
            }
            if (!host_slab) host_slab = new uint8_t[all_host_bytes];
            for (int e = 0; e < n_experts; ++e) {
                uint8_t* dst = host_slab + (size_t) e * blob_bytes;
                std::memcpy(dst, g_base + (size_t) e * gu_slice, gu_slice);
                std::memcpy(dst + L.exp_layout.up_off, u_base + (size_t) e * gu_slice, gu_slice);
                std::memcpy(dst + L.exp_layout.down_off, d_base + (size_t) e * d_slice, d_slice);
            }
            host_expert_slabs.push_back({host_slab, is_pinned});

            std::vector<int> order(n_experts);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(),
                             [&](int a, int b) { return exp_counts[l][a] > exp_counts[l][b]; });

            L.vram_ptrs.assign(n_experts, 0);
            L.host_ptrs.resize(n_experts);
            for (int e = 0; e < n_experts; ++e) L.host_ptrs[e] = host_slab + (size_t) e * blob_bytes;
            L.exp_slot.assign(n_experts, -1);
            std::memset(L.h_vram_mask, 0, sizeof(L.h_vram_mask));
            CK(cudaEventCreateWithFlags(&L.ev_layer_done, cudaEventDisableTiming));

            int n_vram = (int) std::min<size_t>((size_t) n_experts, vram_budget / blob_bytes);
            const int rem_layers = n_layers - l;
            if (rem_layers > 0) {
                int fair = (int) ((vram_budget / (size_t) rem_layers) / blob_bytes);
                if (fair > 0) n_vram = std::min(n_vram, fair);
            }

            if (n_vram > 0) {
                uint8_t* stage = new uint8_t[(size_t) n_vram * blob_bytes];
                for (int i = 0; i < n_vram; ++i) {
                    std::memcpy(stage + (size_t) i * blob_bytes, host_slab + (size_t) order[i] * blob_bytes,
                                blob_bytes);
                }
                uint8_t* d_slab = (uint8_t*) gpu_alloc((size_t) n_vram * blob_bytes);
                CK(cudaMemcpy(d_slab, stage, (size_t) n_vram * blob_bytes, cudaMemcpyHostToDevice));
                delete[] stage;
                L.n_vram_slots = n_vram;
                L.d_vram_slab = d_slab;
                L.slot_exp.resize(n_vram);
                L.slot_lru.assign(n_vram, 0);
                for (int i = 0; i < n_vram; ++i) {
                    int e = order[i];
                    L.slot_exp[i] = e;
                    L.exp_slot[e] = i;
                    L.vram_ptrs[e] = (uint64_t) (uintptr_t) (d_slab + (size_t) i * blob_bytes);
                    L.h_vram_mask[e] = 1;
                }
                vram_budget -= (size_t) n_vram * blob_bytes;
                total_vram_exps += n_vram;
            }
            L.d_vram_mask = (uint8_t*) gpu_alloc((size_t) n_experts);
            CK(cudaMemcpy(L.d_vram_mask, L.h_vram_mask, (size_t) n_experts, cudaMemcpyHostToDevice));
            if (n_vram < n_experts) total_host_exps += (n_experts - n_vram);
        }

#if defined(STRATA_GC4_CPU_POOL)
        if (total_host_exps > 0) {
            cpu_pool = std::make_unique<CPU::ExpertPool>(0, /*pin=*/true, /*host_works=*/true);
        }
#endif

        CK(cudaMemGetInfo(&free_vram, &total_vram));
        std::fprintf(stderr,
                     "strata-gc4: loaded %s in %.1f s | experts: %d VRAM + %d RAM (pcie=%.2f, prior=%.3f) | draft=%s | KV=%s %d/%d tok (%zu B/tok/l) | free VRAM %.0f MiB\n",
                     gguf_path.c_str(), ms_since(t0) / 1000.0, total_vram_exps, total_host_exps, pcie_frac, route_prior,
                     dflash2.loaded ? ("dflash2(d=" + std::to_string(dflash2.depth) + ")").c_str()
                                    : (mtp.loaded ? ("mtp(k=" + std::to_string(spec_k) + ")").c_str() : "off"),
                     kv_mode_name(kv_mode), kv_res, max_ctx, kv_row_bytes,
                     (double) free_vram / (1024.0 * 1024.0));
    }

    void load_control_vector(const std::string& path, float base_scale, float init_frac, int mode, int first, int last) {
        if (path.empty() || base_scale <= 0.0f) return;
        strata::GgufFile f(path);
        cvec_mode = mode;
        cvec_base_scale = base_scale;
        init_frac = std::min(1.0f, std::max(0.0f, init_frac));
        cvec_scale = base_scale * init_frac;
        if (!d_cvec_scale) d_cvec_scale = (float*) gpu_alloc(sizeof(float));
        CK(cudaMemcpy(d_cvec_scale, &cvec_scale, sizeof(float), cudaMemcpyHostToDevice));
        cvec_first = std::max(0, first);
        cvec_last = std::min(n_layers - 1, last);
        d_cvec1.assign(n_layers, nullptr);
        d_cvec2.assign(n_layers, nullptr);
        int n1 = 0, n2 = 0;
        bool warned_type = false;
        for (int l = cvec_first; l <= cvec_last; ++l) {
            auto load_dir = [&](const std::string& name) -> half* {
                const auto* t = f.find(name);
                if (!t || (int) t->elements() != n_embd) return nullptr;
                if (t->type != 0 && t->type != 1) {   // F32 and F16 only; anything else is not a direction here
                    if (!warned_type) {
                        std::fprintf(stderr,
                                     "strata-gc4: control vector %s: %s has type %s, need F32 or F16 (rest skipped)\n",
                                     path.c_str(), name.c_str(), t->type_name());
                        warned_type = true;
                    }
                    return nullptr;
                }
                std::vector<float> v(n_embd);
                if (t->type == 0) {
                    std::memcpy(v.data(), f.tensor_data(*t), (size_t) n_embd * sizeof(float));
                } else {
                    const auto* h = reinterpret_cast<const uint16_t*>(f.tensor_data(*t));
                    for (int i = 0; i < n_embd; ++i) v[i] = f16_to_f32_host(h[i]);
                }
                if (mode == 0) {
                    double nrm = 0.0;
                    for (float x : v) nrm += (double) x * x;
                    if (nrm < 1e-12) return nullptr;
                    float inv = (float) (1.0 / std::sqrt(nrm));
                    for (float& x : v) x *= inv;
                }
                // Pack as `half`, not uint16_t: assigning __float2half() to an integer truncates the
                // float value (every unit-vector component is < 1 -> all zeros -> the projection
                // silently becomes a no-op; caught by the F32-vs-F16 A/B).
                std::vector<half> packed(n_embd);
                for (int i = 0; i < n_embd; ++i) packed[i] = __float2half(v[i]);
                static_assert(sizeof(half) == 2, "F16 must be 2 bytes");
                half* d = (half*) gpu_alloc((size_t) n_embd * sizeof(half));
                CK(cudaMemcpy(d, packed.data(), (size_t) n_embd * sizeof(half), cudaMemcpyHostToDevice));
                return d;
            };
            if ((d_cvec1[l] = load_dir("direction." + std::to_string(l))) != nullptr) ++n1;
            if ((d_cvec2[l] = load_dir("direction2." + std::to_string(l))) != nullptr) ++n2;
        }
        std::fprintf(stderr, "strata-gc4: control vector %s (mode=%s, scale=%.2f (base=%.2f), layers %d..%d, %d 1D + %d 2D steered)\n",
                     path.c_str(), mode == 0 ? "project" : "add", cvec_scale, base_scale, cvec_first, cvec_last, n1, n2);
    }

    void clear_prefix_cache() {
        kv_toks.clear();
        for (auto& c : ckpts) c.pos = 0;
    }

    /// Set continuous control-vector strength in [0.0..1.0]. Updates a single device float -> CUDA Graphs stay valid!
    void set_cvec_frac(float frac) {
        frac = std::min(1.0f, std::max(0.0f, frac));
        const float target = cvec_base_scale * frac;
        if (std::fabs(target - cvec_scale) <= 1e-6f) return;
        cvec_scale = target;
        if (d_cvec_scale) {
            CK(cudaMemcpyAsync(d_cvec_scale, &cvec_scale, sizeof(float), cudaMemcpyHostToDevice, st));
        }
        clear_prefix_cache();
    }

    void save_checkpoint(const std::vector<int32_t>& seq, int pos) {
        if (pos <= 0 || pos > (int) seq.size() || mtp.loaded) return;
        if ((int) ckpts.size() < kMaxCkpts) ckpts.resize(kMaxCkpts);
        int slot = -1;
        for (int i = 0; i < kMaxCkpts; ++i) {
            if (ckpts[i].pos == pos) { slot = i; break; }
        }
        if (slot < 0) {
            for (int i = 0; i < kMaxCkpts; ++i) {
                if (ckpts[i].pos == 0) { slot = i; break; }
            }
        }
        if (slot < 0) {
            slot = 0;
            for (int i = 1; i < kMaxCkpts; ++i) {
                if (ckpts[i].stamp < ckpts[slot].stamp) slot = i;
            }
        }
        auto& C = ckpts[slot];
        const size_t conv_floats = 8192ULL * 3ULL;
        const size_t ssm_floats = (size_t) gdn_hv * gdn_dk * gdn_dv;
        if (!C.h_conv) {
            CK(cudaMallocHost(&C.h_conv, (size_t) n_gdn * conv_floats * sizeof(float)));
            CK(cudaMallocHost(&C.h_ssm, (size_t) n_gdn * ssm_floats * sizeof(float)));
        }
        for (int g = 0; g < n_gdn; ++g) {
            CK(cudaMemcpyAsync(C.h_conv + (size_t) g * conv_floats, d_conv_hist[g], conv_floats * sizeof(float),
                               cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(C.h_ssm + (size_t) g * ssm_floats, d_ssm_state[g], ssm_floats * sizeof(float),
                               cudaMemcpyDeviceToHost, st));
        }
        CK(cudaStreamSynchronize(st));
        C.toks.assign(seq.begin(), seq.begin() + pos);
        C.pos = pos;
        C.stamp = ++ckpt_clock;
    }

    int try_restore_prefix(const std::vector<int32_t>& prompt) {
        if (mtp.loaded || ckpts.empty() || prompt.size() < 2) {
            reset_state();
            kv_toks.clear();
            return 0;
        }
        int best_idx = -1, best_pos = 0;
        for (int i = 0; i < (int) ckpts.size(); ++i) {
            const auto& C = ckpts[i];
            if (C.pos <= best_pos || C.pos >= (int) prompt.size() || C.pos > (int) kv_toks.size()) continue;
            if (std::equal(C.toks.begin(), C.toks.begin() + C.pos, prompt.begin()) &&
                std::equal(C.toks.begin(), C.toks.begin() + C.pos, kv_toks.begin())) {
                best_pos = C.pos;
                best_idx = i;
            }
        }
        if (best_idx < 0) {
            reset_state();
            kv_toks.clear();
            return 0;
        }
        auto& C = ckpts[best_idx];
        C.stamp = ++ckpt_clock;
        const size_t conv_floats = 8192ULL * 3ULL;
        const size_t ssm_floats = (size_t) gdn_hv * gdn_dk * gdn_dv;
        for (int g = 0; g < n_gdn; ++g) {
            CK(cudaMemcpyAsync(d_conv_hist[g], C.h_conv + (size_t) g * conv_floats, conv_floats * sizeof(float),
                               cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_ssm_state[g], C.h_ssm + (size_t) g * ssm_floats, ssm_floats * sizeof(float),
                               cudaMemcpyHostToDevice, st));
        }
        CK(cudaStreamSynchronize(st));
        kv_toks.resize(best_pos);
        return best_pos;
    }

    void reset_state() {
        for (int i = 0; i < n_gdn; ++i) {
            CK(cudaMemsetAsync(d_conv_hist[i], 0, 8192 * 3 * sizeof(float), st));
            CK(cudaMemsetAsync(d_ssm_state[i], 0, (size_t) gdn_hv * gdn_dk * gdn_dv * sizeof(float), st));
        }
        CK(cudaStreamSynchronize(st));
    }

    /// Gather T quantized embedding rows from mmapped host RAM into tiny VRAM staging and dequantize to `dst [T, n_embd]`.
    void embed_tokens_host(const int32_t* toks, int T, float* dst) {
        for (int t = 0; t < T; ++t) {
            int32_t id = toks[t];
            if (id < 0 || id >= vocab_size) id = 0;
            std::memcpy(h_embd_tmp + (size_t) t * embd_row_bytes, h_tok_embd_raw + (size_t) id * embd_row_bytes,
                        embd_row_bytes);
        }
        CK(cudaMemcpyAsync(d_embd_tmp, h_embd_tmp, (size_t) T * embd_row_bytes, cudaMemcpyHostToDevice, st));
        K::iq_embed_rows(tok_embd_type, d_embd_tmp, embd_row_bytes, d_seq_idx, T, n_embd, dst, st);
    }

    /// Bit-exact GDN rollback: restore 1 pre-verify snapshot and replay `n_keep` accepted tokens in 2 launches/layer!
    void restore_gdn_and_replay(int n_keep) {
        for (int g = 0; g < n_gdn; ++g) {
            CK(cudaMemcpyAsync(d_conv_hist[g], d_conv_snap[g], 8192 * 3 * sizeof(float), cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(d_ssm_state[g], d_ssm_snap[g], (size_t) gdn_hv * gdn_dk * gdn_dv * sizeof(float),
                               cudaMemcpyDeviceToDevice, st));
            const auto& L = layers[gdn_layer_idx[g]];
            k_gc4_conv1d_l2_batch<<<64, 128, 0, st>>>(d_conv_hist[g], d_gdn_raw_qkv[g], L.ssm_conv, d_qkv_conv, n_keep,
                                                      2 * gdn_hk, rms_eps);
            k_gc4_gdn_state_batch<<<gdn_hv, dim3(128, 4), 0, st>>>(d_ssm_state[g], d_qkv_conv, d_gdn_gb_hist[g], n_keep,
                                                                   gdn_hk, gdn_hv);
        }
    }

    void dispatch_mla_prep(const KvTier& kv, int T, int pos0, KvMode mode, int res_toks) {
        dim3 g(n_heads + 1, T);
        switch (mode) {
        case KV_F16:
            k_mla_prep_and_cache<KV_F16><<<g, 256, 0, st>>>(d_q_full, d_c_kv, d_kv_raw, d_inv_freq, d_q_nope, d_q_rot,
                                                            kv.d_vram, d_kv_spill_tmp, pos0, res_toks, n_heads);
            break;
        case KV_K4V4:
            k_mla_prep_and_cache<KV_K4V4><<<g, 256, 0, st>>>(d_q_full, d_c_kv, d_kv_raw, d_inv_freq, d_q_nope, d_q_rot,
                                                             kv.d_vram, d_kv_spill_tmp, pos0, res_toks, n_heads);
            break;
        default:   // KV_INT8, KV_K8V4
            k_mla_prep_and_cache<KV_INT8><<<g, 256, 0, st>>>(d_q_full, d_c_kv, d_kv_raw, d_inv_freq, d_q_nope, d_q_rot,
                                                             kv.d_vram, d_kv_spill_tmp, pos0, res_toks, n_heads);
            break;
        }
    }

    void dispatch_mla_kv_only(const KvTier& kv, int T, int pos0, KvMode mode, int res_toks) {
        dim3 g(1, T);
        switch (mode) {
        case KV_F16:
            k_mla_kv_only<KV_F16><<<g, 256, 0, st>>>(d_c_kv, d_kv_raw, d_inv_freq, kv.d_vram, d_kv_spill_tmp, pos0,
                                                     res_toks);
            break;
        case KV_K4V4:
            k_mla_kv_only<KV_K4V4><<<g, 256, 0, st>>>(d_c_kv, d_kv_raw, d_inv_freq, kv.d_vram, d_kv_spill_tmp, pos0,
                                                      res_toks);
            break;
        default:
            k_mla_kv_only<KV_INT8><<<g, 256, 0, st>>>(d_c_kv, d_kv_raw, d_inv_freq, kv.d_vram, d_kv_spill_tmp, pos0,
                                                      res_toks);
            break;
        }
    }

    void dispatch_mla_attn(const uint8_t* kv_chunk, int T, int pos0, int chunk_start, int chunk_len, int init_state,
                           int finalize_state, int noncausal, KvMode mode) {
        if (T <= kMaxT && chunk_len >= 512) {
            const int n_splits = std::min(kMaxKvSplits, (chunk_len + 255) / 256);
            dim3 gs(n_heads, T, n_splits);
            dim3 gqt(n_heads, 1, n_splits);
            dim3 gc(n_heads, T);
            switch (mode) {
            case KV_F16:
                if (T >= 2) {
                    k_mla_attn_split_qt<KV_F16><<<gqt, 256, 0, st>>>(d_q_abs, d_q_rot, kv_chunk, d_split_o, d_split_m,
                                                                     d_split_l, pos0, chunk_start, chunk_len, n_heads,
                                                                     T, attn_scale, n_splits, noncausal);
                } else {
                    k_mla_attn_split<KV_F16><<<gs, 256, 0, st>>>(d_q_abs, d_q_rot, kv_chunk, d_split_o, d_split_m,
                                                                 d_split_l, pos0, chunk_start, chunk_len, n_heads,
                                                                 attn_scale, n_splits, noncausal);
                }
                k_mla_split_combine<KV_F16><<<gc, 256, 0, st>>>(d_split_o, d_split_m, d_split_l, d_o_lat, d_mla_m,
                                                                d_mla_l, n_heads, n_splits, init_state, finalize_state);
                break;
            case KV_K4V4:
                if (T >= 2) {
                    k_mla_attn_split_qt<KV_K4V4><<<gqt, 256, 0, st>>>(d_q_abs, d_q_rot, kv_chunk, d_split_o, d_split_m,
                                                                      d_split_l, pos0, chunk_start, chunk_len, n_heads,
                                                                      T, attn_scale, n_splits, noncausal);
                } else {
                    k_mla_attn_split<KV_K4V4><<<gs, 256, 0, st>>>(d_q_abs, d_q_rot, kv_chunk, d_split_o, d_split_m,
                                                                  d_split_l, pos0, chunk_start, chunk_len, n_heads,
                                                                  attn_scale, n_splits, noncausal);
                }
                k_mla_split_combine<KV_K4V4><<<gc, 256, 0, st>>>(d_split_o, d_split_m, d_split_l, d_o_lat, d_mla_m,
                                                                 d_mla_l, n_heads, n_splits, init_state,
                                                                 finalize_state);
                break;
            default:
                if (T >= 2) {
                    k_mla_attn_split_qt<KV_INT8><<<gqt, 256, 0, st>>>(d_q_abs, d_q_rot, kv_chunk, d_split_o, d_split_m,
                                                                      d_split_l, pos0, chunk_start, chunk_len, n_heads,
                                                                      T, attn_scale, n_splits, noncausal);
                } else {
                    k_mla_attn_split<KV_INT8><<<gs, 256, 0, st>>>(d_q_abs, d_q_rot, kv_chunk, d_split_o, d_split_m,
                                                                  d_split_l, pos0, chunk_start, chunk_len, n_heads,
                                                                  attn_scale, n_splits, noncausal);
                }
                k_mla_split_combine<KV_INT8><<<gc, 256, 0, st>>>(d_split_o, d_split_m, d_split_l, d_o_lat, d_mla_m,
                                                                 d_mla_l, n_heads, n_splits, init_state,
                                                                 finalize_state);
                break;
            }
            return;
        }
        if (T >= 16) {
            dim3 gw(n_heads, (T + 15) / 16);
            switch (mode) {
            case KV_F16:
                k_mla_attn_wmma<KV_F16><<<gw, 256, 0, st>>>(d_q_abs, d_q_rot, kv_chunk, d_o_lat, d_mla_m, d_mla_l, pos0,
                                                            chunk_start, chunk_len, n_heads, T, attn_scale, init_state,
                                                            finalize_state, noncausal);
                break;
            case KV_K4V4:
                k_mla_attn_wmma<KV_K4V4><<<gw, 256, 0, st>>>(d_q_abs, d_q_rot, kv_chunk, d_o_lat, d_mla_m, d_mla_l,
                                                             pos0, chunk_start, chunk_len, n_heads, T, attn_scale,
                                                             init_state, finalize_state, noncausal);
                break;
            default:
                k_mla_attn_wmma<KV_INT8><<<gw, 256, 0, st>>>(d_q_abs, d_q_rot, kv_chunk, d_o_lat, d_mla_m, d_mla_l,
                                                             pos0, chunk_start, chunk_len, n_heads, T, attn_scale,
                                                             init_state, finalize_state, noncausal);
                break;
            }
            return;
        }
        if (T >= 8) {
            dim3 gq(n_heads, (T + 7) / 8);
            switch (mode) {
            case KV_F16:
                k_mla_attn_chunk_q8<KV_F16><<<gq, 256, 0, st>>>(d_q_abs, d_q_rot, kv_chunk, d_o_lat, d_mla_m, d_mla_l,
                                                                pos0, chunk_start, chunk_len, n_heads, T, attn_scale,
                                                                init_state, finalize_state, noncausal);
                break;
            case KV_K4V4:
                k_mla_attn_chunk_q8<KV_K4V4><<<gq, 256, 0, st>>>(d_q_abs, d_q_rot, kv_chunk, d_o_lat, d_mla_m, d_mla_l,
                                                                 pos0, chunk_start, chunk_len, n_heads, T, attn_scale,
                                                                 init_state, finalize_state, noncausal);
                break;
            default:
                k_mla_attn_chunk_q8<KV_INT8><<<gq, 256, 0, st>>>(d_q_abs, d_q_rot, kv_chunk, d_o_lat, d_mla_m, d_mla_l,
                                                                 pos0, chunk_start, chunk_len, n_heads, T, attn_scale,
                                                                 init_state, finalize_state, noncausal);
                break;
            }
            return;
        }
        dim3 g(n_heads, T);
        switch (mode) {
        case KV_F16:
            k_mla_attn_chunk<KV_F16><<<g, 256, 0, st>>>(d_q_abs, d_q_rot, kv_chunk, d_o_lat, d_mla_m, d_mla_l, pos0,
                                                        chunk_start, chunk_len, n_heads, attn_scale, init_state,
                                                        finalize_state, noncausal);
            break;
        case KV_K4V4:
            k_mla_attn_chunk<KV_K4V4><<<g, 256, 0, st>>>(d_q_abs, d_q_rot, kv_chunk, d_o_lat, d_mla_m, d_mla_l, pos0,
                                                         chunk_start, chunk_len, n_heads, attn_scale, init_state,
                                                         finalize_state, noncausal);
            break;
        default:   // KV_INT8, KV_K8V4
            k_mla_attn_chunk<KV_INT8><<<g, 256, 0, st>>>(d_q_abs, d_q_rot, kv_chunk, d_o_lat, d_mla_m, d_mla_l, pos0,
                                                         chunk_start, chunk_len, n_heads, attn_scale, init_state,
                                                         finalize_state, noncausal);
            break;
        }
    }

    /// Prepare activation `x_f32 [T, n_in]` once for one or more `dense_proj` calls:
    /// - For T <= kMaxT: quantizes to Q8_1 (`d_q8`) for MMVQ / INT8-TC-MMVQ
    /// - For T >  kMaxT: converts to FP16 (`d_f16_act`) for `dense_i8_tc_prefill` Tensor Core GEMM!
    void prep_act(const float* x_f32, int n_in, int T) {
        if (T <= kMaxT) {
            K::native_quantize_q8_1(x_f32, d_q8, n_in, T, st);
        } else {
            int n = T * n_in;
            k_f32_to_f16<<<(n + 255) / 256, 256, 0, st>>>(x_f32, d_f16_act, n);
        }
    }

    /// Dense projection `y [T, n_out] = x [T, n_in] * W^T` for ANY T in [1..kPrefillT].
    /// Expects `prep_act(x_f32, n_in, T)` to have been called.
    void dense_proj(const DevTensor& W, const float* x_f32, float* y, int n_in, int n_out, int T) {
        if (T <= kMaxT) {
            mmvq_dispatch(W.type, W.ptr, d_q8, y, n_in, n_out, T, st);
            return;
        }
        if (K::dense_i8_tc_type_ok(W.type) &&
            K::dense_i8_tc_prefill(d_f16_act, W.type, W.ptr, y, T, n_out, n_in, n_out, 0.0f, d_q8, d_q8_bytes, st)) {
            return;
        }
        // Fallback for types not in dense_i8_tc (e.g. Q4_0): slice in chunks of kMaxT
        for (int off = 0; off < T; off += kMaxT) {
            int cnt = std::min(kMaxT, T - off);
            K::native_quantize_q8_1(x_f32 + (size_t) off * n_in, d_q8, n_in, cnt, st);
            mmvq_dispatch(W.type, W.ptr, d_q8, y + (size_t) off * n_out, n_in, n_out, cnt, st);
        }
    }

    /// Core MLA compute given already-normalized input `d_in [T, n_embd]` -> writes attention output to `d_out [T, n_embd]`.
    void run_mla_core(const LayerW& L, const KvTier& kv, const float* d_in, int T, int pos0, int noncausal,
                      KvMode mode, int res_toks, size_t row_bytes) {
        prep_act(d_in, n_embd, T);
        dense_proj(L.q_a, d_in, d_q_lat, n_embd, q_lora, T);
        dense_proj(L.kv_a_mqa, d_in, d_kv_raw, n_embd, kv_lora + qk_rope, T);
        dense_proj(L.mla_gate, d_in, d_z, n_embd, n_heads * v_dim, T);

        k_gated_norm<<<T, 256, 0, st>>>(d_q_lat, L.q_a_norm.w, L.q_a_norm.gate_up, L.q_a_norm.gate_down, d_q_lat,
                                        q_lora, q_lora, q_lora, norm_rank, rms_eps, norm_gate_weight, alpha_q);
        prep_act(d_q_lat, q_lora, T);
        dense_proj(L.q_b, d_q_lat, d_q_full, q_lora, n_heads * (qk_nope + qk_rope), T);

        k_gated_norm<<<T, 256, 0, st>>>(d_kv_raw, L.kv_a_norm.w, L.kv_a_norm.gate_up, L.kv_a_norm.gate_down, d_c_kv,
                                        kv_lora, kv_lora + qk_rope, kv_lora, norm_rank, rms_eps, norm_gate_weight,
                                        alpha_kv);

        dispatch_mla_prep(kv, T, pos0, mode, res_toks);

        if (pos0 + T > res_toks && kv.h_ram) {
            const int t_start = std::max(0, res_toks - pos0);
            const int n_spill = T - t_start;
            const int ram_pos = (pos0 + t_start) - res_toks;
            CK(cudaMemcpyAsync(kv.h_ram + (size_t) ram_pos * row_bytes,
                               d_kv_spill_tmp + (size_t) t_start * row_bytes, (size_t) n_spill * row_bytes,
                               cudaMemcpyDeviceToHost, st));
        }

        if (T >= 8) {
            k_batched_mm_f16_t16<<<dim3(n_heads, (kv_lora + 7) / 8, (T + 15) / 16), 256, 0, st>>>(
                L.k_b_f16, d_q_nope, d_q_abs, n_heads, qk_nope, kv_lora, T);
        } else {
            k_batched_mv_f16<<<dim3(n_heads, (kv_lora + 7) / 8, T), 256, 0, st>>>(L.k_b_f16, d_q_nope, d_q_abs, n_heads,
                                                                                  qk_nope, kv_lora);
        }

        const int kv_len = pos0 + T;
        if (kv_len <= res_toks) {
            dispatch_mla_attn(kv.d_vram, T, pos0, 0, kv_len, 1, 1, noncausal, mode);
        } else {
            dispatch_mla_attn(kv.d_vram, T, pos0, 0, res_toks, 1, 0, noncausal, mode);
            for (int off = res_toks; off < kv_len; off += kKvStageToks) {
                const int cnt = std::min(kKvStageToks, kv_len - off);
                const int is_last = (off + cnt >= kv_len) ? 1 : 0;
                CK(cudaMemcpyAsync(d_kv_stage, kv.h_ram + (size_t) (off - res_toks) * row_bytes,
                                   (size_t) cnt * row_bytes, cudaMemcpyHostToDevice, st));
                dispatch_mla_attn(d_kv_stage, T, pos0, off, cnt, 0, is_last, noncausal, mode);
            }
        }

        if (T >= 8) {
            k_batched_mm_f16_t16<<<dim3(n_heads, (v_dim + 7) / 8, (T + 15) / 16), 256, 0, st>>>(
                L.v_b_f16, d_o_lat, d_gdn_y, n_heads, kv_lora, v_dim, T);
        } else {
            k_batched_mv_f16<<<dim3(n_heads, (v_dim + 7) / 8, T), 256, 0, st>>>(L.v_b_f16, d_o_lat, d_gdn_y, n_heads,
                                                                                kv_lora, v_dim);
        }

        k_mul_sigmoid<<<(T * n_heads * v_dim) / 256, 256, 0, st>>>(d_gdn_y, d_z, T * n_heads * v_dim);
        prep_act(d_gdn_y, n_heads * v_dim, T);
        dense_proj(L.attn_output, d_gdn_y, d_out, n_heads * v_dim, n_embd, T);
    }

    /// Run one standard MLA block (target model & MTP) with pre/post GatedNorm + residual (auto sub-chunks > kAttnT).
    void run_mla_block(const LayerW& L, const KvTier& kv, float* x_buf, int T, int pos0) {
        for (int s0 = 0; s0 < T; s0 += kAttnT) {
            const int sc = std::min(kAttnT, T - s0);
            float* xs = x_buf + (size_t) s0 * n_embd;
            k_gated_norm<<<sc, 256, 0, st>>>(xs, L.attn_norm.w, L.attn_norm.gate_up, L.attn_norm.gate_down, d_h, n_embd,
                                             n_embd, n_embd, norm_rank, rms_eps, norm_gate_weight, 1.0f);
            run_mla_core(L, kv, d_h, sc, pos0 + s0, 0, kv_mode, kv_res, kv_row_bytes);
            k_gated_norm<<<sc, 256, 0, st>>>(d_out, L.post_attn_norm.w, L.post_attn_norm.gate_up,
                                             L.post_attn_norm.gate_down, d_out, n_embd, n_embd, n_embd, norm_rank,
                                             rms_eps, norm_gate_weight, 1.0f);
            k_add_vec<<<(sc * n_embd) / 256, 256, 0, st>>>(xs, d_out, sc * n_embd);
        }
    }

    /// Append target hidden taps into all 5 DFlash2 KV caches at [pos0 .. pos0 + T - 1].
    /// When T <= kAttnT, taps are already in VRAM `d_df_taps`; when T > kAttnT, packs 128-tok slices from `h_df_taps_layer`.
    void dflash_observe(int T, int pos0) {
        const bool from_host = (T > kAttnT);
        if (from_host) CK(cudaStreamSynchronize(st));
        for (int s0 = 0; s0 < T; s0 += kAttnT) {
            const int sc = std::min(kAttnT, T - s0);
            const float* taps_s = d_df_taps + (size_t) s0 * Dflash2W::kLayers * n_embd;
            if (from_host) {
                for (int t = 0; t < sc; ++t) {
                    for (int k = 0; k < Dflash2W::kLayers; ++k) {
                        std::memcpy(h_df_taps_chunk + ((size_t) t * Dflash2W::kLayers + k) * n_embd,
                                    h_df_taps_layer[k] + (size_t) (s0 + t) * n_embd, (size_t) n_embd * sizeof(float));
                    }
                }
                CK(cudaMemcpyAsync(d_df_taps, h_df_taps_chunk,
                                   (size_t) sc * Dflash2W::kLayers * n_embd * sizeof(float), cudaMemcpyHostToDevice,
                                   st));
                taps_s = d_df_taps;
            }
            prep_act(taps_s, Dflash2W::kLayers * n_embd, sc);
            dense_proj(dflash2.fc, taps_s, d_h, Dflash2W::kLayers * n_embd, n_embd, sc);
            k_gated_norm<<<sc, 256, 0, st>>>(d_h, dflash2.hidden_norm.w, dflash2.hidden_norm.gate_up,
                                             dflash2.hidden_norm.gate_down, d_h, n_embd, n_embd, n_embd, norm_rank,
                                             rms_eps, norm_gate_weight, 1.0f);
            prep_act(d_h, n_embd, sc);
            for (int i = 0; i < Dflash2W::kLayers; ++i) {
                const auto& M = dflash2.layers[i].mla_ffn;
                const auto& kv = dflash2.kv[i];
                dense_proj(M.kv_a_mqa, d_h, d_kv_raw, n_embd, kv_lora + qk_rope, sc);
                k_gated_norm<<<sc, 256, 0, st>>>(d_kv_raw, M.kv_a_norm.w, M.kv_a_norm.gate_up, M.kv_a_norm.gate_down,
                                                 d_c_kv, kv_lora, kv_lora + qk_rope, kv_lora, norm_rank, rms_eps,
                                                 norm_gate_weight, alpha_kv);
                dispatch_mla_kv_only(kv, sc, pos0 + s0, df_kv_mode, df_kv_res);
                if (pos0 + s0 + sc > df_kv_res && kv.h_ram) {
                    const int t_start = std::max(0, df_kv_res - (pos0 + s0));
                    const int n_spill = sc - t_start;
                    const int ram_pos = (pos0 + s0 + t_start) - df_kv_res;
                    CK(cudaMemcpyAsync(kv.h_ram + (size_t) ram_pos * df_kv_row_bytes,
                                       d_kv_spill_tmp + (size_t) t_start * df_kv_row_bytes,
                                       (size_t) n_spill * df_kv_row_bytes, cudaMemcpyDeviceToHost, st));
                }
            }
        }
    }

    /// Run 5-layer GigaChat4 DFlash2 block (`block_size = 8`) + host-RAM candidate selector -> `drafts[0..6]`.
    void dflash_propose(int32_t anchor_tok, int pos0, int32_t* drafts_out) {
        auto t0 = Clock::now();
        constexpr int B = Dflash2W::kBlock;
        constexpr int S = Dflash2W::kSlots;
        constexpr int K_top = Dflash2W::kTopK;
        constexpr int R = Dflash2W::kRank;
        int32_t ids[B];
        ids[0] = anchor_tok;
        for (int i = 1; i < B; ++i) ids[i] = Dflash2W::kMaskTok;
        embed_tokens_host(ids, B, d_df_x);

        const dim3 conv_grid(n_embd / 256, B);
        for (int i = 0; i < Dflash2W::kLayers; ++i) {
            const auto& DL = dflash2.layers[i];
            const auto& M = DL.mla_ffn;
            // 1) Pre-attn GatedNorm + dynamic grouped conv (side 0) + non-causal MLA + conv (side 1) + post-norm + res
            k_gated_norm<<<B, 256, 0, st>>>(d_df_x, DL.input_norm.w, DL.input_norm.gate_up, DL.input_norm.gate_down,
                                            d_h, n_embd, n_embd, n_embd, norm_rank, rms_eps, norm_gate_weight, 1.0f);
            K::native_quantize_q8_1(d_h, d_q8, n_embd, B, st);
            mmvq_dispatch(DL.attn_conv.proj.type, DL.attn_conv.proj.ptr, d_q8, d_df_delta, n_embd, 4 * (n_embd / 16), B,
                          st);
            k_df_conv_apply<<<conv_grid, 256, 0, st>>>(d_h, DL.attn_conv.base, d_df_delta, d_df_conv_in, n_embd, 0);
            run_mla_core(M, dflash2.kv[i], d_df_conv_in, B, pos0, /*noncausal=*/1, df_kv_mode, df_kv_res,
                         df_kv_row_bytes);
            k_df_conv_apply<<<conv_grid, 256, 0, st>>>(d_out, DL.attn_conv.base, d_df_delta, d_df_conv_in, n_embd, 1);
            k_gated_norm<<<B, 256, 0, st>>>(d_df_conv_in, DL.post_self_attn_norm.w, DL.post_self_attn_norm.gate_up,
                                            DL.post_self_attn_norm.gate_down, d_out, n_embd, n_embd, n_embd, norm_rank,
                                            rms_eps, norm_gate_weight, 1.0f);
            k_add_vec<<<(B * n_embd) / 256, 256, 0, st>>>(d_df_x, d_out, B * n_embd);

            // 2) Pre-FFN GatedNorm + dynamic grouped conv (side 0) + dense 8192 FFN + conv (side 1) + post-norm + res
            k_gated_norm<<<B, 256, 0, st>>>(d_df_x, DL.ffn_norm.w, DL.ffn_norm.gate_up, DL.ffn_norm.gate_down, d_h,
                                            n_embd, n_embd, n_embd, norm_rank, rms_eps, norm_gate_weight, 1.0f);
            K::native_quantize_q8_1(d_h, d_q8, n_embd, B, st);
            mmvq_dispatch(DL.mlp_conv.proj.type, DL.mlp_conv.proj.ptr, d_q8, d_df_delta, n_embd, 4 * (n_embd / 16), B,
                          st);
            k_df_conv_apply<<<conv_grid, 256, 0, st>>>(d_h, DL.mlp_conv.base, d_df_delta, d_df_conv_in, n_embd, 0);
            K::native_quantize_q8_1(d_df_conv_in, d_q8, n_embd, B, st);
            mmvq_dispatch(M.ffn_gate.type, M.ffn_gate.ptr, d_q8, d_ff_g, n_embd, n_ff_dense, B, st);
            mmvq_dispatch(M.ffn_up.type, M.ffn_up.ptr, d_q8, d_ff_u, n_embd, n_ff_dense, B, st);
            k_swiglu_clamp<<<(B * n_ff_dense) / 256, 256, 0, st>>>(d_ff_g, d_ff_u, d_ff_h, swiglu_limit, B * n_ff_dense);
            K::native_quantize_q8_1(d_ff_h, d_q8, n_ff_dense, B, st);
            mmvq_dispatch(M.ffn_down.type, M.ffn_down.ptr, d_q8, d_out, n_ff_dense, n_embd, B, st);
            k_df_conv_apply<<<conv_grid, 256, 0, st>>>(d_out, DL.mlp_conv.base, d_df_delta, d_df_conv_in, n_embd, 1);
            k_gated_norm<<<B, 256, 0, st>>>(d_df_conv_in, DL.post_ffw_norm.w, DL.post_ffw_norm.gate_up,
                                            DL.post_ffw_norm.gate_down, d_out, n_embd, n_embd, n_embd, norm_rank,
                                            rms_eps, norm_gate_weight, 1.0f);
            k_add_vec<<<(B * n_embd) / 256, 256, 0, st>>>(d_df_x, d_out, B * n_embd);
        }

        // Final output norm on slots 0..6 (shift_label=true: row s proposes draft[s])
        k_gated_norm<<<S, 256, 0, st>>>(d_df_x, dflash2.output_norm.w, dflash2.output_norm.gate_up,
                                        dflash2.output_norm.gate_down, d_h, n_embd, n_embd, n_embd, norm_rank, rms_eps,
                                        norm_gate_weight, 1.0f);
        K::native_quantize_q8_1(d_h, d_q8, n_embd, S, st);
        mmvq_dispatch(lm_head.type, lm_head.ptr, d_q8, d_logits, n_embd, vocab_size, S, st);
        mmvq_dispatch(dflash2.selector_proj.type, dflash2.selector_proj.ptr, d_q8, d_df_sel_proj, n_embd, R, S, st);
        k_topk16_f32<<<S, 256, 0, st>>>(d_logits, d_df_cand_ids, d_df_cand_vals, vocab_size, logit_softcap);

        CK(cudaMemcpyAsync(h_df_cand_ids, d_df_cand_ids, (size_t) S * K_top * sizeof(int32_t), cudaMemcpyDeviceToHost,
                           st));
        CK(cudaMemcpyAsync(h_df_cand_vals, d_df_cand_vals, (size_t) S * K_top * sizeof(float), cudaMemcpyDeviceToHost,
                           st));
        CK(cudaMemcpyAsync(h_df_sel_proj, d_df_sel_proj, (size_t) S * R * sizeof(float), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));

        // 7-step greedy bigram candidate selector in host RAM (28K FMAs = ~0.03 ms, saves 125 MiB VRAM!)
        int32_t prev = anchor_tok;
        float prod[R];
        for (int s = 0; s < S; ++s) {
            if (prev < 0 || prev >= vocab_size) prev = 0;
            const uint16_t* pred_row = dflash2.h_pred_cb + (size_t) prev * R;
            const float* proj_row = h_df_sel_proj + (size_t) s * R;
            for (int j = 0; j < R; ++j) prod[j] = f16_to_f32_host(pred_row[j]) * proj_row[j];

            float best_sc = -1e30f;
            int32_t best_id = h_df_cand_ids[s * K_top];
            for (int c = 0; c < K_top; ++c) {
                int32_t cid = h_df_cand_ids[s * K_top + c];
                if (cid < 0 || cid >= vocab_size) continue;
                const uint16_t* succ_row = dflash2.h_succ_cb + (size_t) cid * R;
                float dot = 0.0f;
                for (int j = 0; j < R; ++j) dot += f16_to_f32_host(succ_row[j]) * prod[j];
                float sc = h_df_cand_vals[s * K_top + c] + dot;
                if (sc > best_sc || (sc == best_sc && cid < best_id)) {
                    best_sc = sc;
                    best_id = cid;
                }
            }
            drafts_out[s] = best_id;
            prev = best_id;
        }
        if (profile) prof_mtp_ms += ms_since(t0);
    }

    void launch_gdn_subchunk(const LayerW& L, float* xs, int sc, bool save_gdn_snaps) {
        k_gated_norm<<<sc, 256, 0, st>>>(xs, L.attn_norm.w, L.attn_norm.gate_up, L.attn_norm.gate_down, d_h, n_embd,
                                         n_embd, n_embd, norm_rank, rms_eps, norm_gate_weight, 1.0f);
        prep_act(d_h, n_embd, sc);
        dense_proj(L.attn_qkv, d_h, d_qkv, n_embd, 8192, sc);
        dense_proj(L.attn_gate, d_h, d_z, n_embd, 4096, sc);
        dense_proj(L.ssm_alpha, d_h, d_alpha, n_embd, gdn_hv, sc);
        dense_proj(L.ssm_beta, d_h, d_beta, n_embd, gdn_hv, sc);

        if (save_gdn_snaps) {
            CK(cudaMemcpyAsync(d_conv_snap[L.gdn_idx], d_conv_hist[L.gdn_idx], 8192 * 3 * sizeof(float),
                               cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(d_ssm_snap[L.gdn_idx], d_ssm_state[L.gdn_idx],
                               (size_t) gdn_hv * gdn_dk * gdn_dv * sizeof(float), cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(d_gdn_raw_qkv[L.gdn_idx], d_qkv, (size_t) sc * 8192 * sizeof(float),
                               cudaMemcpyDeviceToDevice, st));
        }
        float* gb_ptr = save_gdn_snaps ? d_gdn_gb_hist[L.gdn_idx] : d_gdn_gb;
        k_gc4_gdn_ab_batch<<<(sc * gdn_hv + 255) / 256, 256, 0, st>>>(d_alpha, d_beta, L.ssm_dt, L.ssm_a, gb_ptr, sc,
                                                                      gdn_hv);
        k_gc4_conv1d_l2_batch<<<64, 128, 0, st>>>(d_conv_hist[L.gdn_idx], d_qkv, L.ssm_conv, d_qkv, sc, 2 * gdn_hk,
                                                  rms_eps);
        if (sc > kMaxT) {
            k_gc4_gdn_cols_batch<<<gdn_hv * 4, dim3(32, 4), 0, st>>>(d_ssm_state[L.gdn_idx], d_qkv, gb_ptr, d_gdn_y, sc,
                                                                     gdn_hk, gdn_hv);
            k_gc4_gdn_out_norm<<<dim3(sc, gdn_hv), 128, 0, st>>>(d_gdn_y, d_z, L.ssm_norm, rms_eps, 2.0f, gdn_hv);
        } else {
            k_gc4_gdn_step_batch<<<gdn_hv, dim3(128, 4), 0, st>>>(d_ssm_state[L.gdn_idx], d_qkv, gb_ptr, d_z,
                                                                  L.ssm_norm, rms_eps, 2.0f, d_gdn_y, sc, gdn_hk,
                                                                  gdn_hv);
        }

        prep_act(d_gdn_y, 4096, sc);
        dense_proj(L.ssm_out, d_gdn_y, d_out, 4096, n_embd, sc);
        k_gated_norm<<<sc, 256, 0, st>>>(d_out, L.post_attn_norm.w, L.post_attn_norm.gate_up,
                                         L.post_attn_norm.gate_down, d_out, n_embd, n_embd, n_embd, norm_rank, rms_eps,
                                         norm_gate_weight, 1.0f);
        k_add_vec<<<(sc * n_embd) / 256, 256, 0, st>>>(xs, d_out, sc * n_embd);
    }

    void launch_moe_router_stage(const LayerW& L, int T) {
        const int n_ent = T * top_k;
        k_gated_norm<<<T, 256, 0, st>>>(d_x, L.ffn_norm.w, L.ffn_norm.gate_up, L.ffn_norm.gate_down, d_h, n_embd,
                                        n_embd, n_embd, norm_rank, rms_eps, norm_gate_weight, 1.0f);
        k_gc4_router<<<T, 256, 0, st>>>(d_h, L.router_w, L.router_bias, L.d_vram_mask, d_top_idx, d_top_w, n_embd,
                                        n_experts, top_k, route_scale, route_prior);
        CK(cudaMemcpyAsync(h_top_idx, d_top_idx, (size_t) n_ent * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(h_x_norm, d_h, (size_t) T * n_embd * sizeof(float), cudaMemcpyDeviceToHost, st));
    }

    void launch_moe_shexp_stage(const LayerW& L, int T) {
        for (int s0 = 0; s0 < T; s0 += kAttnT) {
            const int sc = std::min(kAttnT, T - s0);
            const float* hs = d_h + (size_t) s0 * n_embd;
            float* shs = d_shared + (size_t) s0 * n_embd;
            prep_act(hs, n_embd, sc);
            dense_proj(L.shexp_gate, hs, d_ff_g, n_embd, n_ff_moe, sc);
            dense_proj(L.shexp_up, hs, d_ff_u, n_embd, n_ff_moe, sc);
            k_swiglu_clamp<<<(sc * n_ff_moe) / 256, 256, 0, st>>>(d_ff_g, d_ff_u, d_ff_h, swiglu_limit, sc * n_ff_moe);
            prep_act(d_ff_h, n_ff_moe, sc);
            dense_proj(L.shexp_down, d_ff_h, shs, n_ff_moe, n_embd, sc);
        }
        K::quantize_q8_1_rows(d_h, T, n_embd, d_q8, st);
    }

    void launch_post_ffn_stage(int l, const LayerW& L, int T) {
        k_gated_norm<<<T, 256, 0, st>>>(d_out, L.post_ffw_norm.w, L.post_ffw_norm.gate_up, L.post_ffw_norm.gate_down,
                                        d_out, n_embd, n_embd, n_embd, norm_rank, rms_eps, norm_gate_weight, 1.0f);
        k_add_vec<<<(T * n_embd) / 256, 256, 0, st>>>(d_x, d_out, T * n_embd);
        if (d_cvec_scale && l < (int) d_cvec1.size() && d_cvec1[l] != nullptr) {
            k_cvec_apply<<<T, 256, 0, st>>>(d_x, d_cvec1[l], d_cvec2[l], n_embd, d_cvec_scale, cvec_mode);
        }
        if (dflash2.loaded && (l == 1 || l == 8 || l == 15 || l == 22 || l == 29)) {
            int tap_idx = (l - 1) / 7;
            if (T <= kAttnT) {
                k_copy_tap<<<dim3(n_embd / 256, T), 256, 0, st>>>(d_df_taps, d_x, tap_idx, n_embd);
            } else {
                CK(cudaMemcpyAsync(h_df_taps_layer[tap_idx], d_x, (size_t) T * n_embd * sizeof(float),
                                   cudaMemcpyDeviceToHost, st));
            }
        }
    }

    /// Lazily capture CUDA Graphs for the steady-state speculative verify width `T` (collapses ~600 WDDM launches -> ~118!).
    void ensure_verify_graphs(int T) {
        if (graphs_captured) return;
        CK(cudaStreamSynchronize(st));
        graph_T = T;
        g_gdn_verify.assign(n_layers, nullptr);
        g_moe_router.assign(n_layers, nullptr);
        g_moe_shexp.assign(n_layers, nullptr);
        g_post_ffn.assign(n_layers, nullptr);

        auto cap = [&](auto fn) -> cudaGraphExec_t {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
            fn();
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CK(cudaGraphDestroy(g));
            return exec;
        };

        for (int l = 0; l < n_layers; ++l) {
            const auto& L = layers[l];
            if (L.is_gdn) {
                g_gdn_verify[l] = cap([&]() { launch_gdn_subchunk(L, d_x, T, true); });
            }
            if (L.is_moe) {
                g_moe_router[l] = cap([&]() { launch_moe_router_stage(L, T); });
                g_moe_shexp[l] = cap([&]() { launch_moe_shexp_stage(L, T); });
            }
            g_post_ffn[l] = cap([&]() { launch_post_ffn_stage(l, L, T); });
        }
        graphs_captured = true;
    }

    /// Batched forward over T tokens [toks[0..T-1]] at positions [pos0..pos0+T-1] (1 <= T <= kPrefillT).
    /// When `save_gdn_snaps` is true (T <= kMaxT), snapshots pre-verify GDN state + raw per-token GDN inputs for replay rollback.
    /// When `last_row_only` is true, `need_logits` computes logits only for token `T - 1` into `h_logits[0..vocab_size)`.
    void forward_tokens(const int32_t* toks, int T, int pos0, bool need_logits, bool save_gdn_snaps = false,
                        bool last_row_only = false) {
        embed_tokens_host(toks, T, d_x);
        const bool want_graph = save_gdn_snaps && !profile && !capture_hidden && T <= kMaxT;
        if (want_graph && !graphs_captured) ensure_verify_graphs(T);
        const bool use_graph = want_graph && graphs_captured && T == graph_T;

        for (int l = 0; l < n_layers; ++l) {
            auto& L = layers[l];
            auto t_a = Clock::now();

            if (L.is_gdn) {
                if (use_graph && g_gdn_verify[l]) {
                    CK(cudaGraphLaunch(g_gdn_verify[l], st));
                } else {
                    for (int s0 = 0; s0 < T; s0 += kAttnT) {
                        const int sc = std::min(kAttnT, T - s0);
                        launch_gdn_subchunk(L, d_x + (size_t) s0 * n_embd, sc, save_gdn_snaps);
                    }
                }
            } else {
                run_mla_block(L, kv_tiers[L.mla_idx], d_x, T, pos0);
            }
            if (profile) {
                CK(cudaStreamSynchronize(st));
                double dt = ms_since(t_a);
                prof_attn_ms += dt;
                if (L.is_gdn) prof_gdn_ms += dt;
                else prof_mla_ms += dt;
            }

            // Pre-FFN + Dense/MoE
            auto t_s = Clock::now();
            if (!L.is_moe) {
                k_gated_norm<<<T, 256, 0, st>>>(d_x, L.ffn_norm.w, L.ffn_norm.gate_up, L.ffn_norm.gate_down, d_h,
                                                n_embd, n_embd, n_embd, norm_rank, rms_eps, norm_gate_weight, 1.0f);
                for (int s0 = 0; s0 < T; s0 += kAttnT) {
                    const int sc = std::min(kAttnT, T - s0);
                    const float* hs = d_h + (size_t) s0 * n_embd;
                    float* os = d_out + (size_t) s0 * n_embd;
                    prep_act(hs, n_embd, sc);
                    dense_proj(L.ffn_gate, hs, d_ff_g, n_embd, n_ff_dense, sc);
                    dense_proj(L.ffn_up, hs, d_ff_u, n_embd, n_ff_dense, sc);
                    k_swiglu_clamp<<<(sc * n_ff_dense) / 256, 256, 0, st>>>(d_ff_g, d_ff_u, d_ff_h, swiglu_limit,
                                                                            sc * n_ff_dense);
                    prep_act(d_ff_h, n_ff_dense, sc);
                    dense_proj(L.ffn_down, d_ff_h, os, n_ff_dense, n_embd, sc);
                }
            } else if (T > kMaxT) {
                // High-throughput prefill MoE (T in 9..kPrefillT):
                // 1) Pre-FFN norm + router + D2H of top_idx & top_w ONLY (no h_x_norm copy!)
                const int n_ent = T * top_k;
                k_gated_norm<<<T, 256, 0, st>>>(d_x, L.ffn_norm.w, L.ffn_norm.gate_up, L.ffn_norm.gate_down, d_h,
                                                n_embd, n_embd, n_embd, norm_rank, rms_eps, norm_gate_weight, 1.0f);
                k_gc4_router<<<T, 256, 0, st>>>(d_h, L.router_w, L.router_bias, L.d_vram_mask, d_top_idx, d_top_w,
                                                n_embd, n_experts, top_k, route_scale, route_prior);
                CK(cudaMemcpyAsync(h_top_idx, d_top_idx, (size_t) n_ent * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(h_top_w, d_top_w, (size_t) n_ent * sizeof(float), cudaMemcpyDeviceToHost, st));
                CK(cudaEventRecord(ev_route, st));

                // 2) Shared expert directly into d_out (overlaps host wait on ev_route; ZERO d_shared / d_moe_parts!)
                for (int s0 = 0; s0 < T; s0 += kAttnT) {
                    const int sc = std::min(kAttnT, T - s0);
                    const float* hs = d_h + (size_t) s0 * n_embd;
                    float* os = d_out + (size_t) s0 * n_embd;
                    prep_act(hs, n_embd, sc);
                    dense_proj(L.shexp_gate, hs, d_ff_g, n_embd, n_ff_moe, sc);
                    dense_proj(L.shexp_up, hs, d_ff_u, n_embd, n_ff_moe, sc);
                    k_swiglu_clamp<<<(sc * n_ff_moe) / 256, 256, 0, st>>>(d_ff_g, d_ff_u, d_ff_h, swiglu_limit,
                                                                          sc * n_ff_moe);
                    prep_act(d_ff_h, n_ff_moe, sc);
                    dense_proj(L.shexp_down, d_ff_h, os, n_ff_moe, n_embd, sc);
                }

                CK(cudaEventSynchronize(ev_route));
                if (profile) prof_shexp_ms += ms_since(t_s);

                // 3) Deduplicate routed pairs across all T tokens (dynamic vectors so stack stays tiny)
                auto t_m = Clock::now();
                struct PrefillGrp {
                    int exp = -1;
                    int off = 0;
                    int nt = 0;
                    std::vector<int32_t> tok;
                    std::vector<float> w;
                };
                static thread_local PrefillGrp pf_grps[192];
                for (int e = 0; e < n_experts; ++e) {
                    pf_grps[e].exp = e;
                    pf_grps[e].nt = 0;
                    pf_grps[e].tok.clear();
                    pf_grps[e].w.clear();
                }
                for (int t = 0; t < T; ++t) {
                    for (int k = 0; k < top_k; ++k) {
                        int idx = t * top_k + k;
                        int e = h_top_idx[idx];
                        ++exp_counts[l][e];
                        pf_grps[e].tok.push_back(t);
                        pf_grps[e].w.push_back(h_top_w[idx]);
                        ++pf_grps[e].nt;
                    }
                }
                int vram_list[192], miss_list[192];
                int n_vg = 0, n_mg = 0;
                for (int e = 0; e < n_experts; ++e) {
                    if (pf_grps[e].nt == 0) continue;
                    if (L.vram_ptrs[e] != 0) vram_list[n_vg++] = e;
                    else miss_list[n_mg++] = e;
                }

                const uint64_t lru_now = ++L.lru_clock;
                for (int i = 0; i < n_vg; ++i) {
                    int s = L.exp_slot[vram_list[i]];
                    if (s >= 0) L.slot_lru[s] = lru_now;
                }
                if (n_mg > 1) {
                    std::sort(miss_list, miss_list + n_mg,
                              [&](int a, int b) { return pf_grps[a].nt > pf_grps[b].nt; });
                }
                if (profile) {
                    for (int i = 0; i < n_vg; ++i) prof_vram_hits += pf_grps[vram_list[i]].nt;
                    for (int i = 0; i < n_mg; ++i) prof_pcie_hits += pf_grps[miss_list[i]].nt;
                }

                // Pack ALL routed (tok, weight) indices contiguously and upload in ONE H2D transfer!
                int pack_off = 0;
                auto pack_list = [&](const int* lst, int cnt) {
                    for (int i = 0; i < cnt; ++i) {
                        auto& G = pf_grps[lst[i]];
                        G.off = pack_off;
                        std::memcpy(h_ent_tok + pack_off, G.tok.data(), (size_t) G.nt * sizeof(int32_t));
                        std::memcpy(h_ent_w + pack_off, G.w.data(), (size_t) G.nt * sizeof(float));
                        pack_off += G.nt;
                    }
                };
                pack_list(vram_list, n_vg);
                pack_list(miss_list, n_mg);
                if (pack_off > 0) {
                    CK(cudaMemcpyAsync(d_ent_tok, h_ent_tok, (size_t) pack_off * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, st));
                    CK(cudaMemcpyAsync(d_ent_w, h_ent_w, (size_t) pack_off * sizeof(float),
                                       cudaMemcpyHostToDevice, st));
                }

                // 4) Run 100% of experts on GPU INT8 Tensor Cores with direct weighted accumulation into d_out!
                auto run_expert_tc = [&](const uint8_t* blob, int off, int nt) {
                    for (int r0 = 0; r0 < nt; r0 += 256) {
                        const int rc = std::min(256, nt - r0);
                        const int32_t* t_ptr = d_ent_tok + off + r0;
                        const float* w_ptr = d_ent_w + off + r0;
                        k_gather_f32_to_f16<<<dim3(n_embd / 256, rc), 256, 0, st>>>(d_h, t_ptr, d_exp_x_f16, n_embd);
                        if (!K::dense_i8_tc_prefill(d_exp_x_f16, L.exp_layout.gu_type, blob, d_exp_gu_f32, rc,
                                                    2 * n_ff_moe, n_embd, 2 * n_ff_moe, 0.0f, d_q8, d_q8_bytes, st)) {
                            std::fprintf(stderr, "strata-gc4: dense_i8_tc_prefill failed for gu_type=%d\n",
                                         L.exp_layout.gu_type);
                            std::exit(1);
                        }
                        k_swiglu_split_to_f16<<<dim3(n_ff_moe / 256, rc), 256, 0, st>>>(d_exp_gu_f32, d_exp_h_f16,
                                                                                        n_ff_moe, swiglu_limit);
                        if (!K::dense_i8_tc_prefill(d_exp_h_f16, L.exp_layout.d_type, blob + L.exp_layout.down_off,
                                                    d_exp_out_f32, rc, n_embd, n_ff_moe, n_embd, 0.0f, d_q8, d_q8_bytes,
                                                    st)) {
                            std::fprintf(stderr, "strata-gc4: dense_i8_tc_prefill failed for d_type=%d\n",
                                         L.exp_layout.d_type);
                            std::exit(1);
                        }
                        k_accum_weighted_rows<<<dim3(n_embd / 256, rc), 256, 0, st>>>(d_out, d_exp_out_f32, t_ptr,
                                                                                      w_ptr, n_embd);
                    }
                };

                // VRAM hits first (runs on GPU while DMA preloads miss experts!)
                for (int i = 0; i < n_vg; ++i) {
                    int e = vram_list[i];
                    run_expert_tc(reinterpret_cast<const uint8_t*>(L.vram_ptrs[e]), pf_grps[e].off, pf_grps[e].nt);
                }

                // Promote top missed experts into any free LRU slots
                const int avail_victims = std::max(0, L.n_vram_slots - n_vg);
                const int n_promote = (L.n_vram_slots > 0) ? std::min(n_mg, avail_victims) : 0;
                const size_t lbytes = L.exp_layout.bytes;
                if (n_promote > 0) {
                    CK(cudaStreamWaitEvent(st_dma, L.ev_layer_done, 0));
                    for (int i = 0; i < n_promote; ++i) {
                        int victim = -1;
                        uint64_t best_ts = UINT64_MAX;
                        for (int s = 0; s < L.n_vram_slots; ++s) {
                            if (L.slot_lru[s] < lru_now && L.slot_lru[s] < best_ts) {
                                best_ts = L.slot_lru[s];
                                victim = s;
                            }
                        }
                        int e = miss_list[i];
                        int old_e = L.slot_exp[victim];
                        L.exp_slot[old_e] = -1;
                        L.vram_ptrs[old_e] = 0;
                        L.h_vram_mask[old_e] = 0;
                        L.slot_exp[victim] = e;
                        L.exp_slot[e] = victim;
                        L.slot_lru[victim] = lru_now;
                        uint8_t* slot_dst = L.d_vram_slab + (size_t) victim * lbytes;
                        L.vram_ptrs[e] = (uint64_t) (uintptr_t) slot_dst;
                        L.h_vram_mask[e] = 1;
                        CK(cudaMemcpyAsync(slot_dst, L.host_ptrs[e], lbytes, cudaMemcpyHostToDevice, st_dma));
                    }
                    CK(cudaEventRecord(ev_dma_lru, st_dma));
                    CK(cudaStreamWaitEvent(st, ev_dma_lru, 0));
                    for (int i = 0; i < n_promote; ++i) {
                        int e = miss_list[i];
                        run_expert_tc(reinterpret_cast<const uint8_t*>(L.vram_ptrs[e]), pf_grps[e].off, pf_grps[e].nt);
                    }
                    if (route_prior != 0.0f) {
                        CK(cudaMemcpyAsync(L.d_vram_mask, L.h_vram_mask, (size_t) n_experts, cudaMemcpyHostToDevice,
                                           st));
                    }
                }

                // Double-buffered PCIe DMA streaming of ALL remaining missed experts (8 experts/bank, full overlap!)
                if (n_mg > n_promote && d_pcie_stage[0]) {
                    int db_wave = 0;
                    for (int d0 = n_promote; d0 < n_mg; d0 += kDmaBankExperts) {
                        const int cnt = std::min(kDmaBankExperts, n_mg - d0);
                        const int bank = (db_wave++) & 1;
                        CK(cudaStreamWaitEvent(st_dma, ev_dma_free[bank], 0));
                        for (int i = 0; i < cnt; ++i) {
                            CK(cudaMemcpyAsync(d_pcie_stage[bank] + (size_t) i * expert_blob_bytes,
                                               L.host_ptrs[miss_list[d0 + i]], lbytes, cudaMemcpyHostToDevice, st_dma));
                        }
                        CK(cudaEventRecord(ev_dma[bank], st_dma));
                        CK(cudaStreamWaitEvent(st, ev_dma[bank], 0));
                        for (int i = 0; i < cnt; ++i) {
                            int e = miss_list[d0 + i];
                            run_expert_tc(d_pcie_stage[bank] + (size_t) i * expert_blob_bytes, pf_grps[e].off,
                                          pf_grps[e].nt);
                        }
                        CK(cudaEventRecord(ev_dma_free[bank], st));
                    }
                }
                if (n_vg > 0 || n_promote > 0) CK(cudaEventRecord(L.ev_layer_done, st));
                if (profile) {
                    CK(cudaStreamSynchronize(st));
                    prof_moe_ms += ms_since(t_m);
                }
            } else {
                // Decode / speculative verify MoE (T <= kMaxT): CUDA Graph + LRU VRAM + PCIe DMA + CPU pool overlap!
                // 1) Pre-FFN norm + router + D2H, record ev_route
                if (use_graph && g_moe_router[l]) {
                    CK(cudaGraphLaunch(g_moe_router[l], st));
                } else {
                    launch_moe_router_stage(L, T);
                }
                CK(cudaEventRecord(ev_route, st));

                // 2) Shared expert + Q8 quant on GPU while host waits on ev_route
                if (use_graph && g_moe_shexp[l]) {
                    CK(cudaGraphLaunch(g_moe_shexp[l], st));
                } else {
                    launch_moe_shexp_stage(L, T);
                }

                CK(cudaEventSynchronize(ev_route));
                if (profile) prof_shexp_ms += ms_since(t_s);

                // 3) Deduplicate routed experts across all T tokens into unique groups!
                auto t_m = Clock::now();
                struct ExpGrp {
                    int exp;
                    int nt;
                    int tok[kMaxT];
                    int dst[kMaxT];
                };
                ExpGrp vram_grps[64], miss_grps[64];
                int n_vg = 0, n_mg = 0;
                int exp_to_vg[192], exp_to_mg[192];
                std::memset(exp_to_vg, -1, sizeof(exp_to_vg));
                std::memset(exp_to_mg, -1, sizeof(exp_to_mg));

                for (int t = 0; t < T; ++t) {
                    for (int k = 0; k < top_k; ++k) {
                        int e = h_top_idx[t * top_k + k];
                        int dst = t * top_k + k;
                        ++exp_counts[l][e];
                        if (L.vram_ptrs[e] != 0) {
                            int g = exp_to_vg[e];
                            if (g < 0) {
                                g = n_vg++;
                                exp_to_vg[e] = g;
                                vram_grps[g].exp = e;
                                vram_grps[g].nt = 0;
                            }
                            int p = vram_grps[g].nt++;
                            vram_grps[g].tok[p] = t;
                            vram_grps[g].dst[p] = dst;
                        } else {
                            int g = exp_to_mg[e];
                            if (g < 0) {
                                g = n_mg++;
                                exp_to_mg[e] = g;
                                miss_grps[g].exp = e;
                                miss_grps[g].nt = 0;
                            }
                            int p = miss_grps[g].nt++;
                            miss_grps[g].tok[p] = t;
                            miss_grps[g].dst[p] = dst;
                        }
                    }
                }

                // Dynamic LRU touch for all active VRAM hits (pins them so they cannot be evicted in this batch!)
                const uint64_t lru_now = ++L.lru_clock;
                for (int g = 0; g < n_vg; ++g) {
                    int s = L.exp_slot[vram_grps[g].exp];
                    if (s >= 0) L.slot_lru[s] = lru_now;
                }

                // Sort misses by token count descending so the hottest missed experts get PCIe DMA + LRU promotion!
                if (n_mg > 1) {
                    std::sort(miss_grps, miss_grps + n_mg,
                              [](const ExpGrp& a, const ExpGrp& b) { return a.nt > b.nt; });
                }

                int n_dma = 0;
                if (n_mg > 0 && d_pcie_stage[0] && pcie_frac > 0.0f) {
                    int dma_cap = 2 * kDmaBankExperts;
                    n_dma = std::min(std::min(n_mg, dma_cap), (int) std::lround(n_mg * pcie_frac));
                }
                const int n_cpu_g = n_mg - n_dma;
                if (profile) {
                    for (int g = 0; g < n_vg; ++g) prof_vram_hits += vram_grps[g].nt;
                    for (int g = 0; g < n_dma; ++g) prof_pcie_hits += miss_grps[g].nt;
                    for (int g = n_dma; g < n_mg; ++g) prof_cpu_misses += miss_grps[g].nt;
                }

                // 4) Queue ALL GPU waves asynchronously (VRAM + LRU-promoted + double-buffered overflow DMA waves!)
                int wave_idx = 0;
                int ptr_off = 0, start_off = 0, ent_off = 0;
                auto queue_gpu_wave = [&](const ExpGrp* grps, int ng, int dma_bank, bool wait_lru_dma) {
                    if (ng <= 0) return;
                    const int w = wave_idx++;
                    const int po = ptr_off, so = start_off, eo = ent_off;
                    int ne = 0;
                    for (int i = 0; i < ng; ++i) {
                        h_grp_ptr[po + i] = (dma_bank >= 0)
                            ? (unsigned long long) (uintptr_t) (d_pcie_stage[dma_bank] + (size_t) i * expert_blob_bytes)
                            : (unsigned long long) L.vram_ptrs[grps[i].exp];
                        h_grp_start[so + i] = ne;
                        for (int p = 0; p < grps[i].nt; ++p) {
                            h_ent_dst[eo + ne] = grps[i].dst[p];
                            h_ent_tok[eo + ne] = grps[i].tok[p];
                            ++ne;
                        }
                    }
                    h_grp_start[so + ng] = ne;
                    h_n_groups[w] = ng;
                    ptr_off += ng;
                    start_off += ng + 1;
                    ent_off += ne;

                    if (dma_bank >= 0) {
                        CK(cudaStreamWaitEvent(st_dma, ev_dma_free[dma_bank], 0));
                        const size_t lbytes = L.exp_layout.bytes;
                        for (int i = 0; i < ng; ++i) {
                            CK(cudaMemcpyAsync(d_pcie_stage[dma_bank] + (size_t) i * expert_blob_bytes,
                                               L.host_ptrs[grps[i].exp], lbytes, cudaMemcpyHostToDevice, st_dma));
                        }
                        CK(cudaEventRecord(ev_dma[dma_bank], st_dma));
                        CK(cudaStreamWaitEvent(st, ev_dma[dma_bank], 0));
                    } else if (wait_lru_dma) {
                        CK(cudaStreamWaitEvent(st, ev_dma_lru, 0));
                    }
                    CK(cudaMemcpyAsync(d_grp_ptr + po, h_grp_ptr + po, (size_t) ng * sizeof(unsigned long long),
                                       cudaMemcpyHostToDevice, st));
                    CK(cudaMemcpyAsync(d_grp_start + so, h_grp_start + so, (size_t) (ng + 1) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, st));
                    CK(cudaMemcpyAsync(d_n_groups + w, h_n_groups + w, sizeof(int32_t), cudaMemcpyHostToDevice, st));
                    CK(cudaMemcpyAsync(d_ent_dst + eo, h_ent_dst + eo, (size_t) ne * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, st));
                    CK(cudaMemcpyAsync(d_ent_tok + eo, h_ent_tok + eo, (size_t) ne * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, st));
                    K::native_expert_grouped(L.exp_layout, d_grp_ptr + po, d_grp_start + so, d_n_groups + w,
                                             d_ent_dst + eo, d_ent_tok + eo, ng, ne, d_q8, d_moe_scratch, d_moe_parts,
                                             st, ng);
                    if (dma_bank >= 0) CK(cudaEventRecord(ev_dma_free[dma_bank], st));
                };

                // Launch VRAM hits FIRST (runs on GPU in parallel with LRU DMA transfers on st_dma!)
                queue_gpu_wave(vram_grps, n_vg, -1, false);

                // Promote up to min(n_dma, free LRU victim slots) directly into L.d_vram_slab!
                const int avail_victims = std::max(0, L.n_vram_slots - n_vg);
                const int n_promote = (L.n_vram_slots > 0) ? std::min(n_dma, avail_victims) : 0;
                if (n_promote > 0) {
                    CK(cudaStreamWaitEvent(st_dma, L.ev_layer_done, 0));
                    const size_t lbytes = L.exp_layout.bytes;
                    for (int i = 0; i < n_promote; ++i) {
                        int victim = -1;
                        uint64_t best_ts = UINT64_MAX;
                        for (int s = 0; s < L.n_vram_slots; ++s) {
                            if (L.slot_lru[s] < lru_now && L.slot_lru[s] < best_ts) {
                                best_ts = L.slot_lru[s];
                                victim = s;
                            }
                        }
                        int e = miss_grps[i].exp;
                        int old_e = L.slot_exp[victim];
                        L.exp_slot[old_e] = -1;
                        L.vram_ptrs[old_e] = 0;
                        L.h_vram_mask[old_e] = 0;
                        L.slot_exp[victim] = e;
                        L.exp_slot[e] = victim;
                        L.slot_lru[victim] = lru_now;
                        uint8_t* slot_dst = L.d_vram_slab + (size_t) victim * lbytes;
                        L.vram_ptrs[e] = (uint64_t) (uintptr_t) slot_dst;
                        L.h_vram_mask[e] = 1;
                        CK(cudaMemcpyAsync(slot_dst, L.host_ptrs[e], lbytes, cudaMemcpyHostToDevice, st_dma));
                    }
                    CK(cudaEventRecord(ev_dma_lru, st_dma));
                    queue_gpu_wave(miss_grps, n_promote, -1, true);
                    if (route_prior != 0.0f) {
                        CK(cudaMemcpyAsync(L.d_vram_mask, L.h_vram_mask, (size_t) n_experts, cudaMemcpyHostToDevice,
                                           st));
                    }
                }
                int db_wave = 0;
                for (int d0 = n_promote; d0 < n_dma; d0 += kDmaBankExperts) {
                    int cnt = std::min(kDmaBankExperts, n_dma - d0);
                    queue_gpu_wave(miss_grps + d0, cnt, (db_wave++) & 1, false);
                }
                if (wave_idx > 0) CK(cudaEventRecord(L.ev_layer_done, st));

                // 5) Simultaneously run remaining CPU miss groups (deduplicated across T tokens + row-split!)
#if defined(STRATA_GC4_CPU_POOL)
                if (n_cpu_g > 0) {
                    for (int t = 0; t < T; ++t) {
                        CPU::native_quant_act(L.cpu_fmt, h_x_norm + (size_t) t * n_embd,
                                              cpu_act_q.data() + (size_t) t * 4096);
                    }
                    int grp_off[64];
                    int tot_ce = 0;
                    for (int g = 0; g < n_cpu_g; ++g) {
                        grp_off[g] = tot_ce;
                        tot_ce += miss_grps[n_dma + g].nt;
                    }

                    constexpr int kGuChunks = 12;   // 768 / 12 = 64 rows
                    constexpr int kDnChunks = 16;   // 2560 / 16 = 160 rows
                    const ExpGrp* cgrps = miss_grps + n_dma;
                    struct CpuGuCtx {
                        const LayerW* L;
                        const uint8_t* act;
                        const ExpGrp* grps;
                        const int* goff;
                        float* ff;
                    } gu_ctx{&L, cpu_act_q.data(), cgrps, grp_off, cpu_ff_buf.data()};
                    cpu_pool->run_range(
                        n_cpu_g * kGuChunks,
                        [](void* p, int tid) {
                            auto* c = (CpuGuCtx*) p;
                            int g = tid / kGuChunks;
                            int ch = tid % kGuChunks;
                            const auto& G = c->grps[g];
                            const uint8_t* blob = c->L->host_ptrs[G.exp];
                            const void* acts[kMaxT];
                            float* ffs[kMaxT];
                            for (int i = 0; i < G.nt; ++i) {
                                acts[i] = c->act + (size_t) G.tok[i] * 4096;
                                ffs[i] = c->ff + (size_t) (c->goff[g] + i) * 768;
                            }
                            CPU::native_gu_rows(c->L->cpu_fmt, blob, acts, G.nt, ffs, ch * 64, (ch + 1) * 64);
                        },
                        &gu_ctx);

                    for (int i = 0; i < tot_ce; ++i) {
                        CPU::native_quant_h(L.cpu_fmt, cpu_ff_buf.data() + (size_t) i * 768,
                                            cpu_hq_buf.data() + (size_t) i * 1024);
                    }

                    for (int g = 0; g < n_cpu_g; ++g) {
                        const auto& G = cgrps[g];
                        for (int i = 0; i < G.nt; ++i) h_cpu_dst[grp_off[g] + i] = G.dst[i];
                    }
                    struct CpuDnCtx {
                        const LayerW* L;
                        const ExpGrp* grps;
                        const int* goff;
                        const uint8_t* hq;
                        float* parts;
                        int n_embd;
                    } dn_ctx{&L, cgrps, grp_off, cpu_hq_buf.data(), h_cpu_parts, n_embd};
                    cpu_pool->run_range(
                        n_cpu_g * kDnChunks,
                        [](void* p, int tid) {
                            auto* c = (CpuDnCtx*) p;
                            int g = tid / kDnChunks;
                            int ch = tid % kDnChunks;
                            const auto& G = c->grps[g];
                            const uint8_t* blob = c->L->host_ptrs[G.exp];
                            const void* hqs[kMaxT];
                            float* outs[kMaxT];
                            for (int i = 0; i < G.nt; ++i) {
                                hqs[i] = c->hq + (size_t) (c->goff[g] + i) * 1024;
                                outs[i] = c->parts + (size_t) (c->goff[g] + i) * c->n_embd;
                            }
                            CPU::native_down_rows(c->L->cpu_fmt, blob, hqs, G.nt, outs, ch * 160, (ch + 1) * 160);
                        },
                        &dn_ctx);

                    CK(cudaMemcpyAsync(d_cpu_dst, h_cpu_dst, (size_t) tot_ce * sizeof(int32_t), cudaMemcpyHostToDevice,
                                       st));
                    CK(cudaMemcpyAsync(d_cpu_parts_tmp, h_cpu_parts, (size_t) tot_ce * n_embd * sizeof(float),
                                       cudaMemcpyHostToDevice, st));
                    k_scatter_rows<<<dim3(n_embd / 256, tot_ce), 256, 0, st>>>(d_moe_parts, d_cpu_parts_tmp, d_cpu_dst,
                                                                               n_embd);
                }
#endif
                if (T == 1) {
                    K::native_moe_combine(d_moe_parts, d_top_w, d_shared, d_out, n_embd, top_k, st);
                } else {
                    K::native_moe_combine_multi(d_moe_parts, d_top_w, d_shared, d_out, n_embd, top_k, T, st);
                }
                if (profile) {
                    CK(cudaStreamSynchronize(st));
                    prof_moe_ms += ms_since(t_m);
                }
            }

            // Post-FFN GatedNorm + residual + cvec + DFlash2 tap copy (graphed for verify!)
            if (use_graph && g_post_ffn[l]) {
                CK(cudaGraphLaunch(g_post_ffn[l], st));
            } else {
                launch_post_ffn_stage(l, L, T);
            }
            if (capture_hidden && need_logits) {
                CK(cudaMemcpyAsync(captured_hidden.data() + (size_t) l * n_embd,
                                   d_x + (size_t) (T - 1) * n_embd, (size_t) n_embd * sizeof(float),
                                   cudaMemcpyDeviceToHost, st));
            }
        }

        // Feed DFlash2 context KV cache for all T tokens (safe for speculative verify too: rejected tail is overwritten)
        if (dflash2.loaded) {
            auto t_df = Clock::now();
            dflash_observe(T, pos0);
            if (profile) {
                CK(cudaStreamSynchronize(st));
                prof_df_obs_ms += ms_since(t_df);
            }
        }

        // Save pre-output-norm hidden states for MTP drafting
        if (mtp.loaded && d_last_h) {
            CK(cudaMemcpyAsync(d_last_h, d_x, (size_t) T * n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st));
        }

        if (need_logits) {
            auto t_hd = Clock::now();
            const int n_out_tok = last_row_only ? 1 : T;
            const float* x_head = last_row_only ? (d_x + (size_t) (T - 1) * n_embd) : d_x;
            k_gated_norm<<<n_out_tok, 256, 0, st>>>(x_head, output_norm.w, output_norm.gate_up, output_norm.gate_down,
                                                    d_h, n_embd, n_embd, n_embd, norm_rank, rms_eps, norm_gate_weight,
                                                    1.0f);
            K::native_quantize_q8_1(d_h, d_q8, n_embd, n_out_tok, st);
            mmvq_dispatch(lm_head.type, lm_head.ptr, d_q8, d_logits, n_embd, vocab_size, n_out_tok, st);
            k_softcap<<<(n_out_tok * vocab_size + 255) / 256, 256, 0, st>>>(d_logits, logit_softcap,
                                                                            n_out_tok * vocab_size);
            CK(cudaMemcpyAsync(h_logits.data(), d_logits, (size_t) n_out_tok * vocab_size * sizeof(float),
                               cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (profile) prof_head_ms += ms_since(t_hd);
        }
        if (profile) prof_toks += T;
    }

    /// Run 1 Recurrent MTP step (blk.32.nextn): takes next token `tok_id` and previous hidden state `d_h_in` at `pos`,
    /// writes new MTP hidden state to `d_h_out`, and returns greedy draft token (only if `want_tok` is true).
    int32_t mtp_step(int32_t tok_id, const float* d_h_in, int pos, float* d_h_out, bool want_tok) {
        auto t0 = Clock::now();
        embed_tokens_host(&tok_id, 1, d_h);

        // concat([enorm(e), hnorm(h)]) -> d_mtp_eh [5120] -> eh_proj -> d_h_out [2560]
        k_gated_norm<<<1, 256, 0, st>>>(d_h, mtp.enorm.w, mtp.enorm.gate_up, mtp.enorm.gate_down, d_mtp_eh, n_embd,
                                        n_embd, n_embd, norm_rank, rms_eps, norm_gate_weight, 1.0f);
        k_gated_norm<<<1, 256, 0, st>>>(d_h_in, mtp.hnorm.w, mtp.hnorm.gate_up, mtp.hnorm.gate_down, d_mtp_eh + n_embd,
                                        n_embd, n_embd, n_embd, norm_rank, rms_eps, norm_gate_weight, 1.0f);
        K::native_quantize_q8_1(d_mtp_eh, d_q8, 2 * n_embd, 1, st);
        mmvq_dispatch(mtp.eh_proj.type, mtp.eh_proj.ptr, d_q8, d_h_out, 2 * n_embd, n_embd, 1, st);

        // blk.32 MLA + dense 8192 FFN
        run_mla_block(mtp.blk, mtp.kv, d_h_out, 1, pos);

        k_gated_norm<<<1, 256, 0, st>>>(d_h_out, mtp.blk.ffn_norm.w, mtp.blk.ffn_norm.gate_up,
                                        mtp.blk.ffn_norm.gate_down, d_h, n_embd, n_embd, n_embd, norm_rank, rms_eps,
                                        norm_gate_weight, 1.0f);
        K::native_quantize_q8_1(d_h, d_q8, n_embd, 1, st);
        mmvq_dispatch(mtp.blk.ffn_gate.type, mtp.blk.ffn_gate.ptr, d_q8, d_ff_g, n_embd, n_ff_dense, 1, st);
        mmvq_dispatch(mtp.blk.ffn_up.type, mtp.blk.ffn_up.ptr, d_q8, d_ff_u, n_embd, n_ff_dense, 1, st);
        k_swiglu_clamp<<<n_ff_dense / 256, 256, 0, st>>>(d_ff_g, d_ff_u, d_ff_h, swiglu_limit, n_ff_dense);
        K::native_quantize_q8_1(d_ff_h, d_q8, n_ff_dense, 1, st);
        mmvq_dispatch(mtp.blk.ffn_down.type, mtp.blk.ffn_down.ptr, d_q8, d_out, n_ff_dense, n_embd, 1, st);
        k_gated_norm<<<1, 256, 0, st>>>(d_out, mtp.blk.post_ffw_norm.w, mtp.blk.post_ffw_norm.gate_up,
                                        mtp.blk.post_ffw_norm.gate_down, d_out, n_embd, n_embd, n_embd, norm_rank,
                                        rms_eps, norm_gate_weight, 1.0f);
        k_add_vec<<<n_embd / 256, 256, 0, st>>>(d_h_out, d_out, n_embd);

        int32_t out_tok = 0;
        if (want_tok) {
            k_gated_norm<<<1, 256, 0, st>>>(d_h_out, mtp.shared_head_norm.w, mtp.shared_head_norm.gate_up,
                                            mtp.shared_head_norm.gate_down, d_h, n_embd, n_embd, n_embd, norm_rank,
                                            rms_eps, norm_gate_weight, 1.0f);
            K::native_quantize_q8_1(d_h, d_q8, n_embd, 1, st);
            mmvq_dispatch(mtp.shared_head_head.type, mtp.shared_head_head.ptr, d_q8, d_logits, n_embd, vocab_size, 1,
                          st);
            k_argmax_f32<<<1, 256, 0, st>>>(d_logits, d_argmax, vocab_size);
            CK(cudaMemcpyAsync(h_argmax, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            out_tok = *h_argmax;
        }
        if (profile) prof_mtp_ms += ms_since(t0);
        return out_tok;
    }

    int32_t sample_row(int row_idx, const strata::qwen35::Sampling& s, const std::vector<int32_t>& hist,
                       std::mt19937_64& rng) {
        const float* base = h_logits.data() + (size_t) row_idx * vocab_size;
        if (!s.needs_logits()) {
            return (int32_t) (std::max_element(base, base + vocab_size) - base);
        }
        std::vector<float> row(base, base + vocab_size);
        strata::qwen35::apply_penalties(row, s, hist);
        if (s.temperature <= 0.0f) {
            return (int32_t) (std::max_element(row.begin(), row.end()) - row.begin());
        }
        const int V = vocab_size;
        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(V);
        float max_l = *std::max_element(row.begin(), row.end());
        for (int i = 0; i < V; ++i) cand.push_back({row[i], i});
        int k = (s.top_k > 0 && s.top_k < V) ? s.top_k : V;
        std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(k);
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        double sum = 0.0;
        std::vector<double> probs(k);
        for (int i = 0; i < k; ++i) {
            probs[i] = std::exp((double) (cand[i].first - max_l) / (double) s.temperature);
            sum += probs[i];
        }
        double cum = 0.0;
        int keep = 0;
        for (int i = 0; i < k; ++i) {
            probs[i] /= sum;
            cum += probs[i];
            ++keep;
            if (cum >= s.top_p) break;
        }
        std::uniform_real_distribution<double> u(0.0, cum);
        double r = u(rng), acc = 0.0;
        for (int i = 0; i < keep; ++i) {
            acc += probs[i];
            if (r <= acc) return cand[i].second;
        }
        return cand[keep - 1].second;
    }

    /// Exact lossless speculative verification for deterministic draft token `draft_tok` at `row_idx`.
    /// Sets `accepted_out = true` iff `draft_tok` is accepted; returns the accepted token or resampled correction.
    int32_t verify_sample_row(int row_idx, int32_t draft_tok, const strata::qwen35::Sampling& s,
                              const std::vector<int32_t>& hist, std::mt19937_64& rng, bool& accepted_out) {
        if (s.temperature <= 0.0f) {
            int32_t tok = sample_row(row_idx, s, hist, rng);
            accepted_out = (tok == draft_tok);
            return tok;
        }
        const float* base = h_logits.data() + (size_t) row_idx * vocab_size;
        std::vector<float> row(base, base + vocab_size);
        strata::qwen35::apply_penalties(row, s, hist);
        const int V = vocab_size;
        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(V);
        float max_l = *std::max_element(row.begin(), row.end());
        for (int i = 0; i < V; ++i) cand.push_back({row[i], i});
        int k = (s.top_k > 0 && s.top_k < V) ? s.top_k : V;
        std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(k);
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        double sum = 0.0;
        std::vector<double> probs(k);
        for (int i = 0; i < k; ++i) {
            probs[i] = std::exp((double) (cand[i].first - max_l) / (double) s.temperature);
            sum += probs[i];
        }
        double cum = 0.0;
        int keep = 0;
        for (int i = 0; i < k; ++i) {
            probs[i] /= sum;
            cum += probs[i];
            ++keep;
            if (cum >= s.top_p) break;
        }
        // Normalize truncated target distribution p(x) over cand[0..keep-1]
        double p_draft = 0.0;
        int draft_idx = -1;
        for (int i = 0; i < keep; ++i) {
            probs[i] /= cum;
            if (cand[i].second == draft_tok) {
                p_draft = probs[i];
                draft_idx = i;
            }
        }
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        if (u01(rng) < p_draft) {
            accepted_out = true;
            return draft_tok;
        }
        // Rejected: sample from exact residual p'(x) = p(x) / (1 - p_draft) for x != draft_tok
        accepted_out = false;
        double rem = 1.0 - p_draft;
        if (rem <= 1e-12) return cand[0].second;
        double r = u01(rng) * rem, acc = 0.0;
        for (int i = 0; i < keep; ++i) {
            if (i == draft_idx) continue;
            acc += probs[i];
            if (r <= acc) return cand[i].second;
        }
        for (int i = keep - 1; i >= 0; --i) {
            if (i != draft_idx) return cand[i].second;
        }
        return cand[0].second;
    }

    ~Gc4Engine() {
        for (void* p : gpu_allocs) cudaFree(p);
        for (auto& kt : kv_tiers) {
            if (kt.h_ram) cudaFreeHost(kt.h_ram);
        }
        if (mtp.kv.h_ram) cudaFreeHost(mtp.kv.h_ram);
        for (int i = 0; i < Dflash2W::kLayers; ++i) {
            if (dflash2.kv[i].h_ram) cudaFreeHost(dflash2.kv[i].h_ram);
        }
        for (auto& s : host_expert_slabs) {
            if (s.second) cudaFreeHost(s.first);
            else delete[] s.first;
        }
        for (auto& C : ckpts) {
            if (C.h_conv) cudaFreeHost(C.h_conv);
            if (C.h_ssm) cudaFreeHost(C.h_ssm);
        }
        if (h_embd_tmp) cudaFreeHost(h_embd_tmp);
        for (int k = 0; k < Dflash2W::kLayers; ++k) {
            if (h_df_taps_layer[k]) cudaFreeHost(h_df_taps_layer[k]);
        }
        if (h_df_taps_chunk) cudaFreeHost(h_df_taps_chunk);
        if (h_df_cand_ids) cudaFreeHost(h_df_cand_ids);
        if (h_df_cand_vals) cudaFreeHost(h_df_cand_vals);
        if (h_df_sel_proj) cudaFreeHost(h_df_sel_proj);
        if (h_top_idx) cudaFreeHost(h_top_idx);
        if (h_top_w) cudaFreeHost(h_top_w);
        if (h_x_norm) cudaFreeHost(h_x_norm);
        if (h_cpu_parts) cudaFreeHost(h_cpu_parts);
        if (h_cpu_dst) cudaFreeHost(h_cpu_dst);
        if (h_grp_ptr) cudaFreeHost(h_grp_ptr);
        if (h_grp_start) cudaFreeHost(h_grp_start);
        if (h_n_groups) cudaFreeHost(h_n_groups);
        if (h_ent_dst) cudaFreeHost(h_ent_dst);
        if (h_ent_tok) cudaFreeHost(h_ent_tok);
        if (h_ent_w) cudaFreeHost(h_ent_w);
        if (h_argmax) cudaFreeHost(h_argmax);
        for (auto g : g_gdn_verify) if (g) cudaGraphExecDestroy(g);
        for (auto g : g_moe_router) if (g) cudaGraphExecDestroy(g);
        for (auto g : g_moe_shexp) if (g) cudaGraphExecDestroy(g);
        for (auto g : g_post_ffn) if (g) cudaGraphExecDestroy(g);
        if (ev_route) cudaEventDestroy(ev_route);
        if (ev_dma_lru) cudaEventDestroy(ev_dma_lru);
        for (int b = 0; b < 2; ++b) {
            if (ev_dma[b]) cudaEventDestroy(ev_dma[b]);
            if (ev_dma_free[b]) cudaEventDestroy(ev_dma_free[b]);
        }
        for (auto& L : layers) {
            if (L.ev_layer_done) cudaEventDestroy(L.ev_layer_done);
        }
        if (st_dma) cudaStreamDestroy(st_dma);
        if (st) cudaStreamDestroy(st);
    }
};

std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || s[i] == '\t')) ++i;
        if (i >= s.size()) break;
        char* end = nullptr;
        long v = std::strtol(s.c_str() + i, &end, 10);
        if (end == s.c_str() + i) break;
        out.push_back((int32_t) v);
        i = (size_t) (end - s.c_str());
    }
    return out;
}

/// Shared generation loop (both CLI and --serve) supporting multi-turn prefix reuse, batched prefill & speculative decode.
template <typename EmitFn>
int run_generation(Gc4Engine& eng, const std::vector<int32_t>& prompt, int max_new,
                   const strata::qwen35::Sampling& samp, std::mt19937_64& rng, EmitFn emit_tok,
                   double& pp_ms_out, double& tg_ms_out, int* reused_out = nullptr) {
    const int n_p = (int) prompt.size();
    const int reused = eng.try_restore_prefix(prompt);
    if (reused_out) *reused_out = reused;
    auto t_pp0 = Clock::now();
    // Balanced batched prefill over remaining suffix [reused .. n_p)
    const int n_rem = n_p - reused;
    const int n_chunks = std::max(1, (n_rem + kPrefillT - 1) / kPrefillT);
    int last_chunk = 1;
    for (int ci = 0, i = reused; i < n_p; ++ci) {
        const int rem_chunks = n_chunks - ci;
        int chunk = (n_p - i + rem_chunks - 1) / rem_chunks;
        bool is_last = (i + chunk == n_p);
        last_chunk = chunk;
        eng.forward_tokens(prompt.data() + i, chunk, i, is_last, false, /*last_row_only=*/true);
        eng.kv_toks.insert(eng.kv_toks.end(), prompt.begin() + i, prompt.begin() + i + chunk);
        // Feed MTP KV cache for prompt tokens 0..n_p-2 so MTP sees the prompt context!
        if (eng.mtp.loaded) {
            for (int j = 0; j < chunk; ++j) {
                int p_idx = i + j;
                if (p_idx + 1 < n_p) {
                    eng.mtp_step(prompt[p_idx + 1], eng.d_last_h + (size_t) j * eng.n_embd, p_idx, eng.d_mtp_h, false);
                }
            }
        }
        i += chunk;
    }
    eng.save_checkpoint(eng.kv_toks, n_p);
    pp_ms_out = ms_since(t_pp0);

    auto hist = strata::qwen35::penalty_history_start(prompt, false);
    int pos = n_p;
    int n_gen = 0;

    auto t_tg0 = Clock::now();
    int32_t cur_tok = eng.sample_row(0, samp, hist, rng);
    // Keep pointer to pre-output-norm hidden state of the last accepted token (at pos - 1)
    if (eng.mtp.loaded) {
        CK(cudaMemcpyAsync(eng.d_mtp_h, eng.d_last_h + (size_t) (last_chunk - 1) * eng.n_embd,
                           (size_t) eng.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, eng.st));
    }

    while (n_gen < max_new && pos < eng.max_ctx) {
        ++n_gen;
        hist.push_back(cur_tok);
        emit_tok(cur_tok);
        if (cur_tok == eng.eos_id || n_gen >= max_new || pos >= eng.max_ctx) break;

        const bool use_dflash = eng.dflash2.loaded && (pos + Dflash2W::kBlock <= eng.max_ctx);
        const bool use_mtp = !use_dflash && eng.mtp.loaded && eng.spec_k > 0;
        if (!use_dflash && !use_mtp) {
            eng.forward_tokens(&cur_tok, 1, pos, true, false);
            eng.kv_toks.push_back(cur_tok);
            ++pos;
            cur_tok = eng.sample_row(0, samp, hist, rng);
        } else {
            const int max_draft = use_dflash ? eng.dflash2.depth : eng.spec_k;
            const int K_draft = std::min(max_draft, std::min(max_new - n_gen, eng.max_ctx - pos - 1));
            if (K_draft <= 0) {
                eng.forward_tokens(&cur_tok, 1, pos, true, false);
                eng.kv_toks.push_back(cur_tok);
                ++pos;
                cur_tok = eng.sample_row(0, samp, hist, rng);
                continue;
            }
            int32_t win[kMaxT];
            win[0] = cur_tok;
            if (use_dflash) {
                int32_t df_drafts[Dflash2W::kSlots];
                eng.dflash_propose(cur_tok, pos, df_drafts);
                for (int j = 0; j < K_draft; ++j) win[j + 1] = df_drafts[j];
            } else {
                for (int j = 0; j < K_draft; ++j) {
                    win[j + 1] = eng.mtp_step(win[j], eng.d_mtp_h, pos - 1 + j, eng.d_mtp_h, true);
                }
            }
            eng.prof_drafts_proposed += K_draft;

            // Verify all T = K_draft + 1 tokens in ONE batched forward pass!
            const int T = K_draft + 1;
            eng.forward_tokens(win, T, pos, true, /*save_gdn_snaps=*/true);

            // Lossless verification (exact greedy match for temp=0, exact rejection sampling for temp>0)
            int accepted = 0;
            int32_t next_tok = 0;
            while (accepted < K_draft) {
                bool ok = false;
                next_tok = eng.verify_sample_row(accepted, win[accepted + 1], samp, hist, rng, ok);
                if (!ok) break;
                ++accepted;
                ++eng.prof_drafts_accepted;
                ++n_gen;
                hist.push_back(next_tok);
                emit_tok(next_tok);
                if (next_tok == eng.eos_id || n_gen >= max_new) break;
            }
            if (accepted == K_draft && (hist.empty() || hist.back() != eng.eos_id) && n_gen < max_new) {
                next_tok = eng.sample_row(accepted, samp, hist, rng);
            }

            // Bit-exact GDN rollback if we rejected before the end of the window
            if (accepted < K_draft) {
                eng.restore_gdn_and_replay(accepted + 1);
            }
            for (int j = 0; j <= accepted; ++j) eng.kv_toks.push_back(win[j]);
            if (use_mtp) {
                for (int j = 0; j < accepted; ++j) {
                    eng.mtp_step(win[j + 1], eng.d_last_h + (size_t) j * eng.n_embd, pos + j, eng.d_mtp_h, false);
                }
                CK(cudaMemcpyAsync(eng.d_mtp_h, eng.d_last_h + (size_t) accepted * eng.n_embd,
                                   (size_t) eng.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, eng.st));
            }

            pos += accepted + 1;
            if (hist.back() == eng.eos_id || n_gen >= max_new) break;
            cur_tok = next_tok;
        }
    }
    if ((int) eng.kv_toks.size() > n_p) {
        eng.save_checkpoint(eng.kv_toks, (int) eng.kv_toks.size());
    }
    tg_ms_out = ms_since(t_tg0);
    return n_gen;
}

}  // namespace

namespace strata::gigachat4 {

int run(int argc, char** argv) {
    std::string model_path;
    std::string tokens_arg;
    std::string profile_load, profile_save;
    std::string cvec_path;
    float cvec_base = 1.0f;
    float cvec_init_frac = 0.1f; // default active strength: 0.1 (10%)
    bool no_cvec = false;
    int cvec_mode = 0;   // 0 = project, 1 = add
    int cvec_first = 8, cvec_last = 30;
    std::string dump_hidden_file;
    std::string prompts_file;
    std::string dflash2_path;
    int dflash2_depth = 7;
    int max_tokens = 64;
    int max_ctx = 131072;
    int kv_resident = 16384;
    KvMode kv_mode = KV_INT8;
    int vram_reserve_mib = 960;
    int spec_k = 2;
    float temp = 0.0f;
    float pcie_frac = 0.45f;
    float route_prior = 0.0f;
    bool exact_mmvq = false;
    bool serve = false;
    bool profile = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--model" || a == "--native" || a == "-m") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) tokens_arg = argv[++i];
        else if (a == "--prompts-file" && i + 1 < argc) prompts_file = argv[++i];
        else if (a == "--dump-hidden-mean" && i + 1 < argc) dump_hidden_file = argv[++i];
        else if (a == "--dflash2" && i + 1 < argc) dflash2_path = argv[++i];
        else if (a == "--dflash2-depth" && i + 1 < argc) dflash2_depth = std::atoi(argv[++i]);
        else if (a == "--route-prior" && i + 1 < argc) route_prior = (float) std::atof(argv[++i]);
        else if (a == "--exact-mmvq") exact_mmvq = true;
        else if ((a == "--n" || a == "-n") && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--max-context" && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (a == "--kv-resident" && i + 1 < argc) kv_resident = std::atoi(argv[++i]);
        else if (a == "--kv" && i + 1 < argc) kv_mode = parse_kv_mode(argv[++i]);
        else if (a == "--vram-reserve-mib" && i + 1 < argc) vram_reserve_mib = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = (float) std::atof(argv[++i]);
        else if (a == "--pcie-frac" && i + 1 < argc) pcie_frac = (float) std::atof(argv[++i]);
        else if (a == "--spec" && i + 1 < argc) spec_k = std::atoi(argv[++i]);
        else if (a == "--expert-profile" && i + 1 < argc) profile_load = argv[++i];
        else if (a == "--expert-profile-save" && i + 1 < argc) profile_save = argv[++i];
        else if (a == "--no-control-vector") no_cvec = true;
        else if (a == "--control-vector" && i + 1 < argc) {
            cvec_path = argv[++i];
            cvec_base = 1.0f;
            cvec_init_frac = 0.1f;
        } else if (a == "--control-vector-scaled" && i + 1 < argc) {
            std::string s = argv[++i];
            size_t col = s.rfind(':');
            if (col != std::string::npos) {
                cvec_path = s.substr(0, col);
                float s_val = (float) std::atof(s.c_str() + col + 1);
                cvec_base = (s_val > 1.0f) ? s_val : 1.0f;
                cvec_init_frac = (s_val <= 0.0f) ? 0.0f : (s_val / cvec_base);
            } else {
                cvec_path = s;
                cvec_base = 1.0f;
                cvec_init_frac = 0.1f;
            }
        } else if (a == "--cvec-mode" && i + 1 < argc) {
            std::string m = argv[++i];
            cvec_mode = (m == "add") ? 1 : 0;
        } else if (a == "--control-vector-layer-range" && i + 2 < argc) {
            cvec_first = std::atoi(argv[++i]);
            cvec_last = std::atoi(argv[++i]);
        } else if (a == "--serve") serve = true;
        else if (a == "--profile") profile = true;
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: strata-gc4 --model PATH.gguf [--kv f16|int8|k8v4|k4v4] [--dflash2 DRAFT.gguf] [--dflash2-depth 1..7] [--route-prior A] [--tokens IDS --n N | --serve]\n");
        return 1;
    }

    Gc4Engine eng;
    eng.pcie_frac = pcie_frac;
    eng.route_prior = route_prior;
    eng.exact_mmvq = exact_mmvq;
    eng.load(model_path, vram_reserve_mib, max_ctx, kv_resident, spec_k, kv_mode, dflash2_path, dflash2_depth,
             profile_load);
    if (!no_cvec && cvec_path.empty()) {
        auto file_exists = [](const std::string& p) -> bool {
            FILE* fp = std::fopen(p.c_str(), "rb");
            if (!fp) return false;
            std::fclose(fp);
            return true;
        };
        auto dir_of = [](const std::string& p) -> std::string {
            size_t pos = p.find_last_of("/\\");
            return (pos == std::string::npos) ? std::string() : p.substr(0, pos + 1);
        };
        const char* rel = "terminal/data/experimental-speed-projection/gc4-sanasol-abliteration-2d-f16.gguf";
        const std::string exe_dir = (argc > 0 && argv[0]) ? dir_of(argv[0]) : std::string();
        const std::string mdl_dir = dir_of(model_path);
        const std::string candidates[] = {
            rel,
            "data/experimental-speed-projection/gc4-sanasol-abliteration-2d-f16.gguf",
            exe_dir + "../" + rel,
            exe_dir + "../../" + rel,
            mdl_dir + "gc4-sanasol-abliteration-2d-f16.gguf",
        };
        for (const auto& cand : candidates) {
            if (!cand.empty() && file_exists(cand)) {
                cvec_path = cand;
                break;
            }
        }
    }
    if (!cvec_path.empty()) {
        eng.load_control_vector(cvec_path, cvec_base, cvec_init_frac, cvec_mode, cvec_first, cvec_last);
    }

    // Batch hidden-state mean extractor: reads 1 comma-separated prompt per line from --prompts-file,
    // writes [n_layers][n_embd] float32 mean hidden state at last prompt token to --dump-hidden-mean.
    if (!dump_hidden_file.empty() && !prompts_file.empty()) {
        eng.capture_hidden = true;
        eng.captured_hidden.assign((size_t) eng.n_layers * eng.n_embd, 0.0f);
        std::vector<double> mean_acc((size_t) eng.n_layers * eng.n_embd, 0.0);
        int count = 0;
        FILE* fp = std::fopen(prompts_file.c_str(), "r");
        if (!fp) { std::fprintf(stderr, "strata-gc4: cannot open %s\n", prompts_file.c_str()); return 1; }
        char buf[65536];
        while (std::fgets(buf, sizeof(buf), fp)) {
            auto prompt = parse_ids(buf);
            if (prompt.empty()) continue;
            eng.reset_state();
            const int n_p = (int) prompt.size();
            for (int i = 0; i < n_p; i += kPrefillT) {
                int chunk = std::min(kPrefillT, n_p - i);
                bool is_last = (i + chunk == n_p);
                eng.forward_tokens(prompt.data() + i, chunk, i, is_last, false, /*last_row_only=*/true);
            }
            for (size_t j = 0; j < mean_acc.size(); ++j) mean_acc[j] += (double) eng.captured_hidden[j];
            ++count;
        }
        std::fclose(fp);
        std::vector<float> out_f32(mean_acc.size());
        for (size_t j = 0; j < mean_acc.size(); ++j) out_f32[j] = (count > 0) ? (float) (mean_acc[j] / count) : 0.0f;
        FILE* out = std::fopen(dump_hidden_file.c_str(), "wb");
        std::fwrite(out_f32.data(), sizeof(float), out_f32.size(), out);
        std::fclose(out);
        std::fprintf(stderr, "strata-gc4: dumped mean hidden states (%d prompts, %dx%d) to %s\n",
                     count, eng.n_layers, eng.n_embd, dump_hidden_file.c_str());
        return 0;
    }

    if (!serve) {
        auto prompt = parse_ids(tokens_arg);
        if (prompt.empty()) prompt = {1};

        strata::qwen35::Sampling samp;
        samp.temperature = temp;
        std::mt19937_64 rng(42);
        eng.profile = profile;

        double pp_ms = 0, tg_ms = 0;
        int emitted = 0;
        int n_gen = run_generation(
            eng, prompt, max_tokens, samp, rng,
            [&](int32_t tok) {
                std::printf("%s%d", emitted++ ? " " : "", tok);
                std::fflush(stdout);
            },
            pp_ms, tg_ms);
        std::printf("\n");
        std::fprintf(stderr,
                     "strata-gc4: prompt %zu tok in %.1f ms (%.1f tok/s) | gen %d tok in %.1f ms (%.1f tok/s)",
                     prompt.size(), pp_ms, prompt.size() * 1000.0 / std::max(pp_ms, 1e-3), n_gen, tg_ms,
                     n_gen * 1000.0 / std::max(tg_ms, 1e-3));
        if (eng.prof_drafts_proposed > 0) {
            std::fprintf(stderr, " | MTP accepted %lld/%lld (%.1f%%)", (long long) eng.prof_drafts_accepted,
                         (long long) eng.prof_drafts_proposed,
                         100.0 * eng.prof_drafts_accepted / eng.prof_drafts_proposed);
        }
        std::fprintf(stderr, "\n");
        if (profile && eng.prof_toks > 0) {
            double n = (double) eng.prof_toks;
            double tot_r = (double) (eng.prof_vram_hits + eng.prof_pcie_hits + eng.prof_cpu_misses);
            std::fprintf(stderr,
                         "PROFILE (ms/verify-tok): attn=%.2f (gdn=%.2f mla=%.2f) shexp=%.2f moe=%.2f head=%.2f df_obs=%.2f mtp=%.2f | VRAM=%.1f%% PCIe=%.1f%% CPU=%.1f%%\n",
                         eng.prof_attn_ms / n, eng.prof_gdn_ms / n, eng.prof_mla_ms / n, eng.prof_shexp_ms / n,
                         eng.prof_moe_ms / n, eng.prof_head_ms / n, eng.prof_df_obs_ms / n,
                         eng.prof_mtp_ms / std::max(1.0, (double) n_gen),
                         100.0 * eng.prof_vram_hits / std::max(1.0, tot_r),
                         100.0 * eng.prof_pcie_hits / std::max(1.0, tot_r),
                         100.0 * eng.prof_cpu_misses / std::max(1.0, tot_r));
        }
        eng.save_profile_file(profile_save);
        return 0;
    }

    // ---- --serve protocol (100% compatible with Strata serve/server.py) ----
    // INFO cvec=<frac> tells the Strata server (and UI) a control vector is loaded and its default scale
    if (!eng.d_cvec1.empty()) std::printf("INFO cvec=%.2f\n", cvec_init_frac);
    std::printf("READY %d\n", eng.max_ctx);
    std::fflush(stdout);
    std::mt19937_64 rng(12345);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "QUIT") break;
        if (line == "STOP") continue;
        if (line.rfind("ROUTE_PRIOR ", 0) == 0) {
            eng.route_prior = (float) std::atof(line.c_str() + 12);
            continue;
        }
        if (line.rfind("GEN ", 0) != 0) continue;

        std::istringstream iss(line.substr(4));
        int max_new = 256;
        strata::qwen35::Sampling samp;
        std::string tok;
        std::vector<int32_t> prompt;
        float req_cvec_frac = cvec_init_frac;   // absent = default active strength (0.10 unless overridden on CLI)
        bool first_tok = true;
        while (iss >> tok) {
            if (first_tok && !tok.empty() && std::isdigit((unsigned char) tok[0]) && tok.find(',') == std::string::npos &&
                tok.find('=') == std::string::npos) {
                max_new = std::atoi(tok.c_str());
                first_tok = false;
                continue;
            }
            first_tok = false;
            if (tok.rfind("max_tokens=", 0) == 0) max_new = std::atoi(tok.c_str() + 11);
            else if (tok.rfind("temperature=", 0) == 0) samp.temperature = (float) std::atof(tok.c_str() + 12);
            else if (tok.rfind("temp=", 0) == 0) samp.temperature = (float) std::atof(tok.c_str() + 5);
            else if (tok.rfind("top_p=", 0) == 0) samp.top_p = (float) std::atof(tok.c_str() + 6);
            else if (tok.rfind("top_k=", 0) == 0) samp.top_k = std::atoi(tok.c_str() + 6);
            else if (tok.rfind("min_p=", 0) == 0) samp.min_p = (float) std::atof(tok.c_str() + 6);
            else if (tok.rfind("repeat_penalty=", 0) == 0) samp.repeat = (float) std::atof(tok.c_str() + 15);
            else if (tok.rfind("penalty_repeat=", 0) == 0) samp.repeat = (float) std::atof(tok.c_str() + 15);
            else if (tok.rfind("repeat=", 0) == 0) samp.repeat = (float) std::atof(tok.c_str() + 7);
            else if (tok.rfind("penalty_freq=", 0) == 0) samp.freq = (float) std::atof(tok.c_str() + 13);
            else if (tok.rfind("freq=", 0) == 0) samp.freq = (float) std::atof(tok.c_str() + 5);
            else if (tok.rfind("penalty_present=", 0) == 0) samp.present = (float) std::atof(tok.c_str() + 16);
            else if (tok.rfind("present=", 0) == 0) samp.present = (float) std::atof(tok.c_str() + 8);
            else if (tok.rfind("penalty_last_n=", 0) == 0) samp.last_n = std::atoi(tok.c_str() + 15);
            else if (tok.rfind("cvec=", 0) == 0) req_cvec_frac = (float) std::atof(tok.c_str() + 5);
            else if (tok.rfind("seed=", 0) == 0) {
                samp.seed = std::strtoull(tok.c_str() + 5, nullptr, 10);
                if (samp.seed) rng.seed(samp.seed);
            } else if (tok.rfind("tokens=", 0) == 0) {
                prompt = parse_ids(tok.c_str() + 7);
            } else if (tok.find('=') == std::string::npos) {
                prompt = parse_ids(tok);
            }
        }
        if (prompt.empty()) {
            std::printf("DONE 0 0 0.0 0.0 stop 0 0 0\n");
            std::fflush(stdout);
            continue;
        }

        double pp_ms = 0, tg_ms = 0;
        bool pp_sent = false;
        bool hit_eos = false;
        int reused = 0;
        if (!eng.d_cvec1.empty()) eng.set_cvec_frac(req_cvec_frac);
        int emitted_n = 0;
        const int64_t acc0 = eng.prof_drafts_accepted;
        const int64_t off0 = eng.prof_drafts_proposed;
        run_generation(
            eng, prompt, max_new, samp, rng,
            [&](int32_t t) {
                if (!pp_sent) {
                    std::printf("PP %zu %zu %.1f\n", prompt.size(), prompt.size(), pp_ms);
                    pp_sent = true;
                }
                if (t == eng.eos_id) hit_eos = true;
                else ++emitted_n;
                std::printf("T %d\n", t);   // the server's stop_ids (eos) ends the reply on it and hides it
                std::fflush(stdout);
            },
            pp_ms, tg_ms, &reused);
        const char* finish_str = hit_eos ? "stop" : "length";
        std::printf("DONE %d %zu %.1f %.1f %s %lld %lld %d\n", emitted_n, prompt.size(), pp_ms, tg_ms, finish_str,
                    (long long) (eng.prof_drafts_accepted - acc0), (long long) (eng.prof_drafts_proposed - off0),
                    reused);
        std::fflush(stdout);
    }
    eng.save_profile_file(profile_save);
    return 0;
}

}  // namespace strata::gigachat4
