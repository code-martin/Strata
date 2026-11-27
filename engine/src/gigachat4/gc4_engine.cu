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

constexpr int kMaxT = 8;   // max tokens per verify window (matches native_mmvq ncols <= 8)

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
__global__ void k_gated_norm(const float* __restrict__ x, const float* __restrict__ weight,
                             const float* __restrict__ gate_up, const float* __restrict__ gate_down,
                             float* __restrict__ out, int D, int stride_in, int stride_out, int rank, float eps,
                             float gate_scale, float post_scale) {
    __shared__ float sy[2560];
    __shared__ float sgh[32];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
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

    for (int r = 0; r < rank; ++r) {
        const float* wu = gate_up + (size_t) r * D;
        float acc = 0.0f;
        for (int i = tid; i < D; i += blockDim.x) acc += sy[i] * wu[i];
        float s = block_sum_256(acc);
        if (tid == 0) sgh[r] = s / (1.0f + expf(-s));
        __syncthreads();
    }

    const float mult = gate_scale * post_scale;
    for (int i = tid; i < D; i += blockDim.x) {
        const float* wd = gate_down + (size_t) i * rank;
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) acc += sgh[r] * wd[r];
        float sig = 1.0f / (1.0f + expf(-acc));
        ot[i] = sy[i] * mult * sig;
    }
}

__global__ void k_add_vec(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

/// Control vector on residual stream `x [T, D]` (grid.x = T, block.x = 256).
/// mode 0 (project): x <- x - scale * (x . v1) * v1  [- scale * (x . v2) * v2 if v2 != nullptr]
/// mode 1 (add):     x <- x + scale * v1
__global__ void k_cvec_apply(float* __restrict__ x, const float* __restrict__ v1, const float* __restrict__ v2,
                             int D, float scale, int mode) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    float* xt = x + (size_t) t * D;
    if (mode == 1) {
        for (int i = tid; i < D; i += blockDim.x) xt[i] += scale * v1[i];
        return;
    }
    float dot1 = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) dot1 += xt[i] * v1[i];
    dot1 = block_sum_256(dot1) * scale;
    if (v2) {
        float dot2 = 0.0f;
        for (int i = tid; i < D; i += blockDim.x) dot2 += xt[i] * v2[i];
        dot2 = block_sum_256(dot2) * scale;
        for (int i = tid; i < D; i += blockDim.x) xt[i] -= dot1 * v1[i] + dot2 * v2[i];
    } else {
        for (int i = tid; i < D; i += blockDim.x) xt[i] -= dot1 * v1[i];
    }
}

__global__ void k_gdn_ab(const float* __restrict__ alpha, const float* __restrict__ beta_raw,
                         const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                         float* __restrict__ gate, float* __restrict__ beta, int h_v) {
    int i = threadIdx.x;
    if (i < h_v) {
        float a = alpha[i] + dt_bias[i];
        float sp = (a > 20.0f) ? a : log1pf(expf(a));
        gate[i] = sp * ssm_a[i];
        beta[i] = 1.0f / (1.0f + expf(-beta_raw[i]));
    }
}

/// GigaChat4 GDN step + gated_rmsnorm_sigmoid (scale=2.0), repeat_interleave qh = head / (h_v / h_k).
__global__ void __launch_bounds__(128 * 4) k_gc4_gdn_step_norm(
    float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ gate, const float* __restrict__ beta, const float* __restrict__ z,
    const float* __restrict__ gamma, float eps, float gate_scale, float* __restrict__ y, int h_k, int h_v) {
    constexpr int S = 128, RG = 4, RPG = 32;
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][S], red_o[RG][S], wsum[S * RG / 32];
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int tid = rg * S + col;
    const int qh = head / (h_v / h_k);
    if (tid < S) {
        sk[tid] = k[qh * S + tid];
        sq[tid] = q[qh * S + tid];
    }
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    __syncthreads();
    const float g = __expf(gate[head]);
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
    red_kv[rg][col] = kv;
    __syncthreads();
    const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
    const float delta = (v[head * S + col] - g * kv_col) * beta[head];
    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
        o = fmaf(s[r], sq[rg * RPG + r], o);
        base[r * row_stride] = s[r];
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
        const float zz = z[head * S + col];
        y[head * S + col] = oc * scale * gamma[col] * (gate_scale / (1.0f + __expf(-zz)));
    }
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

/// Chunked causal absorbed MLA attention for T query tokens at positions [pos0 .. pos0 + T - 1]
/// over KV chunk `[chunk_start .. chunk_start + chunk_len)` stored at `kv_chunk`.
/// Supports streaming across VRAM resident window + DMA-staged pinned RAM chunks via online softmax `(m, l, o_lat)`.
/// Grid: (n_heads, T), Block: 256.
template <KvMode M>
__global__ void k_mla_attn_chunk(const float* __restrict__ q_abs, const float* __restrict__ q_rot,
                                 const uint8_t* __restrict__ kv_chunk, float* __restrict__ o_lat,
                                 float* __restrict__ state_m, float* __restrict__ state_l, int pos0, int chunk_start,
                                 int chunk_len, int n_heads, float scale, int init_state, int finalize_state) {
    constexpr size_t kRowBytes = kv_row_bytes_for(M);
    const int h = blockIdx.x;
    const int tq = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int max_kv_pos = pos0 + tq;   // causal: attend to tk <= pos0 + tq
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
        float e_old = expf(m - m_new);
        float e_s = expf(s - m_new);
        l = l * e_old + e_s;
        acc0 = acc0 * e_old + e_s * k0;
        acc1 = acc1 * e_old + e_s * k1;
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

/// GigaChat4 router for T tokens: Grid = T, Block = 256.
__global__ void k_gc4_router(const float* __restrict__ x, const float* __restrict__ w,
                             const float* __restrict__ bias, int32_t* __restrict__ top_idx,
                             float* __restrict__ top_w, int n_embd, int n_exp, int top_k, float route_scale) {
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
        for (int i = lane; i < n_embd; i += 32) acc += xt[i] * we[i];
        float logit = warp_sum(acc);
        if (lane == 0) {
            float sc = 1.0f / (1.0f + expf(-logit));
            scores[e] = sc;
            choice[e] = sc + bias[e];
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

    cudaStream_t st = nullptr;
    cudaStream_t st_dma = nullptr;
    cudaEvent_t ev_route = nullptr;
    cudaEvent_t ev_dma = nullptr;
    cudaEvent_t ev_dma_free = nullptr;
    std::vector<void*> gpu_allocs;
    std::vector<std::pair<uint8_t*, bool>> host_expert_slabs;
    uint64_t exp_counts[32][192] = {};

    DevTensor tok_embd, lm_head;
    size_t embd_row_bytes = 0;
    GatedNormW output_norm;
    float* d_inv_freq = nullptr;

    std::vector<LayerW> layers;
    MtpW mtp;

    // Control vector (Strata-compatible GGUF `direction.<l>` + optional 2D `direction2.<l>`)
    int cvec_mode = 0;           // 0 = project, 1 = add
    int cvec_first = 1, cvec_last = 31;
    float cvec_scale = 0.0f;
    std::vector<float*> d_cvec1; // [n_layers]
    std::vector<float*> d_cvec2; // [n_layers] (optional 2nd orthonormal basis vector)

    // Hidden-state capture for --dump-hidden-mean
    bool capture_hidden = false;
    std::vector<float> captured_hidden; // [n_layers * n_embd] at last prompt token

    // Recurrent & 2-tier streaming KV state
    KvMode kv_mode = KV_INT8;
    size_t kv_row_bytes = kv_row_bytes_for(KV_INT8);
    int n_gdn = 0, n_mla = 0;
    std::vector<float*> d_conv_hist;   // [n_gdn], 8192 * 3 floats
    std::vector<float*> d_ssm_state;   // [n_gdn], 32 * 128 * 128 floats
    std::vector<KvTier> kv_tiers;      // [n_mla], VRAM [0..kv_res) + pinned RAM [kv_res..max_ctx)
    static constexpr int kKvStageToks = 4096;
    uint8_t* d_kv_stage = nullptr;     // [kKvStageToks * kv_row_bytes] shared VRAM DMA staging buffer
    uint8_t* d_kv_spill_tmp = nullptr; // [kMaxT * kv_row_bytes] GPU temp for writing tokens >= kv_res
    float* d_mla_m = nullptr;          // [kMaxT * n_heads] online softmax running max
    float* d_mla_l = nullptr;          // [kMaxT * n_heads] online softmax running sum

    // GDN rollback snapshots for MTP speculative decoding (only allocated when spec_k > 0)
    // snap_conv[slot * n_gdn + g], snap_ssm[slot * n_gdn + g], for slot in 0..spec_k-1
    std::vector<float*> d_conv_snap;
    std::vector<float*> d_ssm_snap;

    // DMA staging buffer in VRAM for PCIe-assisted missed experts
    static constexpr int kMaxDmaExperts = 16;
    uint8_t* d_pcie_stage = nullptr;
    size_t expert_blob_bytes = 0;

    // Batched scratch buffers on GPU (sized for kMaxT tokens)
    int32_t* d_toks = nullptr;         // kMaxT
    int32_t* d_argmax = nullptr;       // 1
    float* d_x = nullptr;              // kMaxT * 2560
    float* d_h = nullptr;              // kMaxT * 2560
    float* d_out = nullptr;            // kMaxT * 2560
    float* d_qkv = nullptr;            // kMaxT * 8192
    float* d_qkv_conv = nullptr;       // 8192
    float* d_z = nullptr;              // kMaxT * 4096
    float* d_alpha = nullptr;          // kMaxT * 32
    float* d_beta = nullptr;           // kMaxT * 32
    float* d_gdn_gb = nullptr;         // 64
    float* d_gdn_y = nullptr;          // kMaxT * 4096
    float* d_q_lat = nullptr;          // kMaxT * 1536
    float* d_q_full = nullptr;         // kMaxT * 6144
    float* d_q_nope = nullptr;         // kMaxT * 4096
    float* d_q_rot = nullptr;          // kMaxT * 2048
    float* d_q_abs = nullptr;          // kMaxT * 16384
    float* d_kv_raw = nullptr;         // kMaxT * 576
    float* d_c_kv = nullptr;           // kMaxT * 512
    float* d_o_lat = nullptr;          // kMaxT * 16384
    float* d_ff_g = nullptr;           // kMaxT * 8192
    float* d_ff_u = nullptr;           // kMaxT * 8192
    float* d_ff_h = nullptr;           // kMaxT * 8192
    float* d_shared = nullptr;         // kMaxT * 2560
    float* d_logits = nullptr;         // kMaxT * vocab_size
    float* d_mtp_eh = nullptr;         // 5120 (concat [e, h])
    float* d_mtp_h = nullptr;          // 2560 (recurrent MTP hidden state)
    float* d_last_h = nullptr;         // kMaxT * 2560 (saved pre-output-norm hidden states for MTP)
    void* d_q8 = nullptr;              // kMaxT * n_ff_dense

    // MoE GPU scratch (up to kMaxT * top_k = 64 entries)
    static constexpr int kMaxEntries = kMaxT * 8;
    int32_t* d_top_idx = nullptr;
    float* d_top_w = nullptr;
    unsigned long long* d_grp_ptr = nullptr;
    int32_t* d_grp_start = nullptr;
    int32_t* d_n_groups = nullptr;
    int32_t* d_ent_dst = nullptr;
    int32_t* d_ent_tok = nullptr;
    void* d_moe_scratch = nullptr;
    float* d_moe_parts = nullptr;      // kMaxEntries * 2560

    // Pinned host staging
    int32_t* h_top_idx = nullptr;
    float* h_top_w = nullptr;
    float* h_x_norm = nullptr;         // kMaxT * 2560
    float* h_cpu_parts = nullptr;      // kMaxEntries * 2560
    unsigned long long* h_grp_ptr = nullptr;
    int32_t* h_grp_start = nullptr;
    int32_t* h_ent_dst = nullptr;
    int32_t* h_ent_tok = nullptr;
    int32_t* h_argmax = nullptr;
    std::vector<float> h_logits;       // kMaxT * vocab_size

#if defined(STRATA_GC4_CPU_POOL)
    std::unique_ptr<CPU::ExpertPool> cpu_pool;
#endif

    // Profiling stats
    bool profile = false;
    double prof_attn_ms = 0, prof_shexp_ms = 0, prof_moe_ms = 0, prof_head_ms = 0, prof_mtp_ms = 0;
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

    void alloc_kv_tier(KvTier& kt) {
        kt.d_vram = (uint8_t*) gpu_alloc((size_t) kv_res * kv_row_bytes);
        if (max_ctx > kv_res) {
            const size_t ram_bytes = (size_t) (max_ctx - kv_res) * kv_row_bytes;
            CK(cudaHostAlloc(&kt.h_ram, ram_bytes, cudaHostAllocDefault));
        }
    }

    void load(const std::string& gguf_path, int vram_reserve_mib, int ctx_limit, int kv_resident_limit, int req_spec_k,
              KvMode req_kv_mode = KV_INT8, const std::string& profile_path = "") {
        auto t0 = Clock::now();
        CK(cudaStreamCreate(&st));
        CK(cudaStreamCreate(&st_dma));
        CK(cudaEventCreateWithFlags(&ev_route, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_dma, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_dma_free, cudaEventDisableTiming));
        max_ctx = ctx_limit;
        kv_res = std::min(std::max(kv_resident_limit, 1), max_ctx);
        kv_mode = req_kv_mode;
        kv_row_bytes = kv_row_bytes_for(kv_mode);
        spec_k = std::min(std::max(req_spec_k, 0), kMaxT - 1);
        load_profile_file(profile_path);

        strata::GgufFile f(gguf_path);
        const auto* arch_mv = f.get("general.architecture");
        if (!arch_mv || arch_mv->s != "gigachat4") {
            std::fprintf(stderr, "strata-gc4: expected architecture gigachat4, got %s\n",
                         arch_mv ? arch_mv->s.c_str() : "(none)");
            std::exit(1);
        }
        if (const auto* mv = f.get("tokenizer.ggml.eos_token_id")) eos_id = (int) mv->u;

        init_yarn_inv_freq();

        // 1. Embeddings & LM head
        tok_embd = upload_tensor(f, "token_embd.weight");
        embd_row_bytes = K::iq_row_bytes(tok_embd.type, n_embd);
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

        // 2b. Optional built-in Recurrent MTP layer (blk.32.nextn)
        if (spec_k > 0 && f.find("blk.32.nextn.eh_proj.weight")) {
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

        // 3. Allocate recurrent state, GDN snapshots, KV cache, DMA staging, and scratch
        d_conv_hist.resize(n_gdn);
        d_ssm_state.resize(n_gdn);
        for (int i = 0; i < n_gdn; ++i) {
            d_conv_hist[i] = (float*) gpu_alloc(8192 * 3 * sizeof(float));
            d_ssm_state[i] = (float*) gpu_alloc((size_t) gdn_hv * gdn_dk * gdn_dv * sizeof(float));
        }
        if (spec_k > 0) {
            d_conv_snap.resize((size_t) spec_k * n_gdn);
            d_ssm_snap.resize((size_t) spec_k * n_gdn);
            for (int s = 0; s < spec_k; ++s) {
                for (int i = 0; i < n_gdn; ++i) {
                    d_conv_snap[(size_t) s * n_gdn + i] = (float*) gpu_alloc(8192 * 3 * sizeof(float));
                    d_ssm_snap[(size_t) s * n_gdn + i] =
                        (float*) gpu_alloc((size_t) gdn_hv * gdn_dk * gdn_dv * sizeof(float));
                }
            }
        }
        kv_tiers.resize(n_mla);
        for (int i = 0; i < n_mla; ++i) alloc_kv_tier(kv_tiers[i]);
        d_kv_spill_tmp = (uint8_t*) gpu_alloc((size_t) kMaxT * kv_row_bytes);
        d_mla_m = (float*) gpu_alloc((size_t) kMaxT * n_heads * sizeof(float));
        d_mla_l = (float*) gpu_alloc((size_t) kMaxT * n_heads * sizeof(float));
        if (max_ctx > kv_res) {
            d_kv_stage = (uint8_t*) gpu_alloc((size_t) kKvStageToks * kv_row_bytes);
        }
        reset_state();

        d_toks = (int32_t*) gpu_alloc(kMaxT * sizeof(int32_t));
        d_argmax = (int32_t*) gpu_alloc(sizeof(int32_t));
        d_x = (float*) gpu_alloc((size_t) kMaxT * n_embd * sizeof(float));
        d_h = (float*) gpu_alloc((size_t) kMaxT * n_embd * sizeof(float));
        d_out = (float*) gpu_alloc((size_t) kMaxT * n_embd * sizeof(float));
        d_qkv = (float*) gpu_alloc((size_t) kMaxT * 8192 * sizeof(float));
        d_qkv_conv = (float*) gpu_alloc(8192 * sizeof(float));
        d_z = (float*) gpu_alloc((size_t) kMaxT * 4096 * sizeof(float));
        d_alpha = (float*) gpu_alloc((size_t) kMaxT * gdn_hv * sizeof(float));
        d_beta = (float*) gpu_alloc((size_t) kMaxT * gdn_hv * sizeof(float));
        d_gdn_gb = (float*) gpu_alloc(64 * sizeof(float));
        d_gdn_y = (float*) gpu_alloc((size_t) kMaxT * 4096 * sizeof(float));
        d_q_lat = (float*) gpu_alloc((size_t) kMaxT * q_lora * sizeof(float));
        d_q_full = (float*) gpu_alloc((size_t) kMaxT * n_heads * (qk_nope + qk_rope) * sizeof(float));
        d_q_nope = (float*) gpu_alloc((size_t) kMaxT * n_heads * qk_nope * sizeof(float));
        d_q_rot = (float*) gpu_alloc((size_t) kMaxT * n_heads * qk_rope * sizeof(float));
        d_q_abs = (float*) gpu_alloc((size_t) kMaxT * n_heads * kv_lora * sizeof(float));
        d_kv_raw = (float*) gpu_alloc((size_t) kMaxT * (kv_lora + qk_rope) * sizeof(float));
        d_c_kv = (float*) gpu_alloc((size_t) kMaxT * kv_lora * sizeof(float));
        d_o_lat = (float*) gpu_alloc((size_t) kMaxT * n_heads * kv_lora * sizeof(float));
        d_ff_g = (float*) gpu_alloc((size_t) kMaxT * n_ff_dense * sizeof(float));
        d_ff_u = (float*) gpu_alloc((size_t) kMaxT * n_ff_dense * sizeof(float));
        d_ff_h = (float*) gpu_alloc((size_t) kMaxT * n_ff_dense * sizeof(float));
        d_shared = (float*) gpu_alloc((size_t) kMaxT * n_embd * sizeof(float));
        d_logits = (float*) gpu_alloc((size_t) kMaxT * vocab_size * sizeof(float));
        d_mtp_eh = (float*) gpu_alloc((size_t) 2 * n_embd * sizeof(float));
        d_mtp_h = (float*) gpu_alloc((size_t) n_embd * sizeof(float));
        d_last_h = (float*) gpu_alloc((size_t) kMaxT * n_embd * sizeof(float));
        d_q8 = gpu_alloc(K::native_q8_1_bytes(n_ff_dense, kMaxT));

        d_top_idx = (int32_t*) gpu_alloc(kMaxEntries * sizeof(int32_t));
        d_top_w = (float*) gpu_alloc(kMaxEntries * sizeof(float));
        d_grp_ptr = (unsigned long long*) gpu_alloc(kMaxEntries * sizeof(unsigned long long));
        d_grp_start = (int32_t*) gpu_alloc((kMaxEntries + 1) * sizeof(int32_t));
        d_n_groups = (int32_t*) gpu_alloc(sizeof(int32_t));
        d_ent_dst = (int32_t*) gpu_alloc(kMaxEntries * sizeof(int32_t));
        d_ent_tok = (int32_t*) gpu_alloc(kMaxEntries * sizeof(int32_t));
        d_moe_scratch = gpu_alloc(K::native_expert_scratch_bytes(kMaxEntries, n_ff_moe));
        d_moe_parts = (float*) gpu_alloc((size_t) kMaxEntries * n_embd * sizeof(float));

        CK(cudaMallocHost(&h_top_idx, kMaxEntries * sizeof(int32_t)));
        CK(cudaMallocHost(&h_top_w, kMaxEntries * sizeof(float)));
        CK(cudaMallocHost(&h_x_norm, (size_t) kMaxT * n_embd * sizeof(float)));
        CK(cudaMallocHost(&h_cpu_parts, (size_t) kMaxEntries * n_embd * sizeof(float)));
        CK(cudaMallocHost(&h_grp_ptr, kMaxEntries * sizeof(unsigned long long)));
        CK(cudaMallocHost(&h_grp_start, (kMaxEntries + 1) * sizeof(int32_t)));
        CK(cudaMallocHost(&h_ent_dst, kMaxEntries * sizeof(int32_t)));
        CK(cudaMallocHost(&h_ent_tok, kMaxEntries * sizeof(int32_t)));
        CK(cudaMallocHost(&h_argmax, sizeof(int32_t)));
        h_logits.resize((size_t) kMaxT * vocab_size);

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
                d_pcie_stage = (uint8_t*) gpu_alloc((size_t) kMaxDmaExperts * expert_blob_bytes);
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

            uint8_t* host_slab = new uint8_t[(size_t) n_experts * blob_bytes];
            for (int e = 0; e < n_experts; ++e) {
                uint8_t* dst = host_slab + (size_t) e * blob_bytes;
                std::memcpy(dst, g_base + (size_t) e * gu_slice, gu_slice);
                std::memcpy(dst + L.exp_layout.up_off, u_base + (size_t) e * gu_slice, gu_slice);
                std::memcpy(dst + L.exp_layout.down_off, d_base + (size_t) e * d_slice, d_slice);
            }

            std::vector<int> order(n_experts);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(),
                             [&](int a, int b) { return exp_counts[l][a] > exp_counts[l][b]; });

            L.vram_ptrs.assign(n_experts, 0);
            L.host_ptrs.assign(n_experts, nullptr);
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
                for (int i = 0; i < n_vram; ++i) {
                    L.vram_ptrs[order[i]] = (uint64_t) (uintptr_t) (d_slab + (size_t) i * blob_bytes);
                }
                vram_budget -= (size_t) n_vram * blob_bytes;
                total_vram_exps += n_vram;
            }
            if (n_vram < n_experts) {
                const int n_host = n_experts - n_vram;
                const size_t host_bytes = (size_t) n_host * blob_bytes;
                uint8_t* compact = nullptr;
                bool is_pinned = false;
                if (pcie_frac > 0.0f && cudaHostAlloc(&compact, host_bytes, cudaHostAllocDefault) == cudaSuccess) {
                    is_pinned = true;
                }
                if (!compact) compact = new uint8_t[host_bytes];
                for (int i = 0; i < n_host; ++i) {
                    int e = order[n_vram + i];
                    std::memcpy(compact + (size_t) i * blob_bytes, host_slab + (size_t) e * blob_bytes, blob_bytes);
                    L.host_ptrs[e] = compact + (size_t) i * blob_bytes;
                }
                delete[] host_slab;
                host_expert_slabs.push_back({compact, is_pinned});
                total_host_exps += n_host;
            } else {
                delete[] host_slab;
            }
        }

#if defined(STRATA_GC4_CPU_POOL)
        if (total_host_exps > 0) {
            cpu_pool = std::make_unique<CPU::ExpertPool>(0, /*pin=*/true, /*host_works=*/true);
        }
#endif

        CK(cudaMemGetInfo(&free_vram, &total_vram));
        std::fprintf(stderr,
                     "strata-gc4: loaded %s in %.1f s | experts: %d VRAM + %d RAM (pcie_frac=%.2f DMA) | MTP=%s(spec=%d) | KV=%s %d/%d tok (%zu B/tok/l) | free VRAM %.0f MiB\n",
                     gguf_path.c_str(), ms_since(t0) / 1000.0, total_vram_exps, total_host_exps, pcie_frac,
                     mtp.loaded ? "on" : "off", spec_k, kv_mode_name(kv_mode), kv_res, max_ctx, kv_row_bytes,
                     (double) free_vram / (1024.0 * 1024.0));
    }

    void load_control_vector(const std::string& path, float scale, int mode, int first, int last) {
        if (path.empty() || scale == 0.0f) return;
        strata::GgufFile f(path);
        cvec_mode = mode;
        cvec_scale = scale;
        cvec_first = std::max(0, first);
        cvec_last = std::min(n_layers - 1, last);
        d_cvec1.assign(n_layers, nullptr);
        d_cvec2.assign(n_layers, nullptr);
        int n1 = 0, n2 = 0;
        for (int l = cvec_first; l <= cvec_last; ++l) {
            auto load_dir = [&](const std::string& name) -> float* {
                const auto* t = f.find(name);
                if (!t || t->type != 0 || (int) t->elements() != n_embd) return nullptr;
                std::vector<float> v(n_embd);
                std::memcpy(v.data(), f.tensor_data(*t), (size_t) n_embd * sizeof(float));
                if (mode == 0) {
                    double nrm = 0.0;
                    for (float x : v) nrm += (double) x * x;
                    if (nrm < 1e-12) return nullptr;
                    float inv = (float) (1.0 / std::sqrt(nrm));
                    for (float& x : v) x *= inv;
                }
                float* d = (float*) gpu_alloc((size_t) n_embd * sizeof(float));
                CK(cudaMemcpy(d, v.data(), (size_t) n_embd * sizeof(float), cudaMemcpyHostToDevice));
                return d;
            };
            if ((d_cvec1[l] = load_dir("direction." + std::to_string(l))) != nullptr) ++n1;
            if ((d_cvec2[l] = load_dir("direction2." + std::to_string(l))) != nullptr) ++n2;
        }
        std::fprintf(stderr, "strata-gc4: control vector %s (mode=%s, scale=%.2f, layers %d..%d, %d 1D + %d 2D steered)\n",
                     path.c_str(), mode == 0 ? "project" : "add", scale, cvec_first, cvec_last, n1, n2);
    }

    void reset_state() {
        for (int i = 0; i < n_gdn; ++i) {
            CK(cudaMemsetAsync(d_conv_hist[i], 0, 8192 * 3 * sizeof(float), st));
            CK(cudaMemsetAsync(d_ssm_state[i], 0, (size_t) gdn_hv * gdn_dk * gdn_dv * sizeof(float), st));
        }
        CK(cudaStreamSynchronize(st));
    }

    void restore_gdn_snapshot(int slot) {
        for (int i = 0; i < n_gdn; ++i) {
            CK(cudaMemcpyAsync(d_conv_hist[i], d_conv_snap[(size_t) slot * n_gdn + i], 8192 * 3 * sizeof(float),
                               cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(d_ssm_state[i], d_ssm_snap[(size_t) slot * n_gdn + i],
                               (size_t) gdn_hv * gdn_dk * gdn_dv * sizeof(float), cudaMemcpyDeviceToDevice, st));
        }
    }

    void dispatch_mla_prep(const KvTier& kv, int T, int pos0) {
        dim3 g(n_heads + 1, T);
        switch (kv_mode) {
        case KV_F16:
            k_mla_prep_and_cache<KV_F16><<<g, 256, 0, st>>>(d_q_full, d_c_kv, d_kv_raw, d_inv_freq, d_q_nope, d_q_rot,
                                                            kv.d_vram, d_kv_spill_tmp, pos0, kv_res, n_heads);
            break;
        case KV_K4V4:
            k_mla_prep_and_cache<KV_K4V4><<<g, 256, 0, st>>>(d_q_full, d_c_kv, d_kv_raw, d_inv_freq, d_q_nope, d_q_rot,
                                                             kv.d_vram, d_kv_spill_tmp, pos0, kv_res, n_heads);
            break;
        default:   // KV_INT8, KV_K8V4
            k_mla_prep_and_cache<KV_INT8><<<g, 256, 0, st>>>(d_q_full, d_c_kv, d_kv_raw, d_inv_freq, d_q_nope, d_q_rot,
                                                             kv.d_vram, d_kv_spill_tmp, pos0, kv_res, n_heads);
            break;
        }
    }

    void dispatch_mla_attn(const uint8_t* kv_chunk, int T, int pos0, int chunk_start, int chunk_len, int init_state,
                           int finalize_state) {
        dim3 g(n_heads, T);
        switch (kv_mode) {
        case KV_F16:
            k_mla_attn_chunk<KV_F16><<<g, 256, 0, st>>>(d_q_abs, d_q_rot, kv_chunk, d_o_lat, d_mla_m, d_mla_l, pos0,
                                                        chunk_start, chunk_len, n_heads, attn_scale, init_state,
                                                        finalize_state);
            break;
        case KV_K4V4:
            k_mla_attn_chunk<KV_K4V4><<<g, 256, 0, st>>>(d_q_abs, d_q_rot, kv_chunk, d_o_lat, d_mla_m, d_mla_l, pos0,
                                                         chunk_start, chunk_len, n_heads, attn_scale, init_state,
                                                         finalize_state);
            break;
        default:   // KV_INT8, KV_K8V4
            k_mla_attn_chunk<KV_INT8><<<g, 256, 0, st>>>(d_q_abs, d_q_rot, kv_chunk, d_o_lat, d_mla_m, d_mla_l, pos0,
                                                         chunk_start, chunk_len, n_heads, attn_scale, init_state,
                                                         finalize_state);
            break;
        }
    }

    /// Run one MLA block with 2-tier KV streaming (VRAM window [0..kv_res) + pinned RAM DMA tail [kv_res..max_ctx)).
    void run_mla_block(const LayerW& L, const KvTier& kv, float* x_buf, int T, int pos0) {
        k_gated_norm<<<T, 256, 0, st>>>(x_buf, L.attn_norm.w, L.attn_norm.gate_up, L.attn_norm.gate_down, d_h, n_embd,
                                        n_embd, n_embd, norm_rank, rms_eps, norm_gate_weight, 1.0f);
        K::native_quantize_q8_1(d_h, d_q8, n_embd, T, st);

        mmvq_dispatch(L.q_a.type, L.q_a.ptr, d_q8, d_q_lat, n_embd, q_lora, T, st);
        mmvq_dispatch(L.kv_a_mqa.type, L.kv_a_mqa.ptr, d_q8, d_kv_raw, n_embd, kv_lora + qk_rope, T, st);
        mmvq_dispatch(L.mla_gate.type, L.mla_gate.ptr, d_q8, d_z, n_embd, n_heads * v_dim, T, st);

        k_gated_norm<<<T, 256, 0, st>>>(d_q_lat, L.q_a_norm.w, L.q_a_norm.gate_up, L.q_a_norm.gate_down, d_q_lat,
                                        q_lora, q_lora, q_lora, norm_rank, rms_eps, norm_gate_weight, alpha_q);
        K::native_quantize_q8_1(d_q_lat, d_q8, q_lora, T, st);
        mmvq_dispatch(L.q_b.type, L.q_b.ptr, d_q8, d_q_full, q_lora, n_heads * (qk_nope + qk_rope), T, st);

        k_gated_norm<<<T, 256, 0, st>>>(d_kv_raw, L.kv_a_norm.w, L.kv_a_norm.gate_up, L.kv_a_norm.gate_down, d_c_kv,
                                        kv_lora, kv_lora + qk_rope, kv_lora, norm_rank, rms_eps, norm_gate_weight,
                                        alpha_kv);

        dispatch_mla_prep(kv, T, pos0);

        // Spill any tokens with pos >= kv_res from d_kv_spill_tmp into pinned RAM (async D2H)
        if (pos0 + T > kv_res && kv.h_ram) {
            const int t_start = std::max(0, kv_res - pos0);
            const int n_spill = T - t_start;
            const int ram_pos = (pos0 + t_start) - kv_res;
            CK(cudaMemcpyAsync(kv.h_ram + (size_t) ram_pos * kv_row_bytes,
                               d_kv_spill_tmp + (size_t) t_start * kv_row_bytes, (size_t) n_spill * kv_row_bytes,
                               cudaMemcpyDeviceToHost, st));
        }

        k_batched_mv_f16<<<dim3(n_heads, (kv_lora + 7) / 8, T), 256, 0, st>>>(L.k_b_f16, d_q_nope, d_q_abs, n_heads,
                                                                              qk_nope, kv_lora);

        const int kv_len = pos0 + T;
        if (kv_len <= kv_res) {
            // Fast path: 100% resident in VRAM, single launch!
            dispatch_mla_attn(kv.d_vram, T, pos0, 0, kv_len, 1, 1);
        } else {
            // Streaming path: VRAM resident window [0..kv_res) + DMA-staged pinned RAM chunks [kv_res..kv_len)
            dispatch_mla_attn(kv.d_vram, T, pos0, 0, kv_res, 1, 0);
            for (int off = kv_res; off < kv_len; off += kKvStageToks) {
                const int cnt = std::min(kKvStageToks, kv_len - off);
                const int is_last = (off + cnt >= kv_len) ? 1 : 0;
                CK(cudaMemcpyAsync(d_kv_stage, kv.h_ram + (size_t) (off - kv_res) * kv_row_bytes,
                                   (size_t) cnt * kv_row_bytes, cudaMemcpyHostToDevice, st));
                dispatch_mla_attn(d_kv_stage, T, pos0, off, cnt, 0, is_last);
            }
        }

        k_batched_mv_f16<<<dim3(n_heads, (v_dim + 7) / 8, T), 256, 0, st>>>(L.v_b_f16, d_o_lat, d_gdn_y, n_heads,
                                                                            kv_lora, v_dim);

        k_mul_sigmoid<<<(T * n_heads * v_dim) / 256, 256, 0, st>>>(d_gdn_y, d_z, T * n_heads * v_dim);
        K::native_quantize_q8_1(d_gdn_y, d_q8, n_heads * v_dim, T, st);
        mmvq_dispatch(L.attn_output.type, L.attn_output.ptr, d_q8, d_out, n_heads * v_dim, n_embd, T, st);

        k_gated_norm<<<T, 256, 0, st>>>(d_out, L.post_attn_norm.w, L.post_attn_norm.gate_up, L.post_attn_norm.gate_down,
                                        d_out, n_embd, n_embd, n_embd, norm_rank, rms_eps, norm_gate_weight, 1.0f);
        k_add_vec<<<(T * n_embd) / 256, 256, 0, st>>>(x_buf, d_out, T * n_embd);
    }

    /// Batched forward over T tokens [toks[0..T-1]] at positions [pos0..pos0+T-1] (1 <= T <= kMaxT).
    /// When `save_gdn_snaps` is true and T > 1, snapshots GDN state after each token 0..T-2 into slot 0..T-2.
    void forward_tokens(const int32_t* toks, int T, int pos0, bool need_logits, bool save_gdn_snaps = false) {
        CK(cudaMemcpyAsync(d_toks, toks, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        K::iq_embed_rows(tok_embd.type, tok_embd.ptr, embd_row_bytes, d_toks, T, n_embd, d_x, st);

        for (int l = 0; l < n_layers; ++l) {
            const auto& L = layers[l];
            auto t_a = Clock::now();

            if (L.is_gdn) {
                k_gated_norm<<<T, 256, 0, st>>>(d_x, L.attn_norm.w, L.attn_norm.gate_up, L.attn_norm.gate_down, d_h,
                                                n_embd, n_embd, n_embd, norm_rank, rms_eps, norm_gate_weight, 1.0f);
                K::native_quantize_q8_1(d_h, d_q8, n_embd, T, st);
                mmvq_dispatch(L.attn_qkv.type, L.attn_qkv.ptr, d_q8, d_qkv, n_embd, 8192, T, st);
                mmvq_dispatch(L.attn_gate.type, L.attn_gate.ptr, d_q8, d_z, n_embd, 4096, T, st);
                mmvq_dispatch(L.ssm_alpha.type, L.ssm_alpha.ptr, d_q8, d_alpha, n_embd, gdn_hv, T, st);
                mmvq_dispatch(L.ssm_beta.type, L.ssm_beta.ptr, d_q8, d_beta, n_embd, gdn_hv, T, st);

                for (int t = 0; t < T; ++t) {
                    k_gdn_ab<<<1, 32, 0, st>>>(d_alpha + t * gdn_hv, d_beta + t * gdn_hv, L.ssm_dt, L.ssm_a, d_gdn_gb,
                                               d_gdn_gb + gdn_hv, gdn_hv);
                    K::fused_gdn_conv_l2(d_conv_hist[L.gdn_idx], d_qkv + (size_t) t * 8192, L.ssm_conv, d_qkv_conv,
                                         8192, 2 * gdn_hk, rms_eps, st);
                    k_gc4_gdn_step_norm<<<gdn_hv, dim3(128, 4), 0, st>>>(
                        d_ssm_state[L.gdn_idx], d_qkv_conv, d_qkv_conv + 2048, d_qkv_conv + 4096, d_gdn_gb,
                        d_gdn_gb + gdn_hv, d_z + (size_t) t * 4096, L.ssm_norm, rms_eps, 2.0f,
                        d_gdn_y + (size_t) t * 4096, gdn_hk, gdn_hv);
                    if (save_gdn_snaps && t < T - 1 && t < spec_k) {
                        CK(cudaMemcpyAsync(d_conv_snap[(size_t) t * n_gdn + L.gdn_idx], d_conv_hist[L.gdn_idx],
                                           8192 * 3 * sizeof(float), cudaMemcpyDeviceToDevice, st));
                        CK(cudaMemcpyAsync(d_ssm_snap[(size_t) t * n_gdn + L.gdn_idx], d_ssm_state[L.gdn_idx],
                                           (size_t) gdn_hv * gdn_dk * gdn_dv * sizeof(float), cudaMemcpyDeviceToDevice,
                                           st));
                    }
                }
                K::native_quantize_q8_1(d_gdn_y, d_q8, 4096, T, st);
                mmvq_dispatch(L.ssm_out.type, L.ssm_out.ptr, d_q8, d_out, 4096, n_embd, T, st);
                k_gated_norm<<<T, 256, 0, st>>>(d_out, L.post_attn_norm.w, L.post_attn_norm.gate_up,
                                                L.post_attn_norm.gate_down, d_out, n_embd, n_embd, n_embd, norm_rank,
                                                rms_eps, norm_gate_weight, 1.0f);
                k_add_vec<<<(T * n_embd) / 256, 256, 0, st>>>(d_x, d_out, T * n_embd);
            } else {
                run_mla_block(L, kv_tiers[L.mla_idx], d_x, T, pos0);
            }
            if (profile) {
                CK(cudaStreamSynchronize(st));
                prof_attn_ms += ms_since(t_a);
            }

            // Pre-FFN GatedNorm
            auto t_s = Clock::now();
            k_gated_norm<<<T, 256, 0, st>>>(d_x, L.ffn_norm.w, L.ffn_norm.gate_up, L.ffn_norm.gate_down, d_h, n_embd,
                                            n_embd, n_embd, norm_rank, rms_eps, norm_gate_weight, 1.0f);
            K::native_quantize_q8_1(d_h, d_q8, n_embd, T, st);

            if (!L.is_moe) {
                mmvq_dispatch(L.ffn_gate.type, L.ffn_gate.ptr, d_q8, d_ff_g, n_embd, n_ff_dense, T, st);
                mmvq_dispatch(L.ffn_up.type, L.ffn_up.ptr, d_q8, d_ff_u, n_embd, n_ff_dense, T, st);
                k_swiglu_clamp<<<(T * n_ff_dense) / 256, 256, 0, st>>>(d_ff_g, d_ff_u, d_ff_h, swiglu_limit,
                                                                       T * n_ff_dense);
                K::native_quantize_q8_1(d_ff_h, d_q8, n_ff_dense, T, st);
                mmvq_dispatch(L.ffn_down.type, L.ffn_down.ptr, d_q8, d_out, n_ff_dense, n_embd, T, st);
            } else {
                const int n_ent = T * top_k;
                // 1) Launch router + D2H first, record ev_route
                k_gc4_router<<<T, 256, 0, st>>>(d_h, L.router_w, L.router_bias, d_top_idx, d_top_w, n_embd, n_experts,
                                                top_k, route_scale);
                CK(cudaMemcpyAsync(h_top_idx, d_top_idx, (size_t) n_ent * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(h_x_norm, d_h, (size_t) T * n_embd * sizeof(float), cudaMemcpyDeviceToHost, st));
                CK(cudaEventRecord(ev_route, st));

                // 2) Shared expert runs on GPU while host waits on ev_route
                mmvq_dispatch(L.shexp_gate.type, L.shexp_gate.ptr, d_q8, d_ff_g, n_embd, n_ff_moe, T, st);
                mmvq_dispatch(L.shexp_up.type, L.shexp_up.ptr, d_q8, d_ff_u, n_embd, n_ff_moe, T, st);
                k_swiglu_clamp<<<(T * n_ff_moe) / 256, 256, 0, st>>>(d_ff_g, d_ff_u, d_ff_h, swiglu_limit,
                                                                     T * n_ff_moe);
                K::native_quantize_q8_1(d_ff_h, d_q8, n_ff_moe, T, st);
                mmvq_dispatch(L.shexp_down.type, L.shexp_down.ptr, d_q8, d_shared, n_ff_moe, n_embd, T, st);
                K::native_quantize_q8_1(d_h, d_q8, n_embd, T, st);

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
                ExpGrp vram_grps[kMaxEntries], miss_grps[kMaxEntries];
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

                // Split unique misses between PCIe DMA (GPU) and CPU pool
                int n_dma = 0;
                if (n_mg > 0 && d_pcie_stage && pcie_frac > 0.0f) {
                    n_dma = std::min(std::min(n_mg, kMaxDmaExperts), (int) std::lround(n_mg * pcie_frac));
                }
                const int n_cpu_g = n_mg - n_dma;
                if (profile) {
                    for (int g = 0; g < n_vg; ++g) prof_vram_hits += vram_grps[g].nt;
                    for (int g = 0; g < n_dma; ++g) prof_pcie_hits += miss_grps[g].nt;
                    for (int g = n_dma; g < n_mg; ++g) prof_cpu_misses += miss_grps[g].nt;
                }

                // 4a) Kick off async PCIe DMA copies on st_dma (wait until prior layer finished reading d_pcie_stage!)
                if (n_dma > 0) {
                    CK(cudaStreamWaitEvent(st_dma, ev_dma_free, 0));
                    const size_t lbytes = L.exp_layout.bytes;
                    for (int i = 0; i < n_dma; ++i) {
                        int e = miss_grps[i].exp;
                        CK(cudaMemcpyAsync(d_pcie_stage + (size_t) i * expert_blob_bytes, L.host_ptrs[e], lbytes,
                                           cudaMemcpyHostToDevice, st_dma));
                    }
                    CK(cudaEventRecord(ev_dma, st_dma));
                }

                // 4b) Build GPU group table (VRAM groups first, then DMA groups) and launch on st!
                int n_gpu_g = 0, n_gpu_e = 0;
                for (int g = 0; g < n_vg; ++g) {
                    h_grp_ptr[n_gpu_g] = (unsigned long long) L.vram_ptrs[vram_grps[g].exp];
                    h_grp_start[n_gpu_g] = n_gpu_e;
                    for (int p = 0; p < vram_grps[g].nt; ++p) {
                        h_ent_dst[n_gpu_e] = vram_grps[g].dst[p];
                        h_ent_tok[n_gpu_e] = vram_grps[g].tok[p];
                        ++n_gpu_e;
                    }
                    ++n_gpu_g;
                }
                for (int i = 0; i < n_dma; ++i) {
                    h_grp_ptr[n_gpu_g] = (unsigned long long) (uintptr_t) (d_pcie_stage + (size_t) i * expert_blob_bytes);
                    h_grp_start[n_gpu_g] = n_gpu_e;
                    for (int p = 0; p < miss_grps[i].nt; ++p) {
                        h_ent_dst[n_gpu_e] = miss_grps[i].dst[p];
                        h_ent_tok[n_gpu_e] = miss_grps[i].tok[p];
                        ++n_gpu_e;
                    }
                    ++n_gpu_g;
                }
                h_grp_start[n_gpu_g] = n_gpu_e;

                if (n_gpu_g > 0) {
                    if (n_dma > 0) CK(cudaStreamWaitEvent(st, ev_dma, 0));
                    CK(cudaMemcpyAsync(d_grp_ptr, h_grp_ptr, (size_t) n_gpu_g * sizeof(unsigned long long),
                                       cudaMemcpyHostToDevice, st));
                    CK(cudaMemcpyAsync(d_grp_start, h_grp_start, (size_t) (n_gpu_g + 1) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, st));
                    CK(cudaMemcpyAsync(d_n_groups, &n_gpu_g, sizeof(int32_t), cudaMemcpyHostToDevice, st));
                    CK(cudaMemcpyAsync(d_ent_dst, h_ent_dst, (size_t) n_gpu_e * sizeof(int32_t), cudaMemcpyHostToDevice,
                                       st));
                    CK(cudaMemcpyAsync(d_ent_tok, h_ent_tok, (size_t) n_gpu_e * sizeof(int32_t), cudaMemcpyHostToDevice,
                                       st));
                    K::native_expert_grouped(L.exp_layout, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                             n_gpu_g, n_gpu_e, d_q8, d_moe_scratch, d_moe_parts, st, n_gpu_g);
                    if (n_dma > 0) CK(cudaEventRecord(ev_dma_free, st));
                }

                // 5) Simultaneously run remaining CPU miss groups (deduplicated across T tokens + row-split!)
#if defined(STRATA_GC4_CPU_POOL)
                if (n_cpu_g > 0) {
                    alignas(64) uint8_t act_q[kMaxT][4096];
                    for (int t = 0; t < T; ++t) {
                        CPU::native_quant_act(L.cpu_fmt, h_x_norm + (size_t) t * n_embd, act_q[t]);
                    }
                    alignas(64) float ff_buf[kMaxEntries][768];
                    alignas(64) uint8_t hq_buf[kMaxEntries][1024];
                    int grp_off[kMaxEntries];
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
                        const uint8_t (*act)[4096];
                        const ExpGrp* grps;
                        const int* goff;
                        float (*ff)[768];
                    } gu_ctx{&L, act_q, cgrps, grp_off, ff_buf};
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
                                acts[i] = c->act[G.tok[i]];
                                ffs[i] = c->ff[c->goff[g] + i];
                            }
                            CPU::native_gu_rows(c->L->cpu_fmt, blob, acts, G.nt, ffs, ch * 64, (ch + 1) * 64);
                        },
                        &gu_ctx);

                    for (int i = 0; i < tot_ce; ++i) {
                        CPU::native_quant_h(L.cpu_fmt, ff_buf[i], hq_buf[i]);
                    }

                    struct CpuDnCtx {
                        const LayerW* L;
                        const ExpGrp* grps;
                        const int* goff;
                        uint8_t (*hq)[1024];
                        float* parts;
                        int n_embd;
                    } dn_ctx{&L, cgrps, grp_off, hq_buf, h_cpu_parts, n_embd};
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
                                hqs[i] = c->hq[c->goff[g] + i];
                                outs[i] = c->parts + (size_t) G.dst[i] * c->n_embd;
                            }
                            CPU::native_down_rows(c->L->cpu_fmt, blob, hqs, G.nt, outs, ch * 160, (ch + 1) * 160);
                        },
                        &dn_ctx);

                    for (int g = 0; g < n_cpu_g; ++g) {
                        const auto& G = cgrps[g];
                        for (int i = 0; i < G.nt; ++i) {
                            int dst = G.dst[i];
                            CK(cudaMemcpyAsync(d_moe_parts + (size_t) dst * n_embd, h_cpu_parts + (size_t) dst * n_embd,
                                               n_embd * sizeof(float), cudaMemcpyHostToDevice, st));
                        }
                    }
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

            // Post-FFN GatedNorm + residual
            k_gated_norm<<<T, 256, 0, st>>>(d_out, L.post_ffw_norm.w, L.post_ffw_norm.gate_up,
                                            L.post_ffw_norm.gate_down, d_out, n_embd, n_embd, n_embd, norm_rank,
                                            rms_eps, norm_gate_weight, 1.0f);
            k_add_vec<<<(T * n_embd) / 256, 256, 0, st>>>(d_x, d_out, T * n_embd);

            // Control vector hook (right after layer l's residual write, matching Strata's cvec_apply)
            if (l < (int) d_cvec1.size() && d_cvec1[l] != nullptr) {
                k_cvec_apply<<<T, 256, 0, st>>>(d_x, d_cvec1[l], d_cvec2[l], n_embd, cvec_scale, cvec_mode);
            }
            if (capture_hidden && need_logits) {
                CK(cudaMemcpyAsync(captured_hidden.data() + (size_t) l * n_embd,
                                   d_x + (size_t) (T - 1) * n_embd, (size_t) n_embd * sizeof(float),
                                   cudaMemcpyDeviceToHost, st));
            }
        }

        // Save pre-output-norm hidden states for MTP drafting
        if (mtp.loaded) {
            CK(cudaMemcpyAsync(d_last_h, d_x, (size_t) T * n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st));
        }

        if (need_logits) {
            auto t_hd = Clock::now();
            k_gated_norm<<<T, 256, 0, st>>>(d_x, output_norm.w, output_norm.gate_up, output_norm.gate_down, d_h,
                                            n_embd, n_embd, n_embd, norm_rank, rms_eps, norm_gate_weight, 1.0f);
            K::native_quantize_q8_1(d_h, d_q8, n_embd, T, st);
            mmvq_dispatch(lm_head.type, lm_head.ptr, d_q8, d_logits, n_embd, vocab_size, T, st);
            k_softcap<<<(T * vocab_size + 255) / 256, 256, 0, st>>>(d_logits, logit_softcap, T * vocab_size);
            CK(cudaMemcpyAsync(h_logits.data(), d_logits, (size_t) T * vocab_size * sizeof(float),
                               cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (profile) {
                prof_head_ms += ms_since(t_hd);
                prof_toks += T;
            }
        }
    }

    /// Run 1 Recurrent MTP step (blk.32.nextn): takes next token `tok_id` and previous hidden state `d_h_in` at `pos`,
    /// writes new MTP hidden state to `d_h_out`, and returns greedy draft token (only if `want_tok` is true).
    int32_t mtp_step(int32_t tok_id, const float* d_h_in, int pos, float* d_h_out, bool want_tok) {
        auto t0 = Clock::now();
        CK(cudaMemcpyAsync(d_toks, &tok_id, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        K::iq_embed_rows(tok_embd.type, tok_embd.ptr, embd_row_bytes, d_toks, 1, n_embd, d_h, st);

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

    ~Gc4Engine() {
        for (void* p : gpu_allocs) cudaFree(p);
        for (auto& kt : kv_tiers) {
            if (kt.h_ram) cudaFreeHost(kt.h_ram);
        }
        if (mtp.kv.h_ram) cudaFreeHost(mtp.kv.h_ram);
        for (auto& s : host_expert_slabs) {
            if (s.second) cudaFreeHost(s.first);
            else delete[] s.first;
        }
        if (h_top_idx) cudaFreeHost(h_top_idx);
        if (h_top_w) cudaFreeHost(h_top_w);
        if (h_x_norm) cudaFreeHost(h_x_norm);
        if (h_cpu_parts) cudaFreeHost(h_cpu_parts);
        if (h_grp_ptr) cudaFreeHost(h_grp_ptr);
        if (h_grp_start) cudaFreeHost(h_grp_start);
        if (h_ent_dst) cudaFreeHost(h_ent_dst);
        if (h_ent_tok) cudaFreeHost(h_ent_tok);
        if (h_argmax) cudaFreeHost(h_argmax);
        if (ev_route) cudaEventDestroy(ev_route);
        if (ev_dma) cudaEventDestroy(ev_dma);
        if (ev_dma_free) cudaEventDestroy(ev_dma_free);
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

/// Shared generation loop (both CLI and --serve) supporting batched prefill & Recurrent MTP speculative decode.
template <typename EmitFn>
int run_generation(Gc4Engine& eng, const std::vector<int32_t>& prompt, int max_new,
                   const strata::qwen35::Sampling& samp, std::mt19937_64& rng, EmitFn emit_tok,
                   double& pp_ms_out, double& tg_ms_out) {
    eng.reset_state();
    auto t_pp0 = Clock::now();
    // Batched prefill in chunks of kMaxT (up to 8 tokens at once!)
    const int n_p = (int) prompt.size();
    for (int i = 0; i < n_p; i += kMaxT) {
        int chunk = std::min(kMaxT, n_p - i);
        bool is_last = (i + chunk == n_p);
        eng.forward_tokens(prompt.data() + i, chunk, i, is_last, false);
        // Feed MTP KV cache for prompt tokens 0..n_p-2 so MTP sees the prompt context!
        if (eng.mtp.loaded) {
            for (int j = 0; j < chunk; ++j) {
                int p_idx = i + j;
                if (p_idx + 1 < n_p) {
                    eng.mtp_step(prompt[p_idx + 1], eng.d_last_h + (size_t) j * eng.n_embd, p_idx, eng.d_mtp_h, false);
                }
            }
        }
    }
    pp_ms_out = ms_since(t_pp0);

    auto hist = strata::qwen35::penalty_history_start(prompt, false);
    int pos = n_p;
    int last_chunk_idx = (n_p - 1) % kMaxT;
    int n_gen = 0;

    auto t_tg0 = Clock::now();
    int32_t cur_tok = eng.sample_row(last_chunk_idx, samp, hist, rng);
    // Keep pointer to pre-output-norm hidden state of the last accepted token (at pos - 1)
    if (eng.mtp.loaded) {
        CK(cudaMemcpyAsync(eng.d_mtp_h, eng.d_last_h + (size_t) last_chunk_idx * eng.n_embd,
                           (size_t) eng.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, eng.st));
    }

    while (n_gen < max_new && pos < eng.max_ctx) {
        ++n_gen;
        hist.push_back(cur_tok);
        emit_tok(cur_tok);
        if (cur_tok == eng.eos_id || n_gen >= max_new || pos >= eng.max_ctx) break;

        if (!eng.mtp.loaded || eng.spec_k <= 0 || samp.temperature > 0.0f) {
            eng.forward_tokens(&cur_tok, 1, pos, true, false);
            ++pos;
            cur_tok = eng.sample_row(0, samp, hist, rng);
        } else {
            // 1) Propose K draft tokens recurrently with blk.32.nextn!
            int K_draft = std::min(eng.spec_k, std::min(max_new - n_gen, eng.max_ctx - pos - 1));
            if (K_draft <= 0) {
                eng.forward_tokens(&cur_tok, 1, pos, true, false);
                ++pos;
                cur_tok = eng.sample_row(0, samp, hist, rng);
                continue;
            }
            int32_t win[kMaxT];
            win[0] = cur_tok;
            // Step 0 uses main model's hidden state at (pos - 1) + cur_tok -> predicts draft[0] at pos
            // Recurrent steps j=1..K-1 use MTP's own output hidden state + draft[j-1] at (pos - 1 + j)
            for (int j = 0; j < K_draft; ++j) {
                win[j + 1] = eng.mtp_step(win[j], eng.d_mtp_h, pos - 1 + j, eng.d_mtp_h, true);
            }
            eng.prof_drafts_proposed += K_draft;

            // 2) Verify all T = K_draft + 1 tokens in ONE batched forward pass!
            const int T = K_draft + 1;
            eng.forward_tokens(win, T, pos, true, /*save_gdn_snaps=*/true);

            // 3) Greedy verification: accept matching prefix + 1 bonus/corrected token
            int accepted = 0;
            int32_t next_tok = eng.sample_row(0, samp, hist, rng);
            while (accepted < K_draft && next_tok == win[accepted + 1]) {
                ++accepted;
                ++eng.prof_drafts_accepted;
                ++n_gen;
                hist.push_back(next_tok);
                emit_tok(next_tok);
                if (next_tok == eng.eos_id || n_gen >= max_new) break;
                next_tok = eng.sample_row(accepted, samp, hist, rng);
            }

            // Rollback GDN state if we rejected before the end of the window
            if (accepted < K_draft) {
                eng.restore_gdn_snapshot(accepted);
            }
            // Advance MTP KV cache for accepted tokens 0..accepted-1 using main model's true hidden states
            for (int j = 0; j < accepted; ++j) {
                eng.mtp_step(win[j + 1], eng.d_last_h + (size_t) j * eng.n_embd, pos + j, eng.d_mtp_h, false);
            }
            // Prepare d_mtp_h = main model's hidden state at the last accepted token (pos + accepted)
            CK(cudaMemcpyAsync(eng.d_mtp_h, eng.d_last_h + (size_t) accepted * eng.n_embd,
                               (size_t) eng.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, eng.st));

            pos += accepted + 1;
            if (next_tok == eng.eos_id && accepted > 0 && hist.back() == eng.eos_id) break;
            cur_tok = next_tok;
        }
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
    float cvec_scale = 0.0f;
    int cvec_mode = 0;   // 0 = project, 1 = add
    int cvec_first = 8, cvec_last = 30;
    std::string dump_hidden_file;
    std::string prompts_file;
    int max_tokens = 64;
    int max_ctx = 131072;
    int kv_resident = 16384;
    KvMode kv_mode = KV_INT8;
    int vram_reserve_mib = 960;
    int spec_k = 2;
    float temp = 0.0f;
    float pcie_frac = 0.45f;
    bool serve = false;
    bool profile = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--model" || a == "--native" || a == "-m") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) tokens_arg = argv[++i];
        else if (a == "--prompts-file" && i + 1 < argc) prompts_file = argv[++i];
        else if (a == "--dump-hidden-mean" && i + 1 < argc) dump_hidden_file = argv[++i];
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
        else if (a == "--control-vector" && i + 1 < argc) {
            cvec_path = argv[++i];
            cvec_scale = 1.0f;
        } else if (a == "--control-vector-scaled" && i + 1 < argc) {
            std::string s = argv[++i];
            size_t col = s.rfind(':');
            if (col != std::string::npos) {
                cvec_path = s.substr(0, col);
                cvec_scale = (float) std::atof(s.c_str() + col + 1);
            } else {
                cvec_path = s;
                cvec_scale = 1.0f;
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
        std::fprintf(stderr, "Usage: strata-gc4 --model PATH.gguf [--kv f16|int8|k8v4|k4v4] [--tokens IDS --n N | --serve] [--control-vector-scaled FILE:SCALE] [--cvec-mode project|add] [--control-vector-layer-range A B] [--prompts-file F --dump-hidden-mean OUT.bin]\n");
        return 1;
    }

    Gc4Engine eng;
    eng.pcie_frac = pcie_frac;
    eng.load(model_path, vram_reserve_mib, max_ctx, kv_resident, spec_k, kv_mode, profile_load);
    if (!cvec_path.empty()) {
        eng.load_control_vector(cvec_path, cvec_scale, cvec_mode, cvec_first, cvec_last);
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
            for (int i = 0; i < n_p; i += kMaxT) {
                int chunk = std::min(kMaxT, n_p - i);
                bool is_last = (i + chunk == n_p);
                eng.forward_tokens(prompt.data() + i, chunk, i, is_last, false);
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
                         "PROFILE (ms/verify-tok): attn=%.2f shexp=%.2f moe=%.2f head=%.2f mtp=%.2f | VRAM=%.1f%% PCIe=%.1f%% CPU=%.1f%%\n",
                         eng.prof_attn_ms / n, eng.prof_shexp_ms / n, eng.prof_moe_ms / n, eng.prof_head_ms / n,
                         eng.prof_mtp_ms / std::max(1.0, (double) n_gen),
                         100.0 * eng.prof_vram_hits / std::max(1.0, tot_r),
                         100.0 * eng.prof_pcie_hits / std::max(1.0, tot_r),
                         100.0 * eng.prof_cpu_misses / std::max(1.0, tot_r));
        }
        eng.save_profile_file(profile_save);
        return 0;
    }

    // ---- --serve protocol (100% compatible with Strata serve/server.py) ----
    std::printf("READY %d\n", eng.max_ctx);
    std::fflush(stdout);
    std::mt19937_64 rng(12345);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "QUIT") break;
        if (line == "STOP") continue;
        if (line.rfind("GEN ", 0) != 0) continue;

        std::istringstream iss(line.substr(4));
        int max_new = 256;
        strata::qwen35::Sampling samp;
        std::string tok;
        std::vector<int32_t> prompt;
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
            else if (tok.rfind("repeat=", 0) == 0) samp.repeat = (float) std::atof(tok.c_str() + 7);
            else if (tok.rfind("freq=", 0) == 0) samp.freq = (float) std::atof(tok.c_str() + 5);
            else if (tok.rfind("present=", 0) == 0) samp.present = (float) std::atof(tok.c_str() + 8);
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
            std::printf("DONE 0 0\n");
            std::fflush(stdout);
            continue;
        }

        double pp_ms = 0, tg_ms = 0;
        bool pp_sent = false;
        int n_gen = run_generation(
            eng, prompt, max_new, samp, rng,
            [&](int32_t t) {
                if (!pp_sent) {
                    std::printf("PP %zu %zu %.1f\n", prompt.size(), prompt.size(), pp_ms);
                    pp_sent = true;
                }
                std::printf("T %d\n", t);
                std::fflush(stdout);
            },
            pp_ms, tg_ms);
        std::printf("DONE %d %.1f\n", n_gen, tg_ms);
        std::fflush(stdout);
    }
    eng.save_profile_file(profile_save);
    return 0;
}

}  // namespace strata::gigachat4
