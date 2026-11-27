// src/gigachat4/gc4_engine.cu - strata-gc4: GigaChat4-37B-A4B (GGUF architecture `gigachat4`) CUDA+CPU hybrid engine.
//
// Reuses Strata's existing infrastructure maximally:
//   * strata_artifact (GgufFile): mmap GGUF v3 reader
//   * strata_kernels (native_mmvq, iq_kernels, fused_gdn, native_moe): Q4_K / Q6_K / Q5_0 / Q8_0 matmuls,
//     Gated DeltaNet fused conv+L2 and fused sigmoid-gated step, grouped GPU MoE experts, MoE combine
//   * strata_kernels_cpu (ExpertPool, native_expert): multi-threaded CPU MoE expert execution for host-resident experts
//   * strata/qwen35/sampling.hpp: host sampling & penalties
//
// Architecture (GigaChat4-37B-A4B):
//   * 32 decoder layers (24 GatedDeltaNet + 8 absorbed MLA with YaRN RoPE; layer 32 nextn MTP ignored for now)
//   * Layer 0 dense FFN (8192), layers 1..31 MoE (192 routed experts, top-8, ff=768 + 1 shared expert, scale=2.5)
//   * pre+post GigaChat4GatedNorm (RMSNorm + rank-16 SiLU bottleneck * 2.0 * sigmoid)
//   * SwiGLU clamp=10.0, final logit softcapping=30.0
//
// Modes:
//   --model PATH.gguf --tokens "1,2,3" [--n 64] [--max-context 16384] [--vram-reserve-mib 960] [--temp 0.0]
//   --model PATH.gguf --serve [--max-context 16384] [--vram-reserve-mib 960]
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

// ---- CUDA helper kernels specific to GigaChat4 ----

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 32);
    return v;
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

/// GigaChat4GatedNorm:
///   y = rmsnorm(x, eps) * weight
///   g_h[r] = silu(dot(y, gate_up[r]))   for r in 0..rank-1   (gate_up: [rank, D])
///   out[i] = y[i] * gate_scale * sigmoid(dot(g_h, gate_down[i]))  (gate_down: [D, rank])
///   Optionally multiplied by `post_scale` (for alpha_q / alpha_kv).
/// Supports D <= 2560, rank <= 32, 1 block of 256 threads.
__global__ void k_gated_norm(const float* __restrict__ x, const float* __restrict__ weight,
                             const float* __restrict__ gate_up, const float* __restrict__ gate_down,
                             float* __restrict__ out, int D, int rank, float eps, float gate_scale, float post_scale) {
    __shared__ float sy[2560];
    __shared__ float sgh[32];
    const int tid = threadIdx.x;

    // 1. RMSNorm into sy
    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = x[i];
        ss += v * v;
    }
    float inv_rms = rsqrtf(block_sum_256(ss) / (float) D + eps);
    for (int i = tid; i < D; i += blockDim.x) {
        sy[i] = x[i] * inv_rms * weight[i];
    }
    __syncthreads();

    // 2. gate_hidden[r] = silu(dot(sy, gate_up[r * D ..]))
    for (int r = 0; r < rank; ++r) {
        const float* wu = gate_up + (size_t) r * D;
        float acc = 0.0f;
        for (int i = tid; i < D; i += blockDim.x) acc += sy[i] * wu[i];
        float s = block_sum_256(acc);
        if (tid == 0) sgh[r] = s / (1.0f + expf(-s));
        __syncthreads();
    }

    // 3. out[i] = sy[i] * gate_scale * sigmoid(dot(sgh, gate_down[i * rank ..])) * post_scale
    const float mult = gate_scale * post_scale;
    for (int i = tid; i < D; i += blockDim.x) {
        const float* wd = gate_down + (size_t) i * rank;
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) acc += sgh[r] * wd[r];
        float sig = 1.0f / (1.0f + expf(-acc));
        out[i] = sy[i] * mult * sig;
    }
}

__global__ void k_add_vec(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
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

/// GigaChat4 GDN step + gated_rmsnorm_sigmoid (scale=2.0).
/// Unlike Qwen3.8's cyclic `head % h_k`, GigaChat4 uses `repeat_interleave(h_v / h_k)`: `qh = head / (h_v / h_k)`.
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
    const int qh = head / (h_v / h_k);   // repeat_interleave!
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

/// Extract q_nope [32, 128] and q_rot [32, 64] from q_full [32, 192], applying interleaved YaRN RoPE to q_rot,
/// and apply interleaved YaRN RoPE to k_rot [64], then store (c_kv [512], k_rot [64]) into FP16 KV cache at `pos`.
__global__ void k_mla_prep_and_cache(const float* __restrict__ q_full, const float* __restrict__ c_kv,
                                     const float* __restrict__ k_rot_in, const float* __restrict__ inv_freq,
                                     float* __restrict__ q_nope, float* __restrict__ q_rot,
                                     half* __restrict__ kv_cache_pos, int pos, int n_heads) {
    // Block 0..31: head h -> copy q_nope[128] and rope q_rot[64]
    // Block 32: rope k_rot[64] and store c_kv[512] + k_rot[64] to kv_cache_pos[576]
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (b < n_heads) {
        const float* qh = q_full + b * 192;
        if (tid < 128) {
            q_nope[b * 128 + tid] = qh[tid];
        }
        if (tid < 32) {
            float ang = (float) pos * inv_freq[tid];
            float c = cosf(ang), s = sinf(ang);
            float x0 = qh[128 + 2 * tid];
            float x1 = qh[128 + 2 * tid + 1];
            q_rot[b * 64 + 2 * tid] = x0 * c - x1 * s;
            q_rot[b * 64 + 2 * tid + 1] = x0 * s + x1 * c;
        }
    } else if (b == n_heads) {
        for (int i = tid; i < 512; i += blockDim.x) {
            kv_cache_pos[i] = __float2half(c_kv[i]);
        }
        if (tid < 32) {
            float ang = (float) pos * inv_freq[tid];
            float c = cosf(ang), s = sinf(ang);
            float x0 = k_rot_in[2 * tid];
            float x1 = k_rot_in[2 * tid + 1];
            kv_cache_pos[512 + 2 * tid] = __float2half(x0 * c - x1 * s);
            kv_cache_pos[512 + 2 * tid + 1] = __float2half(x0 * s + x1 * c);
        }
    }
}

/// Absorbed MLA attention for 1 query token over kv_len = pos + 1 cached tokens.
/// Grid: n_heads (32) blocks, Block: 256 threads (each thread owns latent dims `tid` and `tid + 256`).
__global__ void k_mla_attn(const float* __restrict__ q_abs, const float* __restrict__ q_rot,
                           const half* __restrict__ kv_cache, float* __restrict__ o_lat, int kv_len, float scale) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const float qa0 = q_abs[h * 512 + tid];
    const float qa1 = q_abs[h * 512 + tid + 256];
    const float qr = (tid < 64) ? q_rot[h * 64 + tid] : 0.0f;

    float m = -1e30f;
    float l = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int t = 0; t < kv_len; ++t) {
        const half* kv = kv_cache + (size_t) t * 576;
        float k0 = __half2float(kv[tid]);
        float k1 = __half2float(kv[tid + 256]);
        float p = qa0 * k0 + qa1 * k1;
        if (tid < 64) p += qr * __half2float(kv[512 + tid]);
        float s = block_sum_256(p) * scale;

        float m_new = fmaxf(m, s);
        float e_old = expf(m - m_new);
        float e_s = expf(s - m_new);
        l = l * e_old + e_s;
        acc0 = acc0 * e_old + e_s * k0;
        acc1 = acc1 * e_old + e_s * k1;
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    o_lat[h * 512 + tid] = acc0 * inv_l;
    o_lat[h * 512 + tid + 256] = acc1 * inv_l;
}

/// GigaChat4 router: F32 matvec (192 x 2560), sigmoid + bias -> top-8 -> normalize -> * route_scale.
__global__ void k_gc4_router(const float* __restrict__ x, const float* __restrict__ w,
                             const float* __restrict__ bias, int32_t* __restrict__ top_idx,
                             float* __restrict__ top_w, int n_embd, int n_exp, int top_k, float route_scale) {
    __shared__ float scores[256];
    __shared__ float choice[256];
    const int tid = threadIdx.x;

    // 192 experts, 256 threads: compute 1 dot per warp? Simple: loop experts with warp reduction.
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    for (int e = warp; e < n_exp; e += n_warps) {
        const float* we = w + (size_t) e * n_embd;
        float acc = 0.0f;
        for (int i = lane; i < n_embd; i += 32) acc += x[i] * we[i];
        float logit = warp_sum(acc);
        if (lane == 0) {
            float sc = 1.0f / (1.0f + expf(-logit));
            scores[e] = sc;
            choice[e] = sc + bias[e];
        }
    }
    __syncthreads();

    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best = -1;
            float best_v = -1e30f;
            for (int e = 0; e < n_exp; ++e) {
                if (choice[e] > best_v) {
                    best_v = choice[e];
                    best = e;
                }
            }
            choice[best] = -1e30f;
            top_idx[k] = best;
            top_w[k] = scores[best];
            sum += scores[best];
        }
        float inv = route_scale / (sum + 1e-20f);
        for (int k = 0; k < top_k; ++k) top_w[k] *= inv;
    }
}

__global__ void k_softcap(float* __restrict__ logits, float cap, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) logits[i] = cap * tanhf(logits[i] / cap);
}

// ---- Dispatch helper for Strata's native_mmvq ----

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
    DevTensor q_a, q_b, kv_a_mqa, k_b, v_b, mla_gate, attn_output;
    GatedNormW q_a_norm, kv_a_norm;
    size_t k_b_head_bytes = 0;
    size_t v_b_head_bytes = 0;

    // Layer 0 dense FFN
    DevTensor ffn_gate, ffn_up, ffn_down;

    // MoE layers 1..31
    DevTensor shexp_gate, shexp_up, shexp_down;
    float* router_w = nullptr;
    float* router_bias = nullptr;
    K::NativeExpertLayout exp_layout{};
#if defined(STRATA_GC4_CPU_POOL)
    CPU::NativeFmt cpu_fmt{};
#endif
    // Per-expert pointers: if vram_ptrs[e] != 0 it lives in VRAM, else host_ptrs[e] lives in host RAM.
    std::vector<uint64_t> vram_ptrs;
    std::vector<const uint8_t*> host_ptrs;
};

struct Gc4Engine {
    // Geometry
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
    int max_ctx = 16384;
    int eos_id = 2;

    float rms_eps = 1e-6f;
    float norm_gate_weight = 2.0f;
    float route_scale = 2.5f;
    float swiglu_limit = 10.0f;
    float logit_softcap = 30.0f;
    float alpha_q = 1.0f;
    float alpha_kv = 1.0f;
    float attn_scale = 1.0f;

    cudaStream_t st = nullptr;
    std::vector<void*> gpu_allocs;
    std::vector<uint8_t*> host_expert_slabs;

    // Embedding & output head
    DevTensor tok_embd, lm_head;
    size_t embd_row_bytes = 0;
    GatedNormW output_norm;
    float* d_inv_freq = nullptr;

    std::vector<LayerW> layers;

    // Recurrent & KV state
    int n_gdn = 0, n_mla = 0;
    std::vector<float*> d_conv_hist;   // [n_gdn], each 8192 * 3 floats
    std::vector<float*> d_ssm_state;   // [n_gdn], each 32 * 128 * 128 floats (2 MiB/layer)
    std::vector<half*> d_kv_cache;     // [n_mla], each max_ctx * 576 halfs

    // Scratch buffers on GPU
    int32_t* d_tok = nullptr;
    float* d_x = nullptr;
    float* d_h = nullptr;
    float* d_out = nullptr;
    float* d_qkv = nullptr;            // 8192
    float* d_qkv_conv = nullptr;       // 8192
    float* d_z = nullptr;              // 4096
    float* d_ab_raw = nullptr;         // 64 (alpha[32], beta[32])
    float* d_gdn_gb = nullptr;         // 64 (gate[32], beta[32])
    float* d_gdn_y = nullptr;          // 4096
    float* d_q_lat = nullptr;          // 1536
    float* d_q_full = nullptr;         // 6144
    float* d_q_nope = nullptr;         // 4096
    float* d_q_rot = nullptr;          // 2048
    float* d_q_abs = nullptr;          // 16384 (32 * 512)
    float* d_kv_raw = nullptr;         // 576
    float* d_c_kv = nullptr;           // 512
    float* d_o_lat = nullptr;          // 16384 (32 * 512)
    float* d_ff_g = nullptr;           // 8192
    float* d_ff_u = nullptr;           // 8192
    float* d_ff_h = nullptr;           // 8192
    float* d_shared = nullptr;         // 2560
    float* d_logits = nullptr;         // vocab_size
    void* d_q8 = nullptr;              // scratch q8_1
    // MoE GPU scratch
    int32_t* d_top_idx = nullptr;      // top_k
    float* d_top_w = nullptr;          // top_k
    unsigned long long* d_grp_ptr = nullptr;
    int32_t* d_grp_start = nullptr;
    int32_t* d_n_groups = nullptr;
    int32_t* d_ent_dst = nullptr;
    int32_t* d_ent_tok = nullptr;
    void* d_moe_scratch = nullptr;
    float* d_moe_parts = nullptr;      // top_k * 2560

    // Pinned host staging for hybrid CPU/GPU MoE
    int32_t* h_top_idx = nullptr;
    float* h_top_w = nullptr;
    float* h_x_norm = nullptr;
    float* h_cpu_parts = nullptr;      // top_k * 2560
    unsigned long long* h_grp_ptr = nullptr;
    int32_t* h_grp_start = nullptr;
    int32_t* h_ent_dst = nullptr;
    int32_t* h_ent_tok = nullptr;
    std::vector<float> h_logits;

#if defined(STRATA_GC4_CPU_POOL)
    std::unique_ptr<CPU::ExpertPool> cpu_pool;
#endif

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

    void init_yarn_inv_freq() {
        const float base = 100000.0f;
        const float factor = 32.0f;
        const float orig_ctx = 32768.0f;
        const float beta_fast = 32.0f;
        const float beta_slow = 1.0f;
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
            float inv_extrap = 1.0f / pos_freq;
            float inv_interp = 1.0f / (factor * pos_freq);
            float ramp = std::min(std::max(((float) i - low) / (high - low), 0.0f), 1.0f);
            inv_freq[i] = inv_interp * ramp + inv_extrap * (1.0f - ramp);
        }
        d_inv_freq = (float*) gpu_alloc(inv_freq.size() * sizeof(float));
        CK(cudaMemcpy(d_inv_freq, inv_freq.data(), inv_freq.size() * sizeof(float), cudaMemcpyHostToDevice));

        const float mscale = 0.1f * 1.0f * std::log(factor) + 1.0f;
        attn_scale = (mscale * mscale) / std::sqrt((float) (qk_nope + qk_rope));
        alpha_q = std::sqrt((float) n_embd / (float) q_lora);
        alpha_kv = std::sqrt((float) n_embd / (float) kv_lora);
    }

    void load(const std::string& gguf_path, int vram_reserve_mib, int ctx_limit) {
        auto t0 = Clock::now();
        CK(cudaStreamCreate(&st));
        max_ctx = ctx_limit;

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

        // 2. Dense layer weights (all 32 layers)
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
                L.q_a = upload_tensor(f, p + "attn_q_a.weight");
                L.q_a_norm = upload_gated_norm(f, p + "attn_q_a_norm");
                L.q_b = upload_tensor(f, p + "attn_q_b.weight");
                L.kv_a_mqa = upload_tensor(f, p + "attn_kv_a_mqa.weight");
                L.kv_a_norm = upload_gated_norm(f, p + "attn_kv_a_norm");
                L.k_b = upload_tensor(f, p + "attn_k_b.weight");
                L.v_b = upload_tensor(f, p + "attn_v_b.weight");
                L.k_b_head_bytes = L.k_b.bytes / (size_t) n_heads;
                L.v_b_head_bytes = L.v_b.bytes / (size_t) n_heads;
                L.mla_gate = upload_tensor(f, p + "attn_gate.weight");
                L.attn_output = upload_tensor(f, p + "attn_output.weight");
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

        // 3. Allocate recurrent state, KV cache, and scratch BEFORE expert placement
        d_conv_hist.resize(n_gdn);
        d_ssm_state.resize(n_gdn);
        for (int i = 0; i < n_gdn; ++i) {
            d_conv_hist[i] = (float*) gpu_alloc(8192 * 3 * sizeof(float));
            d_ssm_state[i] = (float*) gpu_alloc((size_t) gdn_hv * gdn_dk * gdn_dv * sizeof(float));
        }
        d_kv_cache.resize(n_mla);
        for (int i = 0; i < n_mla; ++i) {
            d_kv_cache[i] = (half*) gpu_alloc((size_t) max_ctx * (kv_lora + qk_rope) * sizeof(half));
        }
        reset_state();

        d_tok = (int32_t*) gpu_alloc(sizeof(int32_t));
        d_x = (float*) gpu_alloc(n_embd * sizeof(float));
        d_h = (float*) gpu_alloc(n_embd * sizeof(float));
        d_out = (float*) gpu_alloc(n_embd * sizeof(float));
        d_qkv = (float*) gpu_alloc(8192 * sizeof(float));
        d_qkv_conv = (float*) gpu_alloc(8192 * sizeof(float));
        d_z = (float*) gpu_alloc(4096 * sizeof(float));
        d_ab_raw = (float*) gpu_alloc(64 * sizeof(float));
        d_gdn_gb = (float*) gpu_alloc(64 * sizeof(float));
        d_gdn_y = (float*) gpu_alloc(4096 * sizeof(float));
        d_q_lat = (float*) gpu_alloc(q_lora * sizeof(float));
        d_q_full = (float*) gpu_alloc((size_t) n_heads * (qk_nope + qk_rope) * sizeof(float));
        d_q_nope = (float*) gpu_alloc((size_t) n_heads * qk_nope * sizeof(float));
        d_q_rot = (float*) gpu_alloc((size_t) n_heads * qk_rope * sizeof(float));
        d_q_abs = (float*) gpu_alloc((size_t) n_heads * kv_lora * sizeof(float));
        d_kv_raw = (float*) gpu_alloc((kv_lora + qk_rope) * sizeof(float));
        d_c_kv = (float*) gpu_alloc(kv_lora * sizeof(float));
        d_o_lat = (float*) gpu_alloc((size_t) n_heads * kv_lora * sizeof(float));
        d_ff_g = (float*) gpu_alloc(n_ff_dense * sizeof(float));
        d_ff_u = (float*) gpu_alloc(n_ff_dense * sizeof(float));
        d_ff_h = (float*) gpu_alloc(n_ff_dense * sizeof(float));
        d_shared = (float*) gpu_alloc(n_embd * sizeof(float));
        d_logits = (float*) gpu_alloc((size_t) vocab_size * sizeof(float));
        d_q8 = gpu_alloc(K::native_q8_1_bytes(n_ff_dense, 1));

        d_top_idx = (int32_t*) gpu_alloc(top_k * sizeof(int32_t));
        d_top_w = (float*) gpu_alloc(top_k * sizeof(float));
        d_grp_ptr = (unsigned long long*) gpu_alloc(top_k * sizeof(unsigned long long));
        d_grp_start = (int32_t*) gpu_alloc((top_k + 1) * sizeof(int32_t));
        d_n_groups = (int32_t*) gpu_alloc(sizeof(int32_t));
        d_ent_dst = (int32_t*) gpu_alloc(top_k * sizeof(int32_t));
        d_ent_tok = (int32_t*) gpu_alloc(top_k * sizeof(int32_t));
        d_moe_scratch = gpu_alloc(K::native_expert_scratch_bytes(top_k, n_ff_moe));
        d_moe_parts = (float*) gpu_alloc((size_t) top_k * n_embd * sizeof(float));

        CK(cudaMallocHost(&h_top_idx, top_k * sizeof(int32_t)));
        CK(cudaMallocHost(&h_top_w, top_k * sizeof(float)));
        CK(cudaMallocHost(&h_x_norm, n_embd * sizeof(float)));
        CK(cudaMallocHost(&h_cpu_parts, (size_t) top_k * n_embd * sizeof(float)));
        CK(cudaMallocHost(&h_grp_ptr, top_k * sizeof(unsigned long long)));
        CK(cudaMallocHost(&h_grp_start, (top_k + 1) * sizeof(int32_t)));
        CK(cudaMallocHost(&h_ent_dst, top_k * sizeof(int32_t)));
        CK(cudaMallocHost(&h_ent_tok, top_k * sizeof(int32_t)));
        h_logits.resize(vocab_size);

        // 4. Pack MoE experts [gate | up | down]: fill remaining VRAM first, rest in host RAM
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
            if (!tg || !tu || !td) {
                std::fprintf(stderr, "strata-gc4: missing MoE expert tensors at layer %d\n", l);
                std::exit(1);
            }
            L.exp_layout = K::native_expert_layout((int) tg->type, (int) td->type, n_embd, n_ff_moe);
            if (!K::native_expert_supported((int) tg->type, (int) td->type, n_embd, n_ff_moe)) {
                std::fprintf(stderr, "strata-gc4: unsupported GPU expert pair %s/%s at layer %d\n",
                             strata::ggml_type_name(tg->type), strata::ggml_type_name(td->type), l);
                std::exit(1);
            }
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

            // Pack whole layer into one temporary/permanent host slab
            uint8_t* host_slab = new uint8_t[(size_t) n_experts * blob_bytes];
            for (int e = 0; e < n_experts; ++e) {
                uint8_t* dst = host_slab + (size_t) e * blob_bytes;
                std::memcpy(dst, g_base + (size_t) e * gu_slice, gu_slice);
                std::memcpy(dst + L.exp_layout.up_off, u_base + (size_t) e * gu_slice, gu_slice);
                std::memcpy(dst + L.exp_layout.down_off, d_base + (size_t) e * d_slice, d_slice);
            }

            L.vram_ptrs.assign(n_experts, 0);
            L.host_ptrs.assign(n_experts, nullptr);
            int n_vram = (int) std::min<size_t>((size_t) n_experts, vram_budget / blob_bytes);
            // Spread VRAM budget evenly across remaining layers so early/middle/late layers all get GPU hits
            const int rem_layers = n_layers - l;
            if (rem_layers > 0) {
                int fair = (int) ((vram_budget / (size_t) rem_layers) / blob_bytes);
                if (fair > 0) n_vram = std::min(n_vram, fair);
            }

            if (n_vram > 0) {
                uint8_t* d_slab = (uint8_t*) gpu_alloc((size_t) n_vram * blob_bytes);
                CK(cudaMemcpy(d_slab, host_slab, (size_t) n_vram * blob_bytes, cudaMemcpyHostToDevice));
                for (int e = 0; e < n_vram; ++e) {
                    L.vram_ptrs[e] = (uint64_t) (uintptr_t) (d_slab + (size_t) e * blob_bytes);
                }
                vram_budget -= (size_t) n_vram * blob_bytes;
                total_vram_exps += n_vram;
            }
            if (n_vram < n_experts) {
                // Keep only host experts in RAM (free VRAM-resident prefix to save host RAM)
                const int n_host = n_experts - n_vram;
                uint8_t* compact = new uint8_t[(size_t) n_host * blob_bytes];
                std::memcpy(compact, host_slab + (size_t) n_vram * blob_bytes, (size_t) n_host * blob_bytes);
                delete[] host_slab;
                host_expert_slabs.push_back(compact);
                for (int e = n_vram; e < n_experts; ++e) {
                    L.host_ptrs[e] = compact + (size_t) (e - n_vram) * blob_bytes;
                }
                total_host_exps += n_host;
            } else {
                delete[] host_slab;
            }
        }

#if defined(STRATA_GC4_CPU_POOL)
        if (total_host_exps > 0) {
            cpu_pool = std::make_unique<CPU::ExpertPool>(0, /*pin=*/true, /*host_works=*/true);
        }
#else
        if (total_host_exps > 0) {
            std::fprintf(stderr, "strata-gc4: %d host experts require STRATA_GC4_CPU_POOL\n", total_host_exps);
            std::exit(1);
        }
#endif

        CK(cudaMemGetInfo(&free_vram, &total_vram));
        std::fprintf(stderr,
                     "strata-gc4: loaded %s in %.1f s | experts: %d VRAM + %d RAM | KV %d tok (%.0f MiB) | free VRAM %.0f MiB\n",
                     gguf_path.c_str(), ms_since(t0) / 1000.0, total_vram_exps, total_host_exps, max_ctx,
                     (double) n_mla * max_ctx * (kv_lora + qk_rope) * sizeof(half) / (1024.0 * 1024.0),
                     (double) free_vram / (1024.0 * 1024.0));
    }

    void reset_state() {
        for (int i = 0; i < n_gdn; ++i) {
            CK(cudaMemsetAsync(d_conv_hist[i], 0, 8192 * 3 * sizeof(float), st));
            CK(cudaMemsetAsync(d_ssm_state[i], 0, (size_t) gdn_hv * gdn_dk * gdn_dv * sizeof(float), st));
        }
        CK(cudaStreamSynchronize(st));
    }

    void forward_token(int32_t token_id, int pos, bool need_logits) {
        CK(cudaMemcpyAsync(d_tok, &token_id, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        K::iq_embed_rows(tok_embd.type, tok_embd.ptr, embd_row_bytes, d_tok, 1, n_embd, d_x, st);

        for (int l = 0; l < n_layers; ++l) {
            const auto& L = layers[l];

            // 1. Pre-attention GatedNorm
            k_gated_norm<<<1, 256, 0, st>>>(d_x, L.attn_norm.w, L.attn_norm.gate_up, L.attn_norm.gate_down,
                                            d_h, n_embd, norm_rank, rms_eps, norm_gate_weight, 1.0f);
            K::native_quantize_q8_1(d_h, d_q8, n_embd, 1, st);

            // 2. Mixer (GDN or MLA)
            if (L.is_gdn) {
                mmvq_dispatch(L.attn_qkv.type, L.attn_qkv.ptr, d_q8, d_qkv, n_embd, 8192, 1, st);
                mmvq_dispatch(L.attn_gate.type, L.attn_gate.ptr, d_q8, d_z, n_embd, 4096, 1, st);
                mmvq_dispatch(L.ssm_alpha.type, L.ssm_alpha.ptr, d_q8, d_ab_raw, n_embd, gdn_hv, 1, st);
                mmvq_dispatch(L.ssm_beta.type, L.ssm_beta.ptr, d_q8, d_ab_raw + gdn_hv, n_embd, gdn_hv, 1, st);

                k_gdn_ab<<<1, 32, 0, st>>>(d_ab_raw, d_ab_raw + gdn_hv, L.ssm_dt, L.ssm_a, d_gdn_gb,
                                           d_gdn_gb + gdn_hv, gdn_hv);
                K::fused_gdn_conv_l2(d_conv_hist[L.gdn_idx], d_qkv, L.ssm_conv, d_qkv_conv, 8192, 2 * gdn_hk,
                                     rms_eps, st);
                k_gc4_gdn_step_norm<<<gdn_hv, dim3(128, 4), 0, st>>>(
                    d_ssm_state[L.gdn_idx], d_qkv_conv, d_qkv_conv + 2048, d_qkv_conv + 4096, d_gdn_gb,
                    d_gdn_gb + gdn_hv, d_z, L.ssm_norm, rms_eps, 2.0f, d_gdn_y, gdn_hk, gdn_hv);

                K::native_quantize_q8_1(d_gdn_y, d_q8, 4096, 1, st);
                mmvq_dispatch(L.ssm_out.type, L.ssm_out.ptr, d_q8, d_out, 4096, n_embd, 1, st);
            } else {
                // MLA: q_a -> GatedNorm(*alpha_q) -> q_b; kv_a_mqa -> c_kv GatedNorm(*alpha_kv) + k_rot; gate
                mmvq_dispatch(L.q_a.type, L.q_a.ptr, d_q8, d_q_lat, n_embd, q_lora, 1, st);
                mmvq_dispatch(L.kv_a_mqa.type, L.kv_a_mqa.ptr, d_q8, d_kv_raw, n_embd, kv_lora + qk_rope, 1, st);
                mmvq_dispatch(L.mla_gate.type, L.mla_gate.ptr, d_q8, d_z, n_embd, n_heads * v_dim, 1, st);

                k_gated_norm<<<1, 256, 0, st>>>(d_q_lat, L.q_a_norm.w, L.q_a_norm.gate_up, L.q_a_norm.gate_down,
                                                d_q_lat, q_lora, norm_rank, rms_eps, norm_gate_weight, alpha_q);
                K::native_quantize_q8_1(d_q_lat, d_q8, q_lora, 1, st);
                mmvq_dispatch(L.q_b.type, L.q_b.ptr, d_q8, d_q_full, q_lora, n_heads * (qk_nope + qk_rope), 1, st);

                k_gated_norm<<<1, 256, 0, st>>>(d_kv_raw, L.kv_a_norm.w, L.kv_a_norm.gate_up, L.kv_a_norm.gate_down,
                                                d_c_kv, kv_lora, norm_rank, rms_eps, norm_gate_weight, alpha_kv);

                half* kv_pos = d_kv_cache[L.mla_idx] + (size_t) pos * (kv_lora + qk_rope);
                k_mla_prep_and_cache<<<n_heads + 1, 256, 0, st>>>(d_q_full, d_c_kv, d_kv_raw + kv_lora, d_inv_freq,
                                                                  d_q_nope, d_q_rot, kv_pos, pos, n_heads);

                // Absorb q_nope [32, 128] -> q_abs [32, 512] via k_b [32, 512, 128]
                for (int hd = 0; hd < n_heads; ++hd) {
                    K::native_quantize_q8_1(d_q_nope + hd * qk_nope, d_q8, qk_nope, 1, st);
                    mmvq_dispatch(L.k_b.type, (const uint8_t*) L.k_b.ptr + (size_t) hd * L.k_b_head_bytes, d_q8,
                                  d_q_abs + hd * kv_lora, qk_nope, kv_lora, 1, st);
                }

                // Exact online-softmax absorbed attention
                k_mla_attn<<<n_heads, 256, 0, st>>>(d_q_abs, d_q_rot, d_kv_cache[L.mla_idx], d_o_lat, pos + 1,
                                                    attn_scale);

                // Un-absorb o_lat [32, 512] -> d_gdn_y [32, 128] via v_b [32, 128, 512]
                for (int hd = 0; hd < n_heads; ++hd) {
                    K::native_quantize_q8_1(d_o_lat + hd * kv_lora, d_q8, kv_lora, 1, st);
                    mmvq_dispatch(L.v_b.type, (const uint8_t*) L.v_b.ptr + (size_t) hd * L.v_b_head_bytes, d_q8,
                                  d_gdn_y + hd * v_dim, kv_lora, v_dim, 1, st);
                }

                // Gated attention + o_proj
                k_mul_sigmoid<<<(n_heads * v_dim) / 256, 256, 0, st>>>(d_gdn_y, d_z, n_heads * v_dim);
                K::native_quantize_q8_1(d_gdn_y, d_q8, n_heads * v_dim, 1, st);
                mmvq_dispatch(L.attn_output.type, L.attn_output.ptr, d_q8, d_out, n_heads * v_dim, n_embd, 1, st);
            }

            // 3. Post-attention GatedNorm + residual
            k_gated_norm<<<1, 256, 0, st>>>(d_out, L.post_attn_norm.w, L.post_attn_norm.gate_up,
                                            L.post_attn_norm.gate_down, d_out, n_embd, norm_rank, rms_eps,
                                            norm_gate_weight, 1.0f);
            k_add_vec<<<n_embd / 256, 256, 0, st>>>(d_x, d_out, n_embd);

            // 4. Pre-FFN GatedNorm
            k_gated_norm<<<1, 256, 0, st>>>(d_x, L.ffn_norm.w, L.ffn_norm.gate_up, L.ffn_norm.gate_down,
                                            d_h, n_embd, norm_rank, rms_eps, norm_gate_weight, 1.0f);
            K::native_quantize_q8_1(d_h, d_q8, n_embd, 1, st);

            // 5. FFN (dense layer 0 or MoE layers 1..31)
            if (!L.is_moe) {
                mmvq_dispatch(L.ffn_gate.type, L.ffn_gate.ptr, d_q8, d_ff_g, n_embd, n_ff_dense, 1, st);
                mmvq_dispatch(L.ffn_up.type, L.ffn_up.ptr, d_q8, d_ff_u, n_embd, n_ff_dense, 1, st);
                k_swiglu_clamp<<<n_ff_dense / 256, 256, 0, st>>>(d_ff_g, d_ff_u, d_ff_h, swiglu_limit, n_ff_dense);
                K::native_quantize_q8_1(d_ff_h, d_q8, n_ff_dense, 1, st);
                mmvq_dispatch(L.ffn_down.type, L.ffn_down.ptr, d_q8, d_out, n_ff_dense, n_embd, 1, st);
            } else {
                // Shared expert on GPU
                mmvq_dispatch(L.shexp_gate.type, L.shexp_gate.ptr, d_q8, d_ff_g, n_embd, n_ff_moe, 1, st);
                mmvq_dispatch(L.shexp_up.type, L.shexp_up.ptr, d_q8, d_ff_u, n_embd, n_ff_moe, 1, st);
                k_swiglu_clamp<<<n_ff_moe / 256, 256, 0, st>>>(d_ff_g, d_ff_u, d_ff_h, swiglu_limit, n_ff_moe);
                // Router on GPU (reads d_h before we overwrite d_q8? d_h is untouched!)
                k_gc4_router<<<1, 256, 0, st>>>(d_h, L.router_w, L.router_bias, d_top_idx, d_top_w, n_embd,
                                                n_experts, top_k, route_scale);
                CK(cudaMemcpyAsync(h_top_idx, d_top_idx, top_k * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(h_top_w, d_top_w, top_k * sizeof(float), cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(h_x_norm, d_h, n_embd * sizeof(float), cudaMemcpyDeviceToHost, st));

                // Finish shared expert down on GPU
                K::native_quantize_q8_1(d_ff_h, d_q8, n_ff_moe, 1, st);
                mmvq_dispatch(L.shexp_down.type, L.shexp_down.ptr, d_q8, d_shared, n_ff_moe, n_embd, 1, st);
                // Re-quantize d_h into d_q8 for GPU routed experts
                K::native_quantize_q8_1(d_h, d_q8, n_embd, 1, st);
                CK(cudaStreamSynchronize(st));

                // Split top-8 between VRAM (GPU) and host RAM (CPU pool)
                int n_gpu = 0;
                int cpu_slots[16];
                int cpu_exps[16];
                int n_cpu = 0;
                for (int k = 0; k < top_k; ++k) {
                    int e = h_top_idx[k];
                    if (L.vram_ptrs[e] != 0) {
                        h_grp_ptr[n_gpu] = (unsigned long long) L.vram_ptrs[e];
                        h_grp_start[n_gpu] = n_gpu;
                        h_ent_dst[n_gpu] = k;
                        h_ent_tok[n_gpu] = 0;
                        ++n_gpu;
                    } else {
                        cpu_slots[n_cpu] = k;
                        cpu_exps[n_cpu] = e;
                        ++n_cpu;
                    }
                }
                h_grp_start[n_gpu] = n_gpu;

                if (n_gpu > 0) {
                    CK(cudaMemcpyAsync(d_grp_ptr, h_grp_ptr, n_gpu * sizeof(unsigned long long),
                                       cudaMemcpyHostToDevice, st));
                    CK(cudaMemcpyAsync(d_grp_start, h_grp_start, (n_gpu + 1) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, st));
                    CK(cudaMemcpyAsync(d_n_groups, &n_gpu, sizeof(int32_t), cudaMemcpyHostToDevice, st));
                    CK(cudaMemcpyAsync(d_ent_dst, h_ent_dst, n_gpu * sizeof(int32_t), cudaMemcpyHostToDevice, st));
                    CK(cudaMemcpyAsync(d_ent_tok, h_ent_tok, n_gpu * sizeof(int32_t), cudaMemcpyHostToDevice, st));
                    K::native_expert_grouped(L.exp_layout, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                             n_gpu, n_gpu, d_q8, d_moe_scratch, d_moe_parts, st, n_gpu);
                }

#if defined(STRATA_GC4_CPU_POOL)
                if (n_cpu > 0) {
                    alignas(64) uint8_t act_q[4096];
                    CPU::native_quant_act(L.cpu_fmt, h_x_norm, act_q);
                    struct CpuCtx {
                        const LayerW* L;
                        const uint8_t* act;
                        const int* exps;
                        const int* slots;
                        float* parts;
                        int n_embd, n_ff;
                    } cctx{&L, act_q, cpu_exps, cpu_slots, h_cpu_parts, n_embd, n_ff_moe};
                    cpu_pool->run_range(
                        n_cpu,
                        [](void* p, int idx) {
                            auto* c = (CpuCtx*) p;
                            const uint8_t* blob = c->L->host_ptrs[c->exps[idx]];
                            const void* acts[1] = {c->act};
                            alignas(64) float ff[768];
                            float* ffs[1] = {ff};
                            CPU::native_gu_rows(c->L->cpu_fmt, blob, acts, 1, ffs, 0, c->n_ff);
                            alignas(64) uint8_t hq[1024];
                            CPU::native_quant_h(c->L->cpu_fmt, ff, hq);
                            const void* hqs[1] = {hq};
                            float* outs[1] = {c->parts + (size_t) c->slots[idx] * c->n_embd};
                            CPU::native_down_rows(c->L->cpu_fmt, blob, hqs, 1, outs, 0, c->n_embd);
                        },
                        &cctx);
                    for (int i = 0; i < n_cpu; ++i) {
                        int k = cpu_slots[i];
                        CK(cudaMemcpyAsync(d_moe_parts + (size_t) k * n_embd, h_cpu_parts + (size_t) k * n_embd,
                                           n_embd * sizeof(float), cudaMemcpyHostToDevice, st));
                    }
                }
#endif
                // Weighted combine of all top_k parts + shared expert -> d_out
                K::native_moe_combine(d_moe_parts, d_top_w, d_shared, d_out, n_embd, top_k, st);
            }

            // 6. Post-FFN GatedNorm + residual
            k_gated_norm<<<1, 256, 0, st>>>(d_out, L.post_ffw_norm.w, L.post_ffw_norm.gate_up,
                                            L.post_ffw_norm.gate_down, d_out, n_embd, norm_rank, rms_eps,
                                            norm_gate_weight, 1.0f);
            k_add_vec<<<n_embd / 256, 256, 0, st>>>(d_x, d_out, n_embd);
        }

        if (need_logits) {
            k_gated_norm<<<1, 256, 0, st>>>(d_x, output_norm.w, output_norm.gate_up, output_norm.gate_down,
                                            d_h, n_embd, norm_rank, rms_eps, norm_gate_weight, 1.0f);
            K::native_quantize_q8_1(d_h, d_q8, n_embd, 1, st);
            mmvq_dispatch(lm_head.type, lm_head.ptr, d_q8, d_logits, n_embd, vocab_size, 1, st);
            k_softcap<<<(vocab_size + 255) / 256, 256, 0, st>>>(d_logits, logit_softcap, vocab_size);
            CK(cudaMemcpyAsync(h_logits.data(), d_logits, (size_t) vocab_size * sizeof(float),
                               cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
        }
    }

    int32_t sample_logits(const strata::qwen35::Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
        strata::qwen35::apply_penalties(h_logits, s, hist);
        if (s.temperature <= 0.0f) {
            return (int32_t) (std::max_element(h_logits.begin(), h_logits.end()) - h_logits.begin());
        }
        const int V = vocab_size;
        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(V);
        float max_l = *std::max_element(h_logits.begin(), h_logits.end());
        for (int i = 0; i < V; ++i) cand.push_back({h_logits[i], i});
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
        for (uint8_t* s : host_expert_slabs) delete[] s;
        if (h_top_idx) cudaFreeHost(h_top_idx);
        if (h_top_w) cudaFreeHost(h_top_w);
        if (h_x_norm) cudaFreeHost(h_x_norm);
        if (h_cpu_parts) cudaFreeHost(h_cpu_parts);
        if (h_grp_ptr) cudaFreeHost(h_grp_ptr);
        if (h_grp_start) cudaFreeHost(h_grp_start);
        if (h_ent_dst) cudaFreeHost(h_ent_dst);
        if (h_ent_tok) cudaFreeHost(h_ent_tok);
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

}  // namespace

namespace strata::gigachat4 {

int run(int argc, char** argv) {
    std::string model_path;
    std::string tokens_arg;
    int max_tokens = 64;
    int max_ctx = 16384;
    int vram_reserve_mib = 960;
    float temp = 0.0f;
    bool serve = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--model" || a == "--native" || a == "-m") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) tokens_arg = argv[++i];
        else if ((a == "--n" || a == "-n") && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--max-context" && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (a == "--vram-reserve-mib" && i + 1 < argc) vram_reserve_mib = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = (float) std::atof(argv[++i]);
        else if (a == "--serve") serve = true;
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: strata-gc4 --model PATH.gguf [--tokens IDS --n N | --serve] [--max-context N] [--vram-reserve-mib N]\n");
        return 1;
    }

    Gc4Engine eng;
    eng.load(model_path, vram_reserve_mib, max_ctx);

    if (!serve) {
        auto prompt = parse_ids(tokens_arg);
        if (prompt.empty()) prompt = {1};
        eng.reset_state();

        auto t_pp0 = Clock::now();
        for (size_t i = 0; i < prompt.size(); ++i) {
            eng.forward_token(prompt[i], (int) i, i + 1 == prompt.size());
        }
        double pp_ms = ms_since(t_pp0);

        strata::qwen35::Sampling samp;
        samp.temperature = temp;
        std::mt19937_64 rng(42);
        std::vector<int32_t> hist = prompt;
        std::vector<int32_t> gen;

        auto t_tg0 = Clock::now();
        int pos = (int) prompt.size();
        for (int step = 0; step < max_tokens && pos < eng.max_ctx; ++step) {
            int32_t tok = eng.sample_logits(samp, hist, rng);
            gen.push_back(tok);
            hist.push_back(tok);
            std::printf("%d%s", tok, (step + 1 < max_tokens) ? " " : "");
            std::fflush(stdout);
            if (tok == eng.eos_id) break;
            eng.forward_token(tok, pos++, true);
        }
        double tg_ms = ms_since(t_tg0);
        std::printf("\n");
        std::fprintf(stderr, "strata-gc4: prompt %zu tok in %.1f ms (%.1f tok/s) | gen %zu tok in %.1f ms (%.1f tok/s)\n",
                     prompt.size(), pp_ms, prompt.size() * 1000.0 / std::max(pp_ms, 1e-3),
                     gen.size(), tg_ms, gen.size() * 1000.0 / std::max(tg_ms, 1e-3));
        return 0;
    }

    // ---- --serve protocol (compatible with Strata serve/server.py) ----
    std::printf("READY %d\n", eng.max_ctx);
    std::fflush(stdout);
    std::mt19937_64 rng(12345);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "QUIT") break;
        if (line.rfind("GEN ", 0) != 0) continue;

        std::istringstream iss(line.substr(4));
        int max_new = 256;
        strata::qwen35::Sampling samp;
        std::string tok;
        std::vector<int32_t> prompt;
        while (iss >> tok) {
            if (tok.rfind("max_tokens=", 0) == 0) max_new = std::atoi(tok.c_str() + 11);
            else if (tok.rfind("temperature=", 0) == 0) samp.temperature = (float) std::atof(tok.c_str() + 12);
            else if (tok.rfind("top_p=", 0) == 0) samp.top_p = (float) std::atof(tok.c_str() + 6);
            else if (tok.rfind("top_k=", 0) == 0) samp.top_k = std::atoi(tok.c_str() + 6);
            else if (tok.rfind("repeat_penalty=", 0) == 0) samp.repeat = (float) std::atof(tok.c_str() + 15);
            else if (tok.rfind("seed=", 0) == 0) {
                samp.seed = std::strtoull(tok.c_str() + 5, nullptr, 10);
                if (samp.seed) rng.seed(samp.seed);
            } else if (tok.rfind("tokens=", 0) == 0) {
                prompt = parse_ids(tok.c_str() + 7);
            }
        }
        if (prompt.empty()) {
            std::printf("DONE 0 0\n");
            std::fflush(stdout);
            continue;
        }

        eng.reset_state();
        auto t_pp0 = Clock::now();
        for (size_t i = 0; i < prompt.size(); ++i) {
            eng.forward_token(prompt[i], (int) i, i + 1 == prompt.size());
        }
        double pp_ms = ms_since(t_pp0);
        std::printf("PP %zu %.1f\n", prompt.size(), pp_ms);
        std::fflush(stdout);

        auto hist = strata::qwen35::penalty_history_start(prompt, false);
        int pos = (int) prompt.size();
        int n_gen = 0;
        auto t_tg0 = Clock::now();
        for (int step = 0; step < max_new && pos < eng.max_ctx; ++step) {
            int32_t next_tok = eng.sample_logits(samp, hist, rng);
            ++n_gen;
            hist.push_back(next_tok);
            std::printf("T %d\n", next_tok);
            std::fflush(stdout);
            if (next_tok == eng.eos_id) break;
            eng.forward_token(next_tok, pos++, true);
        }
        double tg_ms = ms_since(t_tg0);
        std::printf("DONE %d %.1f\n", n_gen, tg_ms);
        std::fflush(stdout);
    }
    return 0;
}

}  // namespace strata::gigachat4
