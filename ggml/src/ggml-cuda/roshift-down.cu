#include "roshift-down.cuh"
#include "dequantize.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

static constexpr int RS_TILE_M  = 128;
static constexpr int RS_QBLK    = 32;
static constexpr int RS_N_SUB   = RS_TILE_M / RS_QBLK; // 4
static constexpr int RS_SPLIT_K = 6;

enum RoShiftFmt {
    RS_FMT_AUTO = 0,
    RS_FMT_Q4_0 = 1,
    RS_FMT_Q6_0 = 2,
};

struct alignas(8) RoShiftScale4 {
    half d[RS_N_SUB];
};
static_assert(sizeof(RoShiftScale4) == 8, "RoShiftScale4 must be 8 bytes");

struct alignas(64) RoShiftWeightsQ4_0 {
    uint8_t q[64];
};
static_assert(sizeof(RoShiftWeightsQ4_0) == 64, "RoShiftWeightsQ4_0 must be 64 bytes");

struct alignas(32) RoShiftWeightsQ6_0 {
    uint8_t ql[64];
    uint8_t qh[32];
};
static_assert(sizeof(RoShiftWeightsQ6_0) == 96, "RoShiftWeightsQ6_0 must be 96 bytes");

struct RoShiftConfig {
    bool       enabled      = false;
    float      sparsity     = 0.0f;
    RoShiftFmt fmt          = RS_FMT_AUTO;
    bool       use_shift    = true;
    bool       verbose      = false;
    int        min_layer    = 1;     // skip layer 0 by default (most sensitive)
    int        max_layer    = 9999;
    int        split_k      = RS_SPLIT_K;
    size_t     vram_reserve = 256ULL * 1024 * 1024;
};

static float parse_float_c_rs(const char * s) {
    if (!s) return 0.0f;
    while (*s == ' ' || *s == '\t') ++s;
    float sign = 1.0f;
    if (*s == '-') { sign = -1.0f; ++s; } else if (*s == '+') { ++s; }
    double val = 0.0;
    while (*s >= '0' && *s <= '9') { val = val * 10.0 + (*s - '0'); ++s; }
    if (*s == '.' || *s == ',') {
        ++s;
        double frac = 0.1;
        while (*s >= '0' && *s <= '9') { val += (*s - '0') * frac; frac *= 0.1; ++s; }
    }
    return (float) (sign * val);
}

static const RoShiftConfig & get_roshift_config() {
    static const RoShiftConfig cfg = []() {
        RoShiftConfig c;
        if (const char * s = std::getenv("BEL_ROSHIFT_DOWN")) {
            float v = parse_float_c_rs(s);
            if (v > 0.01f && v <= 0.85f) {
                c.enabled  = true;
                c.sparsity = v;
            }
        }
        if (const char * s = std::getenv("BEL_ROSHIFT_DOWN_FMT")) {
            if (std::strcmp(s, "q4_0") == 0 || std::strcmp(s, "q4") == 0) {
                c.fmt = RS_FMT_Q4_0;
            } else if (std::strcmp(s, "q6_0") == 0 || std::strcmp(s, "q6") == 0) {
                c.fmt = RS_FMT_Q6_0;
            }
        }
        if (const char * s = std::getenv("BEL_ROSHIFT_DOWN_SHIFT")) {
            c.use_shift = std::atoi(s) != 0;
        }
        if (const char * s = std::getenv("BEL_ROSHIFT_DOWN_VERBOSE")) {
            c.verbose = std::atoi(s) != 0;
        }
        if (const char * s = std::getenv("BEL_ROSHIFT_DOWN_MIN_LAYER")) {
            c.min_layer = std::atoi(s);
        }
        if (const char * s = std::getenv("BEL_ROSHIFT_DOWN_MAX_LAYER")) {
            c.max_layer = std::atoi(s);
        }
        if (const char * s = std::getenv("BEL_ROSHIFT_DOWN_SPLIT_K")) {
            int sk = std::atoi(s);
            if (sk >= 1 && sk <= 8) c.split_k = sk;
        }
        if (const char * s = std::getenv("BEL_ROSHIFT_DOWN_RESERVE_MIB")) {
            long mb = std::atol(s);
            if (mb >= 64 && mb <= 8192) c.vram_reserve = (size_t) mb * 1024ULL * 1024ULL;
        }
        return c;
    }();
    return cfg;
}

static bool roshift_supports_src_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F32:
            return true;
        default:
            return false;
    }
}

static int parse_blk_layer_idx(const char * name) {
    if (!name || std::strncmp(name, "blk.", 4) != 0) return -1;
    char * end = nullptr;
    long idx = std::strtol(name + 4, &end, 10);
    if (end == name + 4 || *end != '.') return -1;
    return (int) idx;
}

static bool roshift_tensor_qualifies(const ggml_tensor * src0, const RoShiftConfig & cfg) {
    if (!cfg.enabled || !src0 || !src0->data) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return false; // dense 2D only
    if (!roshift_supports_src_type(src0->type)) return false;
    if (!std::strstr(src0->name, "ffn_down")) return false;
    const int il = parse_blk_layer_idx(src0->name);
    if (il >= 0 && (il < cfg.min_layer || il > cfg.max_layer)) return false;
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    if (K < 2048 || M < RS_TILE_M || (M % RS_TILE_M) != 0) return false;
    return true;
}

// ============================================================================
// Device-side element readers for one-time GPU SoA repacking
// ============================================================================
static __device__ __forceinline__ float rs_read_q8_0(const void * row_ptr, int col) {
    const block_q8_0 * blk = (const block_q8_0 *) row_ptr + (col >> 5);
    return __half2float(blk->d) * (float) blk->qs[col & 31];
}

static __device__ __forceinline__ float rs_read_q4_0(const void * row_ptr, int col) {
    const block_q4_0 * blk = (const block_q4_0 *) row_ptr + (col >> 5);
    const int k = col & 31;
    const int q = (k < 16) ? (blk->qs[k] & 0x0F) : (blk->qs[k - 16] >> 4);
    return __half2float(blk->d) * (float) (q - 8);
}

static __device__ __forceinline__ float rs_read_q4_K(const void * row_ptr, int col) {
    const block_q4_K * blk = (const block_q4_K *) row_ptr + (col >> 8);
    const int k   = col & 255;
    const int j   = k >> 6;
    const int l   = k & 63;
    const int is  = 2 * j + (l >= 32 ? 1 : 0);
    const int b   = blk->qs[32 * j + (l & 31)];
    const int q   = (l < 32) ? (b & 0x0F) : (b >> 4);
    uint8_t sc, m;
    get_scale_min_k4(is, blk->scales, sc, m);
    return __low2float(blk->dm) * (float) sc * (float) q - __high2float(blk->dm) * (float) m;
}

static __device__ __forceinline__ float rs_read_q5_K(const void * row_ptr, int col) {
    const block_q5_K * blk = (const block_q5_K *) row_ptr + (col >> 8);
    const int k   = col & 255;
    const int j   = k >> 6;
    const int l   = k & 63;
    const int is  = 2 * j + (l >= 32 ? 1 : 0);
    const int b   = blk->qs[32 * j + (l & 31)];
    const int ql  = (l < 32) ? (b & 0x0F) : (b >> 4);
    const uint8_t hm = 1u << (2 * j + (l >= 32 ? 1 : 0));
    const int qh  = (blk->qh[l & 31] & hm) ? 16 : 0;
    uint8_t sc, m;
    get_scale_min_k4(is, blk->scales, sc, m);
    return __low2float(blk->dm) * (float) sc * (float) (ql + qh) - __high2float(blk->dm) * (float) m;
}

static __device__ __forceinline__ float rs_read_q6_K(const void * row_ptr, int col) {
    const block_q6_K * blk = (const block_q6_K *) row_ptr + (col >> 8);
    const int k      = col & 255;
    const int ip     = k >> 7;
    const int rem    = k & 127;
    const int q_half = rem >> 5;
    const int l      = rem & 31;
    const uint8_t ql_byte = blk->ql[64 * ip + (q_half & 1 ? 32 : 0) + l];
    const uint8_t ql_nib  = (q_half < 2) ? (ql_byte & 0x0F) : (ql_byte >> 4);
    const uint8_t qh_bits = (blk->qh[32 * ip + l] >> (2 * q_half)) & 0x03;
    const int8_t  q       = (int8_t) (ql_nib | (qh_bits << 4)) - 32;
    const int     is      = 8 * ip + (rem >> 4);
    return __half2float(blk->d) * (float) blk->scales[is] * (float) q;
}

template <ggml_type TYPE>
static __device__ __forceinline__ float rs_read_elem(const void * row_ptr, int col) {
    if constexpr (TYPE == GGML_TYPE_Q8_0)      return rs_read_q8_0(row_ptr, col);
    else if constexpr (TYPE == GGML_TYPE_Q4_0) return rs_read_q4_0(row_ptr, col);
    else if constexpr (TYPE == GGML_TYPE_Q4_K) return rs_read_q4_K(row_ptr, col);
    else if constexpr (TYPE == GGML_TYPE_Q5_K) return rs_read_q5_K(row_ptr, col);
    else if constexpr (TYPE == GGML_TYPE_Q6_K) return rs_read_q6_K(row_ptr, col);
    else if constexpr (TYPE == GGML_TYPE_F16)  return __half2float(((const half *) row_ptr)[col]);
    else if constexpr (TYPE == GGML_TYPE_BF16) return __bfloat162float(((const nv_bfloat16 *) row_ptr)[col]);
    else                                       return ((const float *) row_ptr)[col];
}

// ============================================================================
// One-time GPU repack kernel: 1 warp per (tile_id, k), 4 warps/CTA
// ============================================================================
template <ggml_type TYPE, bool USE_Q6>
static __global__ __launch_bounds__(128, 4) void k_roshift_repack_soa(
        const void * __restrict__ src0_data,
        size_t nb01,
        int M,
        int K,
        void * __restrict__ w_out,
        RoShiftScale4 * __restrict__ s_out,
        float * __restrict__ col_norm_sq) {
    const int tile_id = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int k       = blockIdx.y * 4 + warp_id;
    if (k >= K) return;

    const int sb  = lane >> 3; // 0..3
    const int l   = lane & 7;  // 0..7
    const int row0 = tile_id * RS_TILE_M + sb * RS_QBLK + l * 4;

    float v[4];
    float local_amax = 0.0f;
    float local_sq   = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const char * rptr = (const char *) src0_data + (size_t) (row0 + c) * nb01;
        v[c] = rs_read_elem<TYPE>(rptr, k);
        local_amax = fmaxf(local_amax, fabsf(v[c]));
        local_sq  += v[c] * v[c];
    }

    // Reduce amax across the 8 lanes belonging to sub-block sb
    float amax = local_amax;
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));

    // Reduce squared norm across full warp (all 128 rows of tile_id)
    float wsq = local_sq;
    wsq += __shfl_xor_sync(0xFFFFFFFFu, wsq, 1);
    wsq += __shfl_xor_sync(0xFFFFFFFFu, wsq, 2);
    wsq += __shfl_xor_sync(0xFFFFFFFFu, wsq, 4);
    wsq += __shfl_xor_sync(0xFFFFFFFFu, wsq, 8);
    wsq += __shfl_xor_sync(0xFFFFFFFFu, wsq, 16);
    if (lane == 0) {
        atomicAdd(&col_norm_sq[k], wsq);
    }

    const size_t slot = (size_t) tile_id * K + k;
    if constexpr (!USE_Q6) {
        const float d  = amax / 7.0f;
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        if (l == 0) s_out[slot].d[sb] = __float2half(d);
        int q[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            q[c] = max(0, min(15, __float2int_rn(v[c] * id) + 8));
        }
        auto * dst_w = (RoShiftWeightsQ4_0 *) w_out;
        dst_w[slot].q[lane * 2 + 0] = (uint8_t) (q[0] | (q[1] << 4));
        dst_w[slot].q[lane * 2 + 1] = (uint8_t) (q[2] | (q[3] << 4));
    } else {
        const float d  = amax / 31.0f;
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        if (l == 0) s_out[slot].d[sb] = __float2half(d);
        int q[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            q[c] = max(0, min(63, __float2int_rn(v[c] * id) + 32));
        }
        auto * dst_w = (RoShiftWeightsQ6_0 *) w_out;
        dst_w[slot].ql[lane * 2 + 0] = (uint8_t) ((q[0] & 0xF) | ((q[1] & 0xF) << 4));
        dst_w[slot].ql[lane * 2 + 1] = (uint8_t) ((q[2] & 0xF) | ((q[3] & 0xF) << 4));
        dst_w[slot].qh[lane] = (uint8_t) (
            ((q[0] >> 4) & 0x3) |
            (((q[1] >> 4) & 0x3) << 2) |
            (((q[2] >> 4) & 0x3) << 4) |
            (((q[3] >> 4) & 0x3) << 6));
    }
}

static __global__ void k_roshift_sqrt_norm(
        const float * __restrict__ col_norm_sq,
        __half2     * __restrict__ mc_h2,
        int K) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < K) {
        const float nrm = sqrtf(fmaxf(col_norm_sq[k], 1e-12f));
        mc_h2[k] = __halves2half2(__float2half(0.0f), __float2half(nrm));
    }
}

// Online prefill L1-median calibration (5-iter IRLS Weiszfeld) for Lazy Shift:
// Resistant to heavy-tailed SwiGLU spikes that bias arithmetic mean away from 0!
// Stores quantized FP16 m_med into mc_h2.x so b_lazy = W_down * float(half(m_med)) is exact.
static __global__ void k_roshift_calibrate_median(
        const float * __restrict__ src1,
        size_t stride_tok,
        int K,
        int n_tokens,
        __half2 * __restrict__ mc_h2) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    // Start at 0.0 (SwiGLU resting mode) and run 6 IRLS L1 iterations (0 extra memory)
    float med = 0.0f;
    for (int iter = 0; iter < 6; ++iter) {
        double num = 0.0;
        double den = 0.0;
        for (int t = 0; t < n_tokens; ++t) {
            const float x = src1[(size_t) t * stride_tok + k];
            const double w = 1.0 / (double) fmaxf(fabsf(x - med), 1e-3f);
            num += w * (double) x;
            den += w;
        }
        med = (float) (num / fmax(den, 1e-12));
    }
    const __half hm = __float2half(med);
    mc_h2[k] = __halves2half2(hm, __high2half(mc_h2[k]));
}

// Exact dense b_lazy = W_down * float(mc_h2.x) computed from original src0 weights (once after prefill!)
template <ggml_type TYPE>
static __global__ __launch_bounds__(256, 2) void k_roshift_compute_blazy(
        const void    * __restrict__ src0_data,
        size_t nb01,
        const __half2 * __restrict__ mc_h2,
        float         * __restrict__ b_lazy,
        int M,
        int K) {
    const int row  = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= M) return;
    const char * rptr = (const char *) src0_data + (size_t) row * nb01;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(rs_read_elem<TYPE>(rptr, k), __low2float(mc_h2[k]), acc);
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (lane == 0) b_lazy[row] = acc;
}

// ============================================================================
// Decode Kernels (ZERO host sync — 100% CUDA-Graph capturable!)
// ============================================================================

// Map non-negative float score monotonically into [0..255] via IEEE-754 exponent+mantissa bits
static __device__ __forceinline__ int score_to_bin_u16(uint32_t sc16) {
    const int b = (int) (sc16 >> 4) - 0x380; // ~3e-5 .. ~65536 at 1/8th octave resolution
    return max(0, min(255, b));
}

// Single-CTA register-cached fused preamble (<<<1, 1024>>>):
//   Reads z[K] + packed half2(m_med, col_norm)[K] ONLY ONCE for K <= 16384!
//   (1) Initialize y = residual + b_lazy (when split_k > 1; safe even if y == residual)
//   (2) 256-bin log2 histogram of |z - m_med| * ||W_col|| in shared memory
//   (3) Exact quantile threshold with intra-bin interpolation
//   (4) Warp-ballot compaction from registers into (act_idx, act_val) + *d_nnz
static __global__ void __launch_bounds__(1024, 1) k_roshift_select_1blk(
        const float   * __restrict__ z,
        const __half2 * __restrict__ mc_h2,
        const float   * __restrict__ b_lazy,
        const float   * __restrict__ residual,
        float         * __restrict__ y,
        int K,
        int M,
        int target_prune,
        bool use_shift,
        bool init_y,
        int32_t * __restrict__ act_idx,
        float   * __restrict__ act_val,
        int32_t * __restrict__ d_nnz) {
    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_thr16;
    __shared__ int32_t  sh_nnz;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;

    if (tid < 256) sh_hist[tid] = 0;
    if (tid == 0)  sh_nnz = 0;

    if (init_y) {
        for (int m = tid; m < M; m += 1024) {
            const float r = residual ? residual[m] : 0.0f;
            const float b = use_shift ? b_lazy[m] : 0.0f;
            y[m] = r + b;
        }
    }
    __syncthreads();

    constexpr int MAX_REG = 16; // covers K <= 16384 in registers (single global read!)
    float    v_reg[MAX_REG];
    uint16_t sc16_reg[MAX_REG];

    const bool use_regs = (K <= MAX_REG * 1024);

    // Pass 1: 256-bin shared-memory histogram (and cache v + top16(score) in registers)
    if (use_regs) {
        #pragma unroll
        for (int it = 0; it < MAX_REG; ++it) {
            const int k = tid + it * 1024;
            if (k < K) {
                const float2 mc = __half22float2(mc_h2[k]);
                const float v   = use_shift ? (z[k] - mc.x) : z[k];
                const float sc  = fabsf(v) * mc.y;
                const uint32_t sc16 = __float_as_uint(sc) >> 16;
                v_reg[it]    = v;
                sc16_reg[it] = (uint16_t) sc16;
                atomicAdd(&sh_hist[score_to_bin_u16(sc16)], 1u);
            } else {
                v_reg[it]    = 0.0f;
                sc16_reg[it] = 0u;
            }
        }
    } else {
        for (int k = tid; k < K; k += 1024) {
            const float2 mc = __half22float2(mc_h2[k]);
            const float v   = use_shift ? (z[k] - mc.x) : z[k];
            const float sc  = fabsf(v) * mc.y;
            const uint32_t sc16 = __float_as_uint(sc) >> 16;
            atomicAdd(&sh_hist[score_to_bin_u16(sc16)], 1u);
        }
    }
    __syncthreads();

    // Pass 2: exact quantile threshold in SMEM
    if (tid == 0) {
        uint32_t cum = 0;
        int bin = 0;
        for (; bin < 255; ++bin) {
            if (cum + sh_hist[bin] >= (uint32_t) target_prune) break;
            cum += sh_hist[bin];
        }
        const uint32_t bin_cnt = sh_hist[bin];
        uint32_t frac = 0;
        if (bin_cnt > 0 && (uint32_t) target_prune > cum) {
            const uint64_t rem = (uint64_t) ((uint32_t) target_prune - cum);
            frac = (uint32_t) ((rem << 4) / bin_cnt);
            if (frac >= 16u) frac = 15u;
        }
        uint32_t thr16 = ((uint32_t) (bin + 0x380) << 4) | frac;
        if (bin == 0 && target_prune == 0) thr16 = 0;
        sh_thr16 = thr16;
    }
    __syncthreads();

    // Pass 3: warp-ballot compaction (all 32 lanes participate in every step)
    const uint32_t thr16 = sh_thr16;
    const uint32_t lower_mask = (1u << lane) - 1u;
    if (use_regs) {
        #pragma unroll
        for (int it = 0; it < MAX_REG; ++it) {
            const int k = tid + it * 1024;
            const uint32_t s16 = (uint32_t) sc16_reg[it];
            const bool active = (k < K) && (s16 >= thr16) && (s16 > 0u);
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, active);
            const int warp_cnt = __popc(mask);
            if (warp_cnt > 0) {
                int warp_base = 0;
                if (lane == 0) warp_base = atomicAdd(&sh_nnz, warp_cnt);
                warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
                if (active) {
                    const int pos = warp_base + __popc(mask & lower_mask);
                    act_idx[pos] = k;
                    act_val[pos] = v_reg[it];
                }
            }
        }
    } else {
        const int K_pad = (K + 1023) & ~1023;
        for (int k = tid; k < K_pad; k += 1024) {
            float v = 0.0f;
            bool active = false;
            if (k < K) {
                const float2 mc = __half22float2(mc_h2[k]);
                v = use_shift ? (z[k] - mc.x) : z[k];
                const float sc = fabsf(v) * mc.y;
                const uint32_t s16 = __float_as_uint(sc) >> 16;
                active = (s16 >= thr16) && (s16 > 0u);
            }
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, active);
            const int warp_cnt = __popc(mask);
            if (warp_cnt > 0) {
                int warp_base = 0;
                if (lane == 0) warp_base = atomicAdd(&sh_nnz, warp_cnt);
                warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
                if (active) {
                    const int pos = warp_base + __popc(mask & lower_mask);
                    act_idx[pos] = k;
                    act_val[pos] = v;
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        *d_nnz = sh_nnz;
    }
}

// ============================================================================
// SoA Sparse-Column AXPY Kernels (v2: 4x MLP + __ldcs + fused residual epilogue)
// ============================================================================
static __global__ void __launch_bounds__(128, 6) k_roshift_soa_q4_0(
        const RoShiftWeightsQ4_0 * __restrict__ w_tiles,
        const RoShiftScale4      * __restrict__ s_tiles,
        const float              * __restrict__ b_lazy,
        const float              * __restrict__ residual,
        const int32_t            * __restrict__ act_idx,
        const float              * __restrict__ act_val,
        const int32_t            * __restrict__ d_nnz,
        float                    * __restrict__ y,
        int K,
        bool use_shift) {
    const int tile_id  = blockIdx.x;
    const int split_id = blockIdx.y;
    const int n_splits = gridDim.y;
    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int sb       = lane >> 3;

    const int nnz     = *d_nnz;
    const int chunk   = (nnz + n_splits - 1) / n_splits;
    const int p_begin = split_id * chunk;
    const int p_end   = min(p_begin + chunk, nnz);

    const RoShiftWeightsQ4_0 * w_base = w_tiles + (size_t) tile_id * K;
    const RoShiftScale4      * s_base = s_tiles + (size_t) tile_id * K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    int p = p_begin + warp_id;
    for (; p + 12 < p_end; p += 16) {
        const int k0 = __ldg(act_idx + p);
        const int k1 = __ldg(act_idx + p + 4);
        const int k2 = __ldg(act_idx + p + 8);
        const int k3 = __ldg(act_idx + p + 12);

        const float xv0 = __ldg(act_val + p);
        const float xv1 = __ldg(act_val + p + 4);
        const float xv2 = __ldg(act_val + p + 8);
        const float xv3 = __ldg(act_val + p + 12);

        const uint16_t pk0 = __ldcs(reinterpret_cast<const uint16_t *>(w_base[k0].q) + lane);
        const uint16_t pk1 = __ldcs(reinterpret_cast<const uint16_t *>(w_base[k1].q) + lane);
        const uint16_t pk2 = __ldcs(reinterpret_cast<const uint16_t *>(w_base[k2].q) + lane);
        const uint16_t pk3 = __ldcs(reinterpret_cast<const uint16_t *>(w_base[k3].q) + lane);

        const float sc0 = __half2float(__ldg(&s_base[k0].d[sb])) * xv0;
        const float sc1 = __half2float(__ldg(&s_base[k1].d[sb])) * xv1;
        const float sc2 = __half2float(__ldg(&s_base[k2].d[sb])) * xv2;
        const float sc3 = __half2float(__ldg(&s_base[k3].d[sb])) * xv3;

        auto acc4 = [&](uint16_t pk, float sc) {
            a0 = fmaf((float) ((int) ( pk        & 0xF) - 8), sc, a0);
            a1 = fmaf((float) ((int) ((pk >>  4) & 0xF) - 8), sc, a1);
            a2 = fmaf((float) ((int) ((pk >>  8) & 0xF) - 8), sc, a2);
            a3 = fmaf((float) ((int) ((pk >> 12) & 0xF) - 8), sc, a3);
        };
        acc4(pk0, sc0);
        acc4(pk1, sc1);
        acc4(pk2, sc2);
        acc4(pk3, sc3);
    }
    for (; p < p_end; p += 4) {
        const int k = __ldg(act_idx + p);
        const float xv = __ldg(act_val + p);
        const uint16_t pk = __ldcs(reinterpret_cast<const uint16_t *>(w_base[k].q) + lane);
        const float sc = __half2float(__ldg(&s_base[k].d[sb])) * xv;
        a0 = fmaf((float) ((int) ( pk        & 0xF) - 8), sc, a0);
        a1 = fmaf((float) ((int) ((pk >>  4) & 0xF) - 8), sc, a1);
        a2 = fmaf((float) ((int) ((pk >>  8) & 0xF) - 8), sc, a2);
        a3 = fmaf((float) ((int) ((pk >> 12) & 0xF) - 8), sc, a3);
    }

    __shared__ float smem[4][RS_TILE_M];
    smem[warp_id][lane * 4 + 0] = a0;
    smem[warp_id][lane * 4 + 1] = a1;
    smem[warp_id][lane * 4 + 2] = a2;
    smem[warp_id][lane * 4 + 3] = a3;
    __syncthreads();

    const int out_local  = threadIdx.x;
    const float sum      = smem[0][out_local] + smem[1][out_local] +
                           smem[2][out_local] + smem[3][out_local];
    const int out_global = tile_id * RS_TILE_M + out_local;

    if (n_splits == 1) {
        const float r = residual ? residual[out_global] : 0.0f;
        const float b = use_shift ? b_lazy[out_global] : 0.0f;
        y[out_global] = r + b + sum;
    } else {
        atomicAdd(&y[out_global], sum);
    }
}

static __global__ void __launch_bounds__(128, 6) k_roshift_soa_q6_0(
        const RoShiftWeightsQ6_0 * __restrict__ w_tiles,
        const RoShiftScale4      * __restrict__ s_tiles,
        const float              * __restrict__ b_lazy,
        const float              * __restrict__ residual,
        const int32_t            * __restrict__ act_idx,
        const float              * __restrict__ act_val,
        const int32_t            * __restrict__ d_nnz,
        float                    * __restrict__ y,
        int K,
        bool use_shift) {
    const int tile_id  = blockIdx.x;
    const int split_id = blockIdx.y;
    const int n_splits = gridDim.y;
    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int sb       = lane >> 3;

    const int nnz     = *d_nnz;
    const int chunk   = (nnz + n_splits - 1) / n_splits;
    const int p_begin = split_id * chunk;
    const int p_end   = min(p_begin + chunk, nnz);

    const RoShiftWeightsQ6_0 * w_base = w_tiles + (size_t) tile_id * K;
    const RoShiftScale4      * s_base = s_tiles + (size_t) tile_id * K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    int p = p_begin + warp_id;
    for (; p + 12 < p_end; p += 16) {
        const int k0 = __ldg(act_idx + p);
        const int k1 = __ldg(act_idx + p + 4);
        const int k2 = __ldg(act_idx + p + 8);
        const int k3 = __ldg(act_idx + p + 12);

        const float xv0 = __ldg(act_val + p);
        const float xv1 = __ldg(act_val + p + 4);
        const float xv2 = __ldg(act_val + p + 8);
        const float xv3 = __ldg(act_val + p + 12);

        const uint16_t lo0 = __ldcs(reinterpret_cast<const uint16_t *>(w_base[k0].ql) + lane);
        const uint8_t  hi0 = __ldcs(w_base[k0].qh + lane);
        const uint16_t lo1 = __ldcs(reinterpret_cast<const uint16_t *>(w_base[k1].ql) + lane);
        const uint8_t  hi1 = __ldcs(w_base[k1].qh + lane);
        const uint16_t lo2 = __ldcs(reinterpret_cast<const uint16_t *>(w_base[k2].ql) + lane);
        const uint8_t  hi2 = __ldcs(w_base[k2].qh + lane);
        const uint16_t lo3 = __ldcs(reinterpret_cast<const uint16_t *>(w_base[k3].ql) + lane);
        const uint8_t  hi3 = __ldcs(w_base[k3].qh + lane);

        const float sc0 = __half2float(__ldg(&s_base[k0].d[sb])) * xv0;
        const float sc1 = __half2float(__ldg(&s_base[k1].d[sb])) * xv1;
        const float sc2 = __half2float(__ldg(&s_base[k2].d[sb])) * xv2;
        const float sc3 = __half2float(__ldg(&s_base[k3].d[sb])) * xv3;

        auto acc6 = [&](uint16_t lo4, uint8_t hi2b, float sc) {
            a0 = fmaf((float) (((int) ( lo4        & 0xF) | (((int) ( hi2b       & 0x3)) << 4)) - 32), sc, a0);
            a1 = fmaf((float) (((int) ((lo4 >>  4) & 0xF) | (((int) ((hi2b >> 2) & 0x3)) << 4)) - 32), sc, a1);
            a2 = fmaf((float) (((int) ((lo4 >>  8) & 0xF) | (((int) ((hi2b >> 4) & 0x3)) << 4)) - 32), sc, a2);
            a3 = fmaf((float) (((int) ((lo4 >> 12) & 0xF) | (((int) ((hi2b >> 6) & 0x3)) << 4)) - 32), sc, a3);
        };
        acc6(lo0, hi0, sc0);
        acc6(lo1, hi1, sc1);
        acc6(lo2, hi2, sc2);
        acc6(lo3, hi3, sc3);
    }
    for (; p < p_end; p += 4) {
        const int k = __ldg(act_idx + p);
        const float xv = __ldg(act_val + p);
        const uint16_t lo4 = __ldcs(reinterpret_cast<const uint16_t *>(w_base[k].ql) + lane);
        const uint8_t  hi2 = __ldcs(w_base[k].qh + lane);
        const float sc = __half2float(__ldg(&s_base[k].d[sb])) * xv;
        a0 = fmaf((float) (((int) ( lo4        & 0xF) | (((int) ( hi2       & 0x3)) << 4)) - 32), sc, a0);
        a1 = fmaf((float) (((int) ((lo4 >>  4) & 0xF) | (((int) ((hi2 >> 2) & 0x3)) << 4)) - 32), sc, a1);
        a2 = fmaf((float) (((int) ((lo4 >>  8) & 0xF) | (((int) ((hi2 >> 4) & 0x3)) << 4)) - 32), sc, a2);
        a3 = fmaf((float) (((int) ((lo4 >> 12) & 0xF) | (((int) ((hi2 >> 6) & 0x3)) << 4)) - 32), sc, a3);
    }

    __shared__ float smem[4][RS_TILE_M];
    smem[warp_id][lane * 4 + 0] = a0;
    smem[warp_id][lane * 4 + 1] = a1;
    smem[warp_id][lane * 4 + 2] = a2;
    smem[warp_id][lane * 4 + 3] = a3;
    __syncthreads();

    const int out_local  = threadIdx.x;
    const float sum      = smem[0][out_local] + smem[1][out_local] +
                           smem[2][out_local] + smem[3][out_local];
    const int out_global = tile_id * RS_TILE_M + out_local;

    if (n_splits == 1) {
        const float r = residual ? residual[out_global] : 0.0f;
        const float b = use_shift ? b_lazy[out_global] : 0.0f;
        y[out_global] = r + b + sum;
    } else {
        atomicAdd(&y[out_global], sum);
    }
}

// ============================================================================
// Per-layer GPU cache + shared scratch buffers
// ============================================================================
struct RoShiftLayerEntry {
    int            device     = -1;
    int            M          = 0;
    int            K          = 0;
    ggml_type      src_type   = GGML_TYPE_COUNT;
    bool           use_q6     = false;
    bool           failed     = false;
    bool           calibrated = false;

    void          * d_w        = nullptr;
    RoShiftScale4 * d_s        = nullptr;
    __half2       * d_mc_h2    = nullptr; // packed (m_med, col_norm)
    float         * d_b_lazy   = nullptr;

    void release() {
        if (device >= 0 && (d_w || d_s || d_mc_h2 || d_b_lazy)) cudaSetDevice(device);
        if (d_w)      { cudaFree(d_w);      d_w      = nullptr; }
        if (d_s)      { cudaFree(d_s);      d_s      = nullptr; }
        if (d_mc_h2)  { cudaFree(d_mc_h2);  d_mc_h2  = nullptr; }
        if (d_b_lazy) { cudaFree(d_b_lazy); d_b_lazy = nullptr; }
    }
};

struct RoShiftScratchKey {
    int          device;
    cudaStream_t stream;
    bool operator==(const RoShiftScratchKey & o) const noexcept { return device == o.device && stream == o.stream; }
};
struct RoShiftScratchKeyHash {
    size_t operator()(const RoShiftScratchKey & k) const noexcept {
        return std::hash<const void *>{}((const void *) k.stream) ^ ((size_t) k.device << 7);
    }
};

struct RoShiftScratch {
    int       device    = -1;
    int       max_K     = 0;
    int32_t  * d_nnz    = nullptr;
    int32_t  * d_idx    = nullptr;
    float    * d_val    = nullptr;

    bool ensure(int dev, cudaStream_t stream, int K) {
        if (d_idx && device == dev && K <= max_K) return true;
        if (d_idx) { cudaStreamSynchronize(stream); }
        release();
        device = dev;
        max_K  = K;
        if (cudaMalloc(&d_nnz, sizeof(int32_t)) != cudaSuccess) return false;
        if (cudaMalloc(&d_idx, (size_t) K * sizeof(int32_t)) != cudaSuccess) return false;
        if (cudaMalloc(&d_val, (size_t) K * sizeof(float)) != cudaSuccess) return false;
        return true;
    }

    void release() {
        if (device >= 0 && (d_nnz || d_idx || d_val)) cudaSetDevice(device);
        if (d_nnz) { cudaFree(d_nnz); d_nnz = nullptr; }
        if (d_idx) { cudaFree(d_idx); d_idx = nullptr; }
        if (d_val) { cudaFree(d_val); d_val = nullptr; }
        max_K = 0;
        device = -1;
    }
};

struct RoShiftKey {
    const void * data;
    int          device;
    bool operator==(const RoShiftKey & o) const { return data == o.data && device == o.device; }
};
struct RoShiftKeyHash {
    size_t operator()(const RoShiftKey & k) const {
        return std::hash<const void *>{}(k.data) ^ (std::hash<int>{}(k.device) << 1);
    }
};

static std::mutex g_rs_mutex;
static std::atomic<bool> g_rs_has_entries{false};
static std::unordered_map<RoShiftKey, std::unique_ptr<RoShiftLayerEntry>, RoShiftKeyHash> g_rs_cache;
static std::unordered_map<RoShiftScratchKey, std::unique_ptr<RoShiftScratch>, RoShiftScratchKeyHash> g_rs_scratches;
static std::atomic<bool> g_rs_logged_decode{false};

static RoShiftScratch & get_rs_scratch_locked(int dev, cudaStream_t stream) {
    const RoShiftScratchKey sk{ dev, stream };
    auto it = g_rs_scratches.find(sk);
    if (it != g_rs_scratches.end()) return *it->second;
    auto sc = std::make_unique<RoShiftScratch>();
    sc->device = dev;
    RoShiftScratch & ref = *sc;
    g_rs_scratches.emplace(sk, std::move(sc));
    return ref;
}

static bool decide_use_q6(ggml_type t, RoShiftFmt fmt) {
    if (fmt == RS_FMT_Q4_0) return false;
    if (fmt == RS_FMT_Q6_0) return true;
    // AUTO: match original precision so Q6_K/Q8_0/Q5_K layers stay Q6_0 and Q4_K/Q4_0 stay Q4_0
    return (t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q5_K ||
            t == GGML_TYPE_F16  || t == GGML_TYPE_BF16 || t == GGML_TYPE_F32);
}

template <bool USE_Q6>
static void dispatch_repack(
        ggml_type type, const void * src0_data, size_t nb01, int M, int K,
        void * d_w, RoShiftScale4 * d_s, float * d_col_norm, cudaStream_t stream) {
    dim3 grid(M / RS_TILE_M, (K + 3) / 4);
    switch (type) {
        case GGML_TYPE_Q4_0: k_roshift_repack_soa<GGML_TYPE_Q4_0, USE_Q6><<<grid, 128, 0, stream>>>(src0_data, nb01, M, K, d_w, d_s, d_col_norm); break;
        case GGML_TYPE_Q4_K: k_roshift_repack_soa<GGML_TYPE_Q4_K, USE_Q6><<<grid, 128, 0, stream>>>(src0_data, nb01, M, K, d_w, d_s, d_col_norm); break;
        case GGML_TYPE_Q5_K: k_roshift_repack_soa<GGML_TYPE_Q5_K, USE_Q6><<<grid, 128, 0, stream>>>(src0_data, nb01, M, K, d_w, d_s, d_col_norm); break;
        case GGML_TYPE_Q6_K: k_roshift_repack_soa<GGML_TYPE_Q6_K, USE_Q6><<<grid, 128, 0, stream>>>(src0_data, nb01, M, K, d_w, d_s, d_col_norm); break;
        case GGML_TYPE_Q8_0: k_roshift_repack_soa<GGML_TYPE_Q8_0, USE_Q6><<<grid, 128, 0, stream>>>(src0_data, nb01, M, K, d_w, d_s, d_col_norm); break;
        case GGML_TYPE_F16:  k_roshift_repack_soa<GGML_TYPE_F16,  USE_Q6><<<grid, 128, 0, stream>>>(src0_data, nb01, M, K, d_w, d_s, d_col_norm); break;
        case GGML_TYPE_BF16: k_roshift_repack_soa<GGML_TYPE_BF16, USE_Q6><<<grid, 128, 0, stream>>>(src0_data, nb01, M, K, d_w, d_s, d_col_norm); break;
        case GGML_TYPE_F32:  k_roshift_repack_soa<GGML_TYPE_F32,  USE_Q6><<<grid, 128, 0, stream>>>(src0_data, nb01, M, K, d_w, d_s, d_col_norm); break;
        default: break;
    }
}

static void dispatch_compute_blazy(
        ggml_type type, const void * src0_data, size_t nb01,
        const __half2 * d_mc_h2, float * d_b_lazy, int M, int K, cudaStream_t stream) {
    dim3 grid((M + 7) / 8);
    switch (type) {
        case GGML_TYPE_Q4_0: k_roshift_compute_blazy<GGML_TYPE_Q4_0><<<grid, 256, 0, stream>>>(src0_data, nb01, d_mc_h2, d_b_lazy, M, K); break;
        case GGML_TYPE_Q4_K: k_roshift_compute_blazy<GGML_TYPE_Q4_K><<<grid, 256, 0, stream>>>(src0_data, nb01, d_mc_h2, d_b_lazy, M, K); break;
        case GGML_TYPE_Q5_K: k_roshift_compute_blazy<GGML_TYPE_Q5_K><<<grid, 256, 0, stream>>>(src0_data, nb01, d_mc_h2, d_b_lazy, M, K); break;
        case GGML_TYPE_Q6_K: k_roshift_compute_blazy<GGML_TYPE_Q6_K><<<grid, 256, 0, stream>>>(src0_data, nb01, d_mc_h2, d_b_lazy, M, K); break;
        case GGML_TYPE_Q8_0: k_roshift_compute_blazy<GGML_TYPE_Q8_0><<<grid, 256, 0, stream>>>(src0_data, nb01, d_mc_h2, d_b_lazy, M, K); break;
        case GGML_TYPE_F16:  k_roshift_compute_blazy<GGML_TYPE_F16> <<<grid, 256, 0, stream>>>(src0_data, nb01, d_mc_h2, d_b_lazy, M, K); break;
        case GGML_TYPE_BF16: k_roshift_compute_blazy<GGML_TYPE_BF16><<<grid, 256, 0, stream>>>(src0_data, nb01, d_mc_h2, d_b_lazy, M, K); break;
        case GGML_TYPE_F32:  k_roshift_compute_blazy<GGML_TYPE_F32> <<<grid, 256, 0, stream>>>(src0_data, nb01, d_mc_h2, d_b_lazy, M, K); break;
        default: break;
    }
}

static RoShiftLayerEntry * get_or_build_entry_locked(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const RoShiftConfig & cfg,
        RoShiftScratch & rs_sc,
        bool is_decode_first) {
    const RoShiftKey key{src0->data, ctx.device};
    auto it = g_rs_cache.find(key);
    if (it != g_rs_cache.end()) {
        return it->second->failed ? nullptr : it->second.get();
    }

    // If a layer (such as the final layer when llama.cpp slices prefill to n_outputs=1)
    // reaches decode without ever seeing an 8+ token prefill while Lazy Shift is enabled,
    // leave it dense so we preserve final-layer precision AND allow CUDA Graph capture!
    if (is_decode_first && cfg.use_shift) {
        auto entry = std::make_unique<RoShiftLayerEntry>();
        entry->device = ctx.device;
        entry->failed = true;
        if (cfg.verbose) {
            std::fprintf(stderr, "[roshift-down] keep %s dense (no multi-token prefill for Lazy Shift calibration)\n",
                    src0->name);
        }
        g_rs_cache.emplace(key, std::move(entry));
        return nullptr;
    }

    auto entry = std::make_unique<RoShiftLayerEntry>();
    entry->device   = ctx.device;
    entry->M        = (int) src0->ne[1];
    entry->K        = (int) src0->ne[0];
    entry->src_type = src0->type;
    entry->use_q6   = decide_use_q6(src0->type, cfg.fmt);

    const size_t n_slots = (size_t) (entry->M / RS_TILE_M) * entry->K;
    const size_t w_bytes = n_slots * (entry->use_q6 ? sizeof(RoShiftWeightsQ6_0) : sizeof(RoShiftWeightsQ4_0));
    const size_t s_bytes = n_slots * sizeof(RoShiftScale4);
    const size_t aux_bytes = (size_t) entry->K * sizeof(__half2) + (size_t) entry->M * sizeof(float);
    const size_t total_need = w_bytes + s_bytes + aux_bytes;

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < total_need + cfg.vram_reserve) {
        if (cfg.verbose) {
            std::fprintf(stderr, "[roshift-down] skip %s: need %.1f MiB, free %.1f MiB (reserve %.0f MiB)\n",
                    src0->name, total_need / 1048576.0, free_b / 1048576.0, cfg.vram_reserve / 1048576.0);
        }
        entry->failed = true;
        g_rs_cache.emplace(key, std::move(entry));
        return nullptr;
    }

    cudaStream_t stream = ctx.stream();
    if (cudaMalloc(&entry->d_w, w_bytes) != cudaSuccess ||
        cudaMalloc(&entry->d_s, s_bytes) != cudaSuccess ||
        cudaMalloc(&entry->d_mc_h2,  (size_t) entry->K * sizeof(__half2)) != cudaSuccess ||
        cudaMalloc(&entry->d_b_lazy, (size_t) entry->M * sizeof(float)) != cudaSuccess ||
        !rs_sc.ensure(ctx.device, stream, entry->K)) {
        entry->release();
        entry->failed = true;
        g_rs_cache.emplace(key, std::move(entry));
        return nullptr;
    }

    // Reuse per-(device,stream) rs_sc.d_val as temporary col_norm_sq accumulator during one-time repack
    CUDA_CHECK(cudaMemsetAsync(rs_sc.d_val, 0, (size_t) entry->K * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(entry->d_b_lazy,    0, (size_t) entry->M * sizeof(float), stream));

    if (entry->use_q6) {
        dispatch_repack<true>(src0->type, src0->data, src0->nb[1], entry->M, entry->K,
                              entry->d_w, entry->d_s, rs_sc.d_val, stream);
    } else {
        dispatch_repack<false>(src0->type, src0->data, src0->nb[1], entry->M, entry->K,
                               entry->d_w, entry->d_s, rs_sc.d_val, stream);
    }
    k_roshift_sqrt_norm<<<(entry->K + 255) / 256, 256, 0, stream>>>(rs_sc.d_val, entry->d_mc_h2, entry->K);

    if (!cfg.use_shift) {
        entry->calibrated = true;
    }

    if (cfg.verbose) {
        std::fprintf(stderr, "[roshift-down] packed %s (%s -> SoA %s, [%d x %d], %.1f MiB, s=%.0f%%)\n",
                src0->name, ggml_type_name(src0->type), entry->use_q6 ? "Q6_0" : "Q4_0",
                entry->M, entry->K, total_need / 1048576.0, cfg.sparsity * 100.0f);
    }

    auto * ptr = entry.get();
    g_rs_cache.emplace(key, std::move(entry));
    g_rs_has_entries.store(true, std::memory_order_release);
    return ptr;
}

} // namespace

void ggml_cuda_roshift_down_evict_range(int device, const void * base, size_t size) {
    if (!g_rs_has_entries.load(std::memory_order_acquire) || !base || size == 0) {
        return;
    }
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;
    std::lock_guard<std::mutex> lock(g_rs_mutex);
    bool will_remove = false;
    for (const auto & kv : g_rs_cache) {
        const uintptr_t p = (uintptr_t) kv.first.data;
        if (kv.first.device == device && p >= lo && p < hi) { will_remove = true; break; }
    }
    if (!will_remove) return;
    cudaSetDevice(device);
    cudaDeviceSynchronize(); // drain in-flight kernels before cudaFree!
    bool dev_has_remaining = false;
    for (auto it = g_rs_cache.begin(); it != g_rs_cache.end(); ) {
        const uintptr_t p = (uintptr_t) it->first.data;
        if (it->first.device == device && p >= lo && p < hi) {
            if (it->second) it->second->release();
            it = g_rs_cache.erase(it);
        } else {
            if (it->first.device == device) dev_has_remaining = true;
            ++it;
        }
    }
    if (!dev_has_remaining) {
        for (auto it = g_rs_scratches.begin(); it != g_rs_scratches.end(); ) {
            if (it->first.device == device) {
                if (it->second) it->second->release();
                it = g_rs_scratches.erase(it);
            } else {
                ++it;
            }
        }
    }
    if (g_rs_cache.empty()) {
        g_rs_has_entries.store(false, std::memory_order_release);
    }
}

bool ggml_cuda_roshift_down_needs_graph_bypass(const ggml_tensor * node) {
    const auto & cfg = get_roshift_config();
    if (!cfg.enabled || !node || node->op != GGML_OP_MUL_MAT) return false;
    const ggml_tensor * src0 = node->src[0];
    if (!roshift_tensor_qualifies(src0, cfg)) return false;

    // Only bypass CUDA graph capture until this layer is built & calibrated;
    // once built, decode is 100% CUDA-graph capturable with zero host sync!
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(g_rs_mutex);
    auto it = g_rs_cache.find(RoShiftKey{src0->data, dev});
    if (it == g_rs_cache.end()) return true;
    if (it->second->failed) return false;
    return cfg.use_shift && !it->second->calibrated;
}

bool ggml_cuda_roshift_down_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        const ggml_tensor * residual) {
    const auto & cfg = get_roshift_config();
    if (!cfg.enabled) return false;
    if (!src1 || !dst || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (residual && (residual->type != GGML_TYPE_F32 || !ggml_is_contiguous(residual) ||
                     !ggml_are_same_shape(residual, dst))) {
        return false;
    }
    if (!roshift_tensor_qualifies(src0, cfg)) return false;

    const int64_t n_tokens = src1->ne[1];
    cudaStream_t stream = ctx.stream();
    // Hold ONE lock scope across entry lookup, per-(device, stream) scratch ensure, and kernel launch
    std::lock_guard<std::mutex> lock(g_rs_mutex);
    RoShiftScratch & rs_sc = get_rs_scratch_locked(ctx.device, stream);
    RoShiftLayerEntry * entry = get_or_build_entry_locked(ctx, src0, cfg, rs_sc, n_tokens == 1);
    if (!entry) return false;
    if (!rs_sc.ensure(ctx.device, stream, entry->K)) return false;

    // Prefill path: run online Lazy Shift calibration once, then fall through to dense GEMM
    if (n_tokens > 1) {
        if (cfg.use_shift && !entry->calibrated && n_tokens >= 8) {
            const size_t stride_tok = src1->nb[1] / sizeof(float);
            k_roshift_calibrate_median<<<(entry->K + 255) / 256, 256, 0, stream>>>(
                    (const float *) src1->data, stride_tok, entry->K, (int) n_tokens, entry->d_mc_h2);
            dispatch_compute_blazy(src0->type, src0->data, src0->nb[1],
                                   entry->d_mc_h2, entry->d_b_lazy, entry->M, entry->K, stream);
            entry->calibrated = true;
            if (cfg.verbose) {
                std::fprintf(stderr, "[roshift-down] calibrated Lazy Shift for %s on %lld prefill tokens\n",
                        src0->name, (long long) n_tokens);
            }
        }
        return false;
    }

    // Decode path (n_tokens == 1): 2 kernels total, ZERO host sync, 100% CUDA-graph safe!
    const bool use_shift = cfg.use_shift && entry->calibrated;
    const int K = entry->K;
    const int M = entry->M;
    const int split_k = cfg.split_k;
    const int target_prune = (int) (cfg.sparsity * (float) K);

    const float * z_ptr   = (const float *) src1->data;
    const float * res_ptr = residual ? (const float *) residual->data : nullptr;
    float       * y_ptr   = (float *) dst->data;

    if (cfg.verbose && !g_rs_logged_decode.exchange(true)) {
        std::fprintf(stderr, "[roshift-down] FIRST DECODE ACTIVE on %s (SoA %s, fused_add=%d, shift=%d, split_k=%d, prune=%d/%d)\n",
                src0->name, entry->use_q6 ? "Q6_0" : "Q4_0", res_ptr != nullptr ? 1 : 0,
                use_shift ? 1 : 0, split_k, target_prune, K);
    }

    // 1. Single-CTA register-cached fused init_y + histogram + quantile threshold + warp-ballot compact
    k_roshift_select_1blk<<<1, 1024, 0, stream>>>(
            z_ptr, entry->d_mc_h2, entry->d_b_lazy, res_ptr, y_ptr,
            K, M, target_prune, use_shift, split_k > 1,
            rs_sc.d_idx, rs_sc.d_val, rs_sc.d_nnz);

    // 2. Sector-aligned SoA 4x-MLP sparse-column AXPY GEMV (with fused residual epilogue)
    dim3 grid_g(M / RS_TILE_M, split_k);
    if (entry->use_q6) {
        k_roshift_soa_q6_0<<<grid_g, 128, 0, stream>>>(
                (const RoShiftWeightsQ6_0 *) entry->d_w, entry->d_s, entry->d_b_lazy, res_ptr,
                rs_sc.d_idx, rs_sc.d_val, rs_sc.d_nnz, y_ptr, K, use_shift);
    } else {
        k_roshift_soa_q4_0<<<grid_g, 128, 0, stream>>>(
                (const RoShiftWeightsQ4_0 *) entry->d_w, entry->d_s, entry->d_b_lazy, res_ptr,
                rs_sc.d_idx, rs_sc.d_val, rs_sc.d_nnz, y_ptr, K, use_shift);
    }
    return true;
}
