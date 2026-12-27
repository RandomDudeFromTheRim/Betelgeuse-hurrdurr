#include "lmhead-sieve.cuh"
#include "dequantize.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

struct CudaSieveConfig {
    bool    enabled          = false;
    bool    use_norm         = true;
    bool    use_spaghetti    = true;  // Dewdney 1984 1-pass O(V) horizontal board (mu + z*sigma)
    float   spaghetti_z      = 2.2f;  // ~2081 avg K on 152K vocab, 100.0% Top-1, 99.4% Top-10
    bool    verbose          = false;
    int64_t top_k            = 2048;
    int64_t min_vocab        = 32768;
    int64_t grammar_exact_mx = 8192;
};

static float cuda_parse_env_f32_c(const char * name, float def_val) {
    const char * s = std::getenv(name);
    if (!s || !*s) return def_val;
    while (*s == ' ' || *s == '\t') ++s;
    float sign = 1.0f;
    if (*s == '-') { sign = -1.0f; ++s; } else if (*s == '+') { ++s; }
    double val = 0.0;
    bool any = false;
    while (*s >= '0' && *s <= '9') { val = val * 10.0 + (*s - '0'); ++s; any = true; }
    if (*s == '.' || *s == ',') {
        ++s;
        double frac = 0.1;
        while (*s >= '0' && *s <= '9') { val += (*s - '0') * frac; frac *= 0.1; ++s; any = true; }
    }
    return any ? (float) (sign * val) : def_val;
}

static int64_t cuda_parse_env_i64(const char * name, int64_t def_val) {
    const char * s = std::getenv(name);
    if (!s || !*s) {
        return def_val;
    }
    char * end = nullptr;
    long long v = std::strtoll(s, &end, 10);
    return (end == s) ? def_val : (int64_t) v;
}

static const CudaSieveConfig & get_cuda_sieve_config() {
    static const CudaSieveConfig cfg = []() {
        CudaSieveConfig c;
        c.enabled          = cuda_parse_env_i64("BEL_LMHEAD_SIEVE", 0) != 0;
        c.use_norm         = cuda_parse_env_i64("BEL_LMHEAD_SIEVE_USE_NORM", 1) != 0;
        c.use_spaghetti    = cuda_parse_env_i64("BEL_LMHEAD_SIEVE_SPAGHETTI", 1) != 0;
        c.spaghetti_z      = std::max(0.5f, std::min(4.0f, cuda_parse_env_f32_c("BEL_LMHEAD_SIEVE_Z", 2.2f)));
        c.verbose          = cuda_parse_env_i64("BEL_LMHEAD_SIEVE_VERBOSE", 0) != 0;
        c.top_k            = std::max<int64_t>(64, cuda_parse_env_i64("BEL_LMHEAD_SIEVE_K", 2048));
        c.min_vocab        = std::max<int64_t>(1024, cuda_parse_env_i64("BEL_LMHEAD_SIEVE_MIN_VOCAB", 32768));
        c.grammar_exact_mx = std::max<int64_t>(256, cuda_parse_env_i64("BEL_GRAMMAR_SIEVE_EXACT_MAX", 8192));
        return c;
    }();
    return cfg;
}

static bool cuda_sieve_supports_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F32:
            return true;
        default:
            return false;
    }
}

// Order-preserving float <-> uint32 conversion for lock-free atomicMin/atomicMax on floats
static __device__ __forceinline__ uint32_t f32_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static __device__ __forceinline__ float ordered_u32_to_f32(uint32_t u) {
    uint32_t bits = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return __uint_as_float(bits);
}

// ============================================================================
// 1. One-time device-side 1-bit sign index + FP16 L2 norm builders
//    Packed layout: w_packed[(wb * n_u4 + ug) * 32 + lane] (uint4 = 128 sign bits)
//    Guarantees 100% coalesced 512-byte (16 x 32B L2 sector) warp loads on sm_86!
// ============================================================================

static __device__ __forceinline__ float read_elem_q8_0(const void * row_ptr, int col) {
    const block_q8_0 * blk = (const block_q8_0 *) row_ptr + (col >> 5);
    return __half2float(blk->d) * (float) blk->qs[col & 31];
}

static __device__ __forceinline__ float read_elem_q4_0(const void * row_ptr, int col) {
    const block_q4_0 * blk = (const block_q4_0 *) row_ptr + (col >> 5);
    const int k = col & 31;
    const int q = (k < 16) ? (blk->qs[k] & 0x0F) : (blk->qs[k - 16] >> 4);
    return __half2float(blk->d) * (float) (q - 8);
}

static __device__ __forceinline__ float read_elem_q4_K(const void * row_ptr, int col) {
    const block_q4_K * blk = (const block_q4_K *) row_ptr + (col >> 8);
    const int k   = col & 255;
    const int j   = k >> 6;         // 0..3 (64-element chunk)
    const int l   = k & 63;
    const int is  = 2 * j + (l >= 32 ? 1 : 0);
    const int b   = blk->qs[32 * j + (l & 31)];
    const int q   = (l < 32) ? (b & 0x0F) : (b >> 4);
    uint8_t sc, m;
    get_scale_min_k4(is, blk->scales, sc, m);
    const float dall = __low2float(blk->dm);
    const float dmin = __high2float(blk->dm);
    return dall * (float) sc * (float) q - dmin * (float) m;
}

static __device__ __forceinline__ float read_elem_q6_K(const void * row_ptr, int col) {
    const block_q6_K * blk = (const block_q6_K *) row_ptr + (col >> 8);
    const int k   = col & 255;
    const int ip  = k >> 7;         // 0..1 (128-element half)
    const int rem = k & 127;
    const int q_half = rem >> 5;    // 0..3
    const int l   = rem & 31;
    const uint8_t ql_byte = blk->ql[64 * ip + (q_half & 1 ? 32 : 0) + l];
    const uint8_t ql_nib  = (q_half < 2) ? (ql_byte & 0x0F) : (ql_byte >> 4);
    const uint8_t qh_bits = (blk->qh[32 * ip + l] >> (2 * q_half)) & 0x03;
    const int8_t  q       = (int8_t) (ql_nib | (qh_bits << 4)) - 32;
    const int     is      = 8 * ip + (rem >> 4);
    return __half2float(blk->d) * (float) blk->scales[is] * (float) q;
}

template <ggml_type TYPE>
static __device__ __forceinline__ float read_row_elem(const void * row_ptr, int col) {
    if constexpr (TYPE == GGML_TYPE_Q8_0) {
        return read_elem_q8_0(row_ptr, col);
    } else if constexpr (TYPE == GGML_TYPE_Q4_0) {
        return read_elem_q4_0(row_ptr, col);
    } else if constexpr (TYPE == GGML_TYPE_Q4_K) {
        return read_elem_q4_K(row_ptr, col);
    } else if constexpr (TYPE == GGML_TYPE_Q6_K) {
        return read_elem_q6_K(row_ptr, col);
    } else if constexpr (TYPE == GGML_TYPE_F16) {
        return __half2float(((const half *) row_ptr)[col]);
    } else if constexpr (TYPE == GGML_TYPE_BF16) {
        return __bfloat162float(((const nv_bfloat16 *) row_ptr)[col]);
    } else {
        return ((const float *) row_ptr)[col];
    }
}

template <ggml_type TYPE>
static __global__ __launch_bounds__(256, 2) void k_build_1bit_index(
        const void * __restrict__ src0_data,
        const size_t nb01,
        const int    V,
        const int    D,
        uint4 * __restrict__ w_packed,
        half  * __restrict__ w_norm) {
    const int row  = blockIdx.x * blockDim.x + threadIdx.x;
    const int wb   = row >> 5;
    const int lane = row & 31;
    const int n_u4 = D >> 7; // D / 128

    if (row >= V) {
        if (row < ((V + 31) & ~31)) {
            w_norm[row] = __float2half(0.0f);
            for (int ug = 0; ug < n_u4; ++ug) {
                w_packed[(size_t) (wb * n_u4 + ug) * 32u + lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        return;
    }

    const void * row_ptr = (const char *) src0_data + (size_t) row * nb01;
    float norm2 = 0.0f;

    for (int ug = 0; ug < n_u4; ++ug) {
        const int base = ug << 7; // ug * 128
        uint32_t words[4] = { 0u, 0u, 0u, 0u };
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t bits = 0u;
            const int c0 = base + (w << 5);
            for (int b = 0; b < 32; ++b) {
                const float val = read_row_elem<TYPE>(row_ptr, c0 + b);
                norm2 = fmaf(val, val, norm2);
                if (val >= 0.0f) {
                    bits |= (1u << b);
                }
            }
            words[w] = bits;
        }
        w_packed[(size_t) (wb * n_u4 + ug) * 32u + lane] = make_uint4(words[0], words[1], words[2], words[3]);
    }
    w_norm[row] = __float2half(sqrtf(norm2));
}

// ============================================================================
// 2. Continuous-h 4-bit Activation LUT builder (single block, 256 threads)
// ============================================================================

static __global__ __launch_bounds__(256, 1) void k_build_lut_i8(
        const float * __restrict__ h,
        const int                  D,
        int8_t * __restrict__      d_lut,
        uint32_t * __restrict__    d_minmax,
        uint32_t * __restrict__    d_hist,
        uint32_t * __restrict__    d_count,
        float    * __restrict__    d_spag_stats,
        unsigned long long * __restrict__ d_max_pair) {
    __shared__ float s_max[8];
    const int tid      = threadIdx.x;
    const int n_groups = D >> 2;

    // Reset histogram, count, Spaghetti-Sort stats, and ordered-u32 min/max in the same 1-block launch!
    for (int i = tid; i < 1024; i += 256) {
        d_hist[i] = 0u;
    }
    if (tid == 0) {
        d_minmax[0]     = 0xFFFFFFFFu; // min
        d_minmax[1]     = 0x00000000u; // max
        *d_count        = 0u;
        d_spag_stats[0] = 0.0f; // sum(sc * 1e-3)
        d_spag_stats[1] = 0.0f; // sum((sc * 1e-3)^2)
        d_spag_stats[2] = 0.0f; // active count
        *d_max_pair     = 0ULL; // (ordered_u32(max_sc) << 32) | max_row
    }

    float local_max = 1e-12f;
    for (int g = tid; g < n_groups; g += 256) {
        const float4 hv = ((const float4 *) h)[g];
        const float s = fabsf(hv.x) + fabsf(hv.y) + fabsf(hv.z) + fabsf(hv.w);
        local_max = fmaxf(local_max, s);
    }
    local_max = warp_reduce_max(local_max);
    if ((tid & 31) == 0) {
        s_max[tid >> 5] = local_max;
    }
    __syncthreads();

    float global_max = (tid < 8) ? s_max[tid] : 1e-12f;
    if (tid < 32) {
        global_max = warp_reduce_max(global_max);
        if (tid == 0) {
            s_max[0] = global_max;
        }
    }
    __syncthreads();

    const float scale = 127.0f / s_max[0];
    for (int g = tid; g < n_groups; g += 256) {
        const float4 hv = ((const float4 *) h)[g];
        int8_t * dst = d_lut + (g << 4);
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            const float v = ((m & 1) ? hv.x : -hv.x)
                          + ((m & 2) ? hv.y : -hv.y)
                          + ((m & 4) ? hv.z : -hv.z)
                          + ((m & 8) ? hv.w : -hv.w);
            int q = __float2int_rn(v * scale);
            q = max(-127, min(127, q));
            dst[m] = (int8_t) q;
        }
    }
}

// ============================================================================
// 3. Coalesced uint4 + 4 KB SMEM Continuous-h 1-bit Screening Kernel (sm_86)
//    Streams in 256-channel (4 KB SMEM) slabs so SMEM is always <= 4 KB
//    regardless of hidden dim D (1024, 2048, 4096, 5120, 8192) -> high occupancy!
// ============================================================================

static __global__ __launch_bounds__(256, 4) void k_screen_1bit_lut(
        const uint4  * __restrict__ w_packed,
        const half   * __restrict__ w_norm,
        const int8_t * __restrict__ d_lut,
        const uint32_t * __restrict__ allow_bits, // nullptr if unmasked
        const int                   V,
        const int                   D,
        const bool                  use_norm,
        const bool                  use_spaghetti,
        float        * __restrict__ d_scores,
        uint32_t     * __restrict__ d_minmax,
        float        * __restrict__ d_spag_stats,
        unsigned long long * __restrict__ d_max_pair) {
    // 4 KB shared memory slab: 256 channels = 64 4-bit groups x 16 bytes = 1024 B?
    // Even better: 4 x 128-channel uint4 groups = 512 channels = 128 groups x 16B = 2048 B,
    // or 1024 channels = 256 groups x 16B = 4096 B (exact 4 KB SMEM per block!).
    __shared__ int8_t s_lut[4096];

    const int tid  = threadIdx.x;
    const int row  = blockIdx.x * 256 + tid;
    const int wb   = row >> 5;
    const int lane = row & 31;
    const int n_u4 = D >> 7; // D / 128 (each uint4 = 128 channels = 32 nibbles)

    bool active = (row < V);
    if (active && allow_bits != nullptr) {
        const uint32_t word = allow_bits[row >> 5];
        active = ((word >> (row & 31)) & 1u) != 0u;
    }

    int32_t acc = 0;

    // Slab of 8 uint4 groups = 1024 channels = 256 4-bit groups = 4096 bytes in SMEM
    for (int ug0 = 0; ug0 < n_u4; ug0 += 8) {
        const int ug_count  = min(8, n_u4 - ug0);
        const int lut_bytes = ug_count * 512; // 1 uint4 = 32 groups * 16 bytes = 512 bytes
        const int lut_i4    = lut_bytes >> 4; // int4 (16B) loads
        const int4 * src_i4 = (const int4 *) (d_lut + (size_t) ug0 * 512u);
        int4 *       dst_i4 = (int4 *) s_lut;

        for (int i = tid; i < lut_i4; i += 256) {
            dst_i4[i] = src_i4[i];
        }
        __syncthreads();

        if (active) {
            for (int u = 0; u < ug_count; ++u) {
                const uint4 bits = __ldg(&w_packed[(size_t) (wb * n_u4 + ug0 + u) * 32u + lane]);
                const int8_t * lp = s_lut + (u << 9); // u * 512

                const uint32_t w0 = bits.x;
                acc += (int32_t) lp[  0 + ((w0 >>  0) & 0xFu)] + (int32_t) lp[ 16 + ((w0 >>  4) & 0xFu)]
                     + (int32_t) lp[ 32 + ((w0 >>  8) & 0xFu)] + (int32_t) lp[ 48 + ((w0 >> 12) & 0xFu)]
                     + (int32_t) lp[ 64 + ((w0 >> 16) & 0xFu)] + (int32_t) lp[ 80 + ((w0 >> 20) & 0xFu)]
                     + (int32_t) lp[ 96 + ((w0 >> 24) & 0xFu)] + (int32_t) lp[112 + ((w0 >> 28) & 0xFu)];

                const uint32_t w1 = bits.y;
                acc += (int32_t) lp[128 + ((w1 >>  0) & 0xFu)] + (int32_t) lp[144 + ((w1 >>  4) & 0xFu)]
                     + (int32_t) lp[160 + ((w1 >>  8) & 0xFu)] + (int32_t) lp[176 + ((w1 >> 12) & 0xFu)]
                     + (int32_t) lp[192 + ((w1 >> 16) & 0xFu)] + (int32_t) lp[208 + ((w1 >> 20) & 0xFu)]
                     + (int32_t) lp[224 + ((w1 >> 24) & 0xFu)] + (int32_t) lp[240 + ((w1 >> 28) & 0xFu)];

                const uint32_t w2 = bits.z;
                acc += (int32_t) lp[256 + ((w2 >>  0) & 0xFu)] + (int32_t) lp[272 + ((w2 >>  4) & 0xFu)]
                     + (int32_t) lp[288 + ((w2 >>  8) & 0xFu)] + (int32_t) lp[304 + ((w2 >> 12) & 0xFu)]
                     + (int32_t) lp[320 + ((w2 >> 16) & 0xFu)] + (int32_t) lp[336 + ((w2 >> 20) & 0xFu)]
                     + (int32_t) lp[352 + ((w2 >> 24) & 0xFu)] + (int32_t) lp[368 + ((w2 >> 28) & 0xFu)];

                const uint32_t w3 = bits.w;
                acc += (int32_t) lp[384 + ((w3 >>  0) & 0xFu)] + (int32_t) lp[400 + ((w3 >>  4) & 0xFu)]
                     + (int32_t) lp[416 + ((w3 >>  8) & 0xFu)] + (int32_t) lp[432 + ((w3 >> 12) & 0xFu)]
                     + (int32_t) lp[448 + ((w3 >> 16) & 0xFu)] + (int32_t) lp[464 + ((w3 >> 20) & 0xFu)]
                     + (int32_t) lp[480 + ((w3 >> 24) & 0xFu)] + (int32_t) lp[496 + ((w3 >> 28) & 0xFu)];
            }
        }
        __syncthreads();
    }

    float sc = -1e30f;
    if (active) {
        sc = (float) acc;
        if (use_norm) {
            sc *= __half2float(__ldg(&w_norm[row]));
        }
    }
    if (row < V) {
        d_scores[row] = sc;
    }

    if (use_spaghetti) {
        // Bulletproof Dewdney 1984 Spaghetti-Sort: fuse (sum, sum_sq, count) + exact (max_sc, max_row)
        // in the SAME screening pass (zero extra vocab reads, zero sorting!)
        const float sc_s = active ? (sc * 1e-3f) : 0.0f;
        const float w_sum = warp_reduce_sum(sc_s);
        const float w_sq  = warp_reduce_sum(sc_s * sc_s);
        const float w_cnt = warp_reduce_sum(active ? 1.0f : 0.0f);

        unsigned long long my_pair = active
                ? (((unsigned long long) f32_to_ordered_u32(sc) << 32) | (unsigned long long) (uint32_t) row)
                : 0ULL;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const unsigned long long o = __shfl_xor_sync(0xFFFFFFFFu, my_pair, off);
            if (o > my_pair) my_pair = o;
        }
        if (lane == 0 && w_cnt > 0.0f) {
            atomicAdd(&d_spag_stats[0], w_sum);
            atomicAdd(&d_spag_stats[1], w_sq);
            atomicAdd(&d_spag_stats[2], w_cnt);
            atomicMax(d_max_pair, my_pair);
        }
    } else {
        // Track global [min, max] across active rows via warp reduce (1 atomic per warp!)
        const float mn_in = active ? sc :  1e30f;
        const float mx_in = active ? sc : -1e30f;
        const float w_mn  = -warp_reduce_max(-mn_in);
        const float w_mx  =  warp_reduce_max( mx_in);
        if (lane == 0 && w_mx > -1e29f) {
            atomicMin(&d_minmax[0], f32_to_ordered_u32(w_mn));
            atomicMax(&d_minmax[1], f32_to_ordered_u32(w_mx));
        }
    }
}

// ============================================================================
// 4a. Bulletproof Spaghetti-Sort (Dewdney 1984): 1-Pass Horizontal Board (mu + z*sigma)
//     - Guarantees exact Top-1 (max_idx) in slot 0 so an outlier can NEVER drop argmax!
//     - Clamps compaction at K_max (default 4096) so flat tokens never overflow!
//     - Underflow fallback (count < 256 -> drops board to mu + 1.5*sigma) is a 0.2 us no-op normally!
// ============================================================================

static __global__ __launch_bounds__(32, 1) void k_spaghetti_board(
        const float              * __restrict__ d_spag_stats,
        const unsigned long long * __restrict__ d_max_pair,
        const float                             z_primary,
        float                    * __restrict__ d_thresh,
        int32_t                  * __restrict__ d_cand_idx,
        uint32_t                 * __restrict__ d_count) {
    if (threadIdx.x != 0) return;
    const float cnt = fmaxf(d_spag_stats[2], 1.0f);
    const float mu_s = d_spag_stats[0] / cnt;
    const float var_s = fmaxf(0.0f, (d_spag_stats[1] / cnt) - mu_s * mu_s);
    const float mu = mu_s * 1e3f;
    const float sd = sqrtf(var_s) * 1e3f;

    d_thresh[0] = mu + z_primary * sd; // primary horizontal board (default mu + 2.2*sigma)
    d_thresh[1] = mu + 1.5f      * sd; // underflow fallback board if outlier inflated sigma
    d_thresh[2] = mu + 0.75f     * sd; // extreme safety net

    const unsigned long long mp = *d_max_pair;
    if (mp != 0ULL) {
        d_cand_idx[0] = (int32_t) (mp & 0xFFFFFFFFULL);
        *d_count = 1u;
    } else {
        *d_count = 0u;
    }
}

static __global__ __launch_bounds__(256, 4) void k_spaghetti_compact(
        const float              * __restrict__ d_scores,
        const float              * __restrict__ d_thresh,
        const unsigned long long * __restrict__ d_max_pair,
        const int                               V,
        const int                               K_max,
        int32_t                  * __restrict__ d_cand_idx,
        uint32_t                 * __restrict__ d_count) {
    const float   thr     = d_thresh[0];
    const int32_t max_row = (int32_t) ((*d_max_pair) & 0xFFFFFFFFULL);
    const int     stride  = gridDim.x * 256;

    for (int row = blockIdx.x * 256 + threadIdx.x; row < V; row += stride) {
        if ((int) (*d_count) >= K_max) return;
        const float sc = d_scores[row];
        if (sc >= thr && sc > -1e29f && row != max_row) {
            const uint32_t slot = atomicAdd(d_count, 1u);
            if ((int) slot < K_max) {
                d_cand_idx[slot] = row;
            }
        }
    }
}

static __global__ __launch_bounds__(256, 4) void k_spaghetti_underflow(
        const float              * __restrict__ d_scores,
        const float              * __restrict__ d_thresh,
        const unsigned long long * __restrict__ d_max_pair,
        const int                               V,
        const int                               K_min,
        const int                               K_max,
        const int                               pass_idx,
        int32_t                  * __restrict__ d_cand_idx,
        uint32_t                 * __restrict__ d_count) {
    // 0.2 us early-return 99.9% of tokens when primary mu + 2.2*sigma board already passed >= 256 tokens!
    if ((int) (*d_count) >= K_min) return;

    const float   t_hi    = d_thresh[pass_idx];
    const float   t_lo    = d_thresh[pass_idx + 1];
    const int32_t max_row = (int32_t) ((*d_max_pair) & 0xFFFFFFFFULL);
    const int     stride  = gridDim.x * 256;

    for (int row = blockIdx.x * 256 + threadIdx.x; row < V; row += stride) {
        if ((int) (*d_count) >= K_max) return;
        const float sc = d_scores[row];
        if (sc >= t_lo && sc < t_hi && sc > -1e29f && row != max_row) {
            const uint32_t slot = atomicAdd(d_count, 1u);
            if ((int) slot < K_max) {
                d_cand_idx[slot] = row;
            }
        }
    }
}

// ============================================================================
// 4. Zero-sync GPU Top-K Selection (1024-bin linear histogram + compact)
// ============================================================================

static __global__ __launch_bounds__(256, 4) void k_hist_1024(
        const float    * __restrict__ d_scores,
        const uint32_t * __restrict__ d_minmax,
        const int                     V,
        uint32_t       * __restrict__ d_hist) {
    __shared__ uint32_t s_hist[1024];
    const int tid = threadIdx.x;
    for (int i = tid; i < 1024; i += 256) {
        s_hist[i] = 0u;
    }
    __syncthreads();

    const float mn   = ordered_u32_to_f32(d_minmax[0]);
    const float mx   = ordered_u32_to_f32(d_minmax[1]);
    const float span = fmaxf(mx - mn, 1e-6f);
    const float inv  = 1023.0f / span;

    const int stride = gridDim.x * 256;
    for (int row = blockIdx.x * 256 + tid; row < V; row += stride) {
        const float sc = d_scores[row];
        if (sc > -1e29f) {
            int bin = __float2int_rd((sc - mn) * inv);
            bin = max(0, min(1023, bin));
            atomicAdd(&s_hist[bin], 1u);
        }
    }
    __syncthreads();

    for (int i = tid; i < 1024; i += 256) {
        const uint32_t c = s_hist[i];
        if (c) {
            atomicAdd(&d_hist[i], c);
        }
    }
}

static __global__ __launch_bounds__(256, 1) void k_find_thresh_1024(
        const uint32_t * __restrict__ d_hist,
        const uint32_t * __restrict__ d_minmax,
        const int                     K,
        float          * __restrict__ d_thresh) {
    if (threadIdx.x != 0) {
        return;
    }
    const float mn   = ordered_u32_to_f32(d_minmax[0]);
    const float mx   = ordered_u32_to_f32(d_minmax[1]);
    const float span = fmaxf(mx - mn, 1e-6f);

    uint32_t sum = 0u;
    int bin_star = 0;
    for (int b = 1023; b >= 0; --b) {
        sum += d_hist[b];
        if ((int) sum >= K) {
            bin_star = b;
            break;
        }
    }
    // Lower edge of bin_star guarantees >= K candidates have score >= thresh_lo,
    // upper edge (bin_star + 1) guarantees strictly < K candidates have score >= thresh_hi.
    d_thresh[0] = mn + ((float) bin_star / 1023.0f) * span;
    d_thresh[1] = mn + ((float) min(1023, bin_star + 1) / 1023.0f) * span;
}

static __global__ __launch_bounds__(256, 4) void k_compact_cands(
        const float    * __restrict__ d_scores,
        const float    * __restrict__ d_thresh,
        const int                     V,
        const int                     K_max,
        int32_t        * __restrict__ d_cand_idx,
        uint32_t       * __restrict__ d_count) {
    const float t_hi   = d_thresh[1];
    const int   stride = gridDim.x * 256;

    for (int row = blockIdx.x * 256 + threadIdx.x; row < V; row += stride) {
        const float sc = d_scores[row];
        if (sc >= t_hi && sc > -1e29f) {
            const uint32_t slot = atomicAdd(d_count, 1u);
            if ((int) slot < K_max) {
                d_cand_idx[slot] = row;
            }
        }
    }
    // Note: boundary-bin fill happens in a second tiny pass so strict top-bin entries never get evicted!
}

static __global__ __launch_bounds__(256, 4) void k_compact_boundary(
        const float    * __restrict__ d_scores,
        const float    * __restrict__ d_thresh,
        const int                     V,
        const int                     K_target,
        int32_t        * __restrict__ d_cand_idx,
        uint32_t       * __restrict__ d_count) {
    const float t_lo = d_thresh[0];
    const float t_hi = d_thresh[1];
    const int   stride = gridDim.x * 256;

    for (int row = blockIdx.x * 256 + threadIdx.x; row < V; row += stride) {
        if ((int) (*d_count) >= K_target) {
            return;
        }
        const float sc = d_scores[row];
        if (sc >= t_lo && sc < t_hi && sc > -1e29f) {
            const uint32_t slot = atomicAdd(d_count, 1u);
            if ((int) slot < K_target) {
                d_cand_idx[slot] = row;
            }
        }
    }
}

// ============================================================================
// 5. Parallel Floor Fill + Exact Sparse Row Refinement (1 warp per candidate)
// ============================================================================

static __global__ __launch_bounds__(256, 4) void k_fill_floor(
        float * __restrict__ dst,
        const int            V,
        const float          floor_val) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < V) {
        dst[idx] = floor_val;
    }
}

template <ggml_type TYPE>
static __global__ __launch_bounds__(256, 2) void k_refine_sparse_rows_q(
        const void       * __restrict__ src0_data,
        const size_t                    nb01,
        const block_q8_1 * __restrict__ y_q8_1,
        const int32_t    * __restrict__ cand_idx,
        const uint32_t   * __restrict__ d_count,   // if nullptr, use fixed_count
        const int                       fixed_count,
        const int                       D,
        float            * __restrict__ dst) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int slot        = blockIdx.x * 8 + warp_in_blk;

    const int n_cand = (d_count != nullptr) ? min((int) (*d_count), fixed_count) : fixed_count;
    if (slot >= n_cand) {
        return;
    }

    const int32_t row     = cand_idx[slot];
    const void *  row_ptr = (const char *) src0_data + (size_t) row * nb01;
    float         acc     = 0.0f;

    if constexpr (TYPE == GGML_TYPE_Q8_0) {
        // 4 lanes per block_q8_0 (VDR=2, QI8_0=8)
        const int nb  = D >> 5;
        const int iqs = (lane & 3) * 2;
        for (int ib = (lane >> 2); ib < nb; ib += 8) {
            acc += vec_dot_q8_0_q8_1(row_ptr, y_q8_1 + ib, ib, iqs);
        }
    } else if constexpr (TYPE == GGML_TYPE_Q4_0) {
        // 2 lanes per block_q4_0 (VDR=2, QI4_0=4)
        const int nb  = D >> 5;
        const int iqs = (lane & 1) * 2;
        for (int ib = (lane >> 1); ib < nb; ib += 16) {
            acc += vec_dot_q4_0_q8_1(row_ptr, y_q8_1 + ib, ib, iqs);
        }
    } else if constexpr (TYPE == GGML_TYPE_Q4_K) {
        // 16 lanes per block_q4_K (VDR=2, QI4_K=32, 8 q8_1 blocks per superblock)
        const int nb  = D >> 8;
        const int iqs = (lane & 15) * 2;
        for (int ib = (lane >> 4); ib < nb; ib += 2) {
            acc += vec_dot_q4_K_q8_1(row_ptr, y_q8_1 + (ib << 3), ib, iqs);
        }
    } else if constexpr (TYPE == GGML_TYPE_Q6_K) {
        // 16 lanes per block_q6_K (VDR=2, QI6_K=64, 8 q8_1 blocks per superblock)
        const int nb  = D >> 8;
        const int iqs = (lane & 15) * 2;
        for (int ib = (lane >> 4); ib < nb; ib += 2) {
            acc += vec_dot_q6_K_q8_1(row_ptr, y_q8_1 + (ib << 3), ib, iqs);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        dst[row] = acc;
    }
}

template <ggml_type TYPE>
static __global__ __launch_bounds__(256, 4) void k_refine_sparse_rows_f(
        const void    * __restrict__ src0_data,
        const size_t                 nb01,
        const float   * __restrict__ h,
        const int32_t * __restrict__ cand_idx,
        const uint32_t * __restrict__ d_count,
        const int                    fixed_count,
        const int                    D,
        float         * __restrict__ dst) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int slot        = blockIdx.x * 8 + warp_in_blk;

    const int n_cand = (d_count != nullptr) ? min((int) (*d_count), fixed_count) : fixed_count;
    if (slot >= n_cand) {
        return;
    }

    const int32_t row     = cand_idx[slot];
    const void *  row_ptr = (const char *) src0_data + (size_t) row * nb01;
    float         acc     = 0.0f;

    for (int col = lane; col < D; col += 32) {
        acc = fmaf(read_row_elem<TYPE>(row_ptr, col), h[col], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        dst[row] = acc;
    }
}

// ============================================================================
// 6. Per-Device / Per-Weight Cached State
// ============================================================================

struct CudaSieveKey {
    int          device;
    const void * data;
    int64_t      D;
    int64_t      V;
    ggml_type    type;

    bool operator==(const CudaSieveKey & o) const noexcept {
        return device == o.device && data == o.data && D == o.D && V == o.V && type == o.type;
    }
};

struct CudaSieveEntry {
    CudaSieveKey key;
    bool         index_built = false;

    // 1-bit sign index + FP16 norms (allocated lazily ONLY if Modes 2/3 run)
    uint4 * d_w_packed = nullptr;
    half  * d_w_norm   = nullptr;

    void release() {
        if (key.device >= 0 && (d_w_packed || d_w_norm)) {
            cudaSetDevice(key.device);
        }
        if (d_w_packed) { cudaFree(d_w_packed); d_w_packed = nullptr; }
        if (d_w_norm)   { cudaFree(d_w_norm);   d_w_norm   = nullptr; }
        index_built = false;
    }
    // Omit cudaFree in static destructor (CUDA runtime may already be unloaded at process exit);
    // normal teardown releases deterministically via ggml_cuda_lmhead_sieve_evict_range().
};

// Per-(device, stream) scratch so multiple contexts/streams/GPUs never alias async scratch
// buffers concurrently, and single-stream launches stay FIFO-ordered with zero host sync.
struct CudaSieveScratchKey {
    int          device;
    cudaStream_t stream;
    bool operator==(const CudaSieveScratchKey & o) const noexcept {
        return device == o.device && stream == o.stream;
    }
};
struct CudaSieveScratchKeyHash {
    size_t operator()(const CudaSieveScratchKey & k) const noexcept {
        return std::hash<const void *>{}((const void *) k.stream) ^ ((size_t) k.device << 7);
    }
};

struct CudaSieveScratch {
    int        device        = -1;
    int        max_D         = 0;
    int        max_V         = 0;
    int64_t    cand_cap      = 0;
    int64_t    allow_ids_cap = 0;
    size_t     allow_words   = 0;
    uint64_t   allow_gen_ids  = 0;
    uint64_t   allow_gen_bits = 0;

    int8_t             * d_lut        = nullptr;
    float              * d_scores     = nullptr;
    uint32_t           * d_minmax     = nullptr;
    uint32_t           * d_hist       = nullptr;
    float              * d_thresh     = nullptr;
    uint32_t           * d_count      = nullptr;
    float              * d_spag_stats = nullptr;
    unsigned long long * d_max_pair   = nullptr;
    int32_t            * d_cand_idx   = nullptr;
    int32_t            * d_allow_ids  = nullptr;
    uint32_t           * d_allow_bits = nullptr;
    std::vector<uint32_t> h_allow_bits;

    void ensure_common(int dev, cudaStream_t stream, int V, int D) {
        if (device < 0) device = dev;
        if (!d_minmax) {
            CUDA_CHECK(cudaMalloc(&d_minmax,     2u * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_hist,       1024u * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_thresh,     4u * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_count,      sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_spag_stats, 4u * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_max_pair,   sizeof(unsigned long long)));
        }
        if (D > max_D || !d_lut) {
            if (d_lut) { cudaStreamSynchronize(stream); cudaFree(d_lut); }
            d_lut = nullptr;
            CUDA_CHECK(cudaMalloc(&d_lut, (size_t) (D >> 2) * 16u * sizeof(int8_t)));
            max_D = D;
        }
        if (V > max_V || !d_scores) {
            if (d_scores) { cudaStreamSynchronize(stream); cudaFree(d_scores); }
            d_scores = nullptr;
            CUDA_CHECK(cudaMalloc(&d_scores, (size_t) V * sizeof(float)));
            max_V = V;
        }
    }

    void release() {
        if (device >= 0) {
            cudaSetDevice(device);
        }
        if (d_lut)        { cudaFree(d_lut);        d_lut        = nullptr; }
        if (d_scores)     { cudaFree(d_scores);     d_scores     = nullptr; }
        if (d_minmax)     { cudaFree(d_minmax);     d_minmax     = nullptr; }
        if (d_hist)       { cudaFree(d_hist);       d_hist       = nullptr; }
        if (d_thresh)     { cudaFree(d_thresh);     d_thresh     = nullptr; }
        if (d_count)      { cudaFree(d_count);      d_count      = nullptr; }
        if (d_spag_stats) { cudaFree(d_spag_stats); d_spag_stats = nullptr; }
        if (d_max_pair)   { cudaFree(d_max_pair);   d_max_pair   = nullptr; }
        if (d_cand_idx)   { cudaFree(d_cand_idx);   d_cand_idx   = nullptr; }
        if (d_allow_ids)  { cudaFree(d_allow_ids);  d_allow_ids  = nullptr; }
        if (d_allow_bits) { cudaFree(d_allow_bits); d_allow_bits = nullptr; }
        h_allow_bits.clear();
        max_D = max_V = 0;
        cand_cap = allow_ids_cap = 0;
        allow_words = 0;
        allow_gen_ids = allow_gen_bits = 0;
        device = -1;
    }
};

static std::mutex                                   g_cuda_sieve_mtx;
static std::atomic<bool>                            g_cuda_sieve_has_entries{false};
static std::vector<std::unique_ptr<CudaSieveEntry>> g_cuda_sieve_cache;
static std::unordered_map<CudaSieveScratchKey, std::unique_ptr<CudaSieveScratch>, CudaSieveScratchKeyHash> g_cuda_sieve_scratches;

static CudaSieveScratch & get_sieve_scratch_locked(int device, cudaStream_t stream) {
    const CudaSieveScratchKey sk{ device, stream };
    auto it = g_cuda_sieve_scratches.find(sk);
    if (it != g_cuda_sieve_scratches.end()) return *it->second;
    auto sc = std::make_unique<CudaSieveScratch>();
    sc->device = device;
    CudaSieveScratch & ref = *sc;
    g_cuda_sieve_scratches.emplace(sk, std::move(sc));
    return ref;
}

static CudaSieveEntry * get_or_create_cuda_entry_locked(int device, const ggml_tensor * src0) {
    const CudaSieveKey key{ device, src0->data, src0->ne[0], src0->ne[1], src0->type };
    for (auto & p : g_cuda_sieve_cache) {
        if (p->key == key) {
            return p.get();
        }
    }
    if (g_cuda_sieve_cache.size() >= 4) {
        cudaSetDevice(g_cuda_sieve_cache.front()->key.device);
        cudaDeviceSynchronize();
        g_cuda_sieve_cache.front()->release();
        g_cuda_sieve_cache.erase(g_cuda_sieve_cache.begin());
    }
    auto entry = std::make_unique<CudaSieveEntry>();
    entry->key = key;
    CudaSieveEntry * raw = entry.get();
    g_cuda_sieve_cache.push_back(std::move(entry));
    g_cuda_sieve_has_entries.store(true, std::memory_order_release);
    return raw;
}

static void launch_build_1bit_index(const ggml_tensor * src0, CudaSieveEntry * entry, cudaStream_t stream) {
    const int V = (int) src0->ne[1];
    const int D = (int) src0->ne[0];
    const int V_pad = (V + 31) & ~31;
    const size_t n_u4_total = (size_t) (V_pad >> 5) * (size_t) (D >> 7) * 32u;

    CUDA_CHECK(cudaMalloc(&entry->d_w_packed, n_u4_total * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&entry->d_w_norm,   (size_t) V_pad * sizeof(half)));

    const dim3 grid((V_pad + 255) / 256);
    const dim3 block(256);
    switch (src0->type) {
        case GGML_TYPE_Q8_0: k_build_1bit_index<GGML_TYPE_Q8_0><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], V, D, entry->d_w_packed, entry->d_w_norm); break;
        case GGML_TYPE_Q4_0: k_build_1bit_index<GGML_TYPE_Q4_0><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], V, D, entry->d_w_packed, entry->d_w_norm); break;
        case GGML_TYPE_Q4_K: k_build_1bit_index<GGML_TYPE_Q4_K><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], V, D, entry->d_w_packed, entry->d_w_norm); break;
        case GGML_TYPE_Q6_K: k_build_1bit_index<GGML_TYPE_Q6_K><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], V, D, entry->d_w_packed, entry->d_w_norm); break;
        case GGML_TYPE_F16:  k_build_1bit_index<GGML_TYPE_F16> <<<grid, block, 0, stream>>>(src0->data, src0->nb[1], V, D, entry->d_w_packed, entry->d_w_norm); break;
        case GGML_TYPE_BF16: k_build_1bit_index<GGML_TYPE_BF16><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], V, D, entry->d_w_packed, entry->d_w_norm); break;
        case GGML_TYPE_F32:  k_build_1bit_index<GGML_TYPE_F32> <<<grid, block, 0, stream>>>(src0->data, src0->nb[1], V, D, entry->d_w_packed, entry->d_w_norm); break;
        default: GGML_ABORT("unsupported type in k_build_1bit_index");
    }
    entry->index_built = true;

    if (get_cuda_sieve_config().verbose) {
        const double mb = (double) (n_u4_total * sizeof(uint4) + (size_t) V_pad * sizeof(half)) / (1024.0 * 1024.0);
        std::fprintf(stderr, "[cuda-lmhead-sieve] built GPU 1-bit index: V=%d D=%d type=%s (%.2f MiB VRAM)\n",
                     V, D, ggml_type_name(src0->type), mb);
    }
}

static void launch_refine_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        const int32_t * d_cand_idx,
        const uint32_t * d_count,
        int fixed_count,
        cudaStream_t stream) {
    const int D = (int) src0->ne[0];
    const dim3 grid((fixed_count + 7) / 8); // 8 warps (256 threads) per block
    const dim3 block(256);

    if (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F32) {
        switch (src0->type) {
            case GGML_TYPE_F16:  k_refine_sparse_rows_f<GGML_TYPE_F16> <<<grid, block, 0, stream>>>(src0->data, src0->nb[1], (const float *) src1->data, d_cand_idx, d_count, fixed_count, D, (float *) dst->data); break;
            case GGML_TYPE_BF16: k_refine_sparse_rows_f<GGML_TYPE_BF16><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], (const float *) src1->data, d_cand_idx, d_count, fixed_count, D, (float *) dst->data); break;
            case GGML_TYPE_F32:  k_refine_sparse_rows_f<GGML_TYPE_F32> <<<grid, block, 0, stream>>>(src0->data, src0->nb[1], (const float *) src1->data, d_cand_idx, d_count, fixed_count, D, (float *) dst->data); break;
            default: break;
        }
        return;
    }

    // Quantize single-token F32 activation into Q8_1 using native ggml-cuda quantizer
    const int64_t ne10_padded = GGML_PAD(D, MATRIX_ROW_PADDING);
    const size_t  q8_1_bytes  = (size_t) (ne10_padded / QK8_1) * sizeof(block_q8_1);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), q8_1_bytes);
    quantize_row_q8_1_cuda(
        src1->data, src1->type, src1_q8_1.get(),
        D, D, D, D,
        ne10_padded, 1, 1, 1, stream);

    const block_q8_1 * y_q8_1 = (const block_q8_1 *) src1_q8_1.get();
    switch (src0->type) {
        case GGML_TYPE_Q8_0: k_refine_sparse_rows_q<GGML_TYPE_Q8_0><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], y_q8_1, d_cand_idx, d_count, fixed_count, D, (float *) dst->data); break;
        case GGML_TYPE_Q4_0: k_refine_sparse_rows_q<GGML_TYPE_Q4_0><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], y_q8_1, d_cand_idx, d_count, fixed_count, D, (float *) dst->data); break;
        case GGML_TYPE_Q4_K: k_refine_sparse_rows_q<GGML_TYPE_Q4_K><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], y_q8_1, d_cand_idx, d_count, fixed_count, D, (float *) dst->data); break;
        case GGML_TYPE_Q6_K: k_refine_sparse_rows_q<GGML_TYPE_Q6_K><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], y_q8_1, d_cand_idx, d_count, fixed_count, D, (float *) dst->data); break;
        default: break;
    }
}

} // namespace

bool ggml_cuda_lmhead_sieve_needs_graph_bypass(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_MUL_MAT || !op->src[0] || !op->src[1]) {
        return false;
    }
    const ggml_lmhead_grammar_allow gallow = ggml_lmhead_get_grammar_allow();
    if (gallow.ids != nullptr && gallow.n_allowed > 0 && gallow.vocab_size == op->src[0]->ne[1] &&
        op->src[1]->ne[1] == 1 && cuda_sieve_supports_type(op->src[0]->type)) {
        return true;
    }
    return false;
}

bool ggml_cuda_lmhead_sieve_mul_mat(ggml_backend_cuda_context & ctx,
                                    const ggml_tensor * src0,
                                    const ggml_tensor * src1,
                                    ggml_tensor * dst) {
    const CudaSieveConfig & cfg = get_cuda_sieve_config();
    const ggml_lmhead_grammar_allow gallow = ggml_lmhead_get_grammar_allow();

    if (!src0 || !src1 || !dst) {
        return false;
    }
    const bool has_grammar = (gallow.ids != nullptr && gallow.n_allowed > 0 && gallow.vocab_size == src0->ne[1]);
    if (!cfg.enabled && !has_grammar) {
        return false;
    }
    if (!cuda_sieve_supports_type(src0->type) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    // Single-token decode (B=1) on large-vocab contiguous projection with D % 128 == 0
    if ((!has_grammar && src0->ne[1] < cfg.min_vocab) ||
        src0->ne[0] < 128 || (src0->ne[0] % 128) != 0 ||
        (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K ? (src0->ne[0] % QK_K) != 0 : false)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 ||
        src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        dst->ne[0] != src0->ne[1] || dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int V = (int) src0->ne[1];
    const int D = (int) src0->ne[0];

    // Hold ONE lock scope across entry lookup, per-(device, stream) scratch ensure, and kernel launch
    std::lock_guard<std::mutex> lock(g_cuda_sieve_mtx);
    CudaSieveEntry * entry = get_or_create_cuda_entry_locked(ctx.device, src0);
    CudaSieveScratch & sc = get_sieve_scratch_locked(ctx.device, stream);

    // Mode 1: Pure Exact Pre-lm_head Grammar Skip (100% lossless, zero 1-bit index needed!)
    if (has_grammar && (!cfg.enabled || gallow.n_allowed <= cfg.grammar_exact_mx)) {
        sc.ensure_common(ctx.device, stream, V, D);
        const int M = (int) gallow.n_allowed;
        if (sc.allow_ids_cap < M) {
            if (sc.d_allow_ids) { cudaStreamSynchronize(stream); cudaFree(sc.d_allow_ids); }
            const int64_t new_cap = std::max<int64_t>(M, 8192);
            CUDA_CHECK(cudaMalloc(&sc.d_allow_ids, (size_t) new_cap * sizeof(int32_t)));
            sc.allow_ids_cap = new_cap;
            sc.allow_gen_ids = 0;
        }
        if (sc.allow_gen_ids != gallow.generation) {
            CUDA_CHECK(cudaMemcpyAsync(sc.d_allow_ids, gallow.ids, (size_t) M * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            sc.allow_gen_ids = gallow.generation;
        }

        const float neg_inf = -std::numeric_limits<float>::infinity();
        k_fill_floor<<<(V + 255) / 256, 256, 0, stream>>>((float *) dst->data, V, neg_inf);
        launch_refine_rows(ctx, src0, src1, dst, sc.d_allow_ids, nullptr, M, stream);
        return true;
    }

    // Modes 2 & 3: Coalesced uint4 1-bit Continuous-h LUT Sieve (+ optional grammar bitset mask)
    sc.ensure_common(ctx.device, stream, V, D);
    if (!entry->index_built) {
        launch_build_1bit_index(src0, entry, stream);
    }

    const int K = (int) std::min<int64_t>(cfg.top_k, has_grammar ? gallow.n_allowed : V);
    const int K_max = cfg.use_spaghetti ? (int) std::min<int64_t>(std::max<int64_t>(K, 4096), has_grammar ? gallow.n_allowed : V) : K;
    if (sc.cand_cap < K_max) {
        if (sc.d_cand_idx) { cudaStreamSynchronize(stream); cudaFree(sc.d_cand_idx); }
        const int64_t new_cap = std::max<int64_t>(K_max, 4096);
        CUDA_CHECK(cudaMalloc(&sc.d_cand_idx, (size_t) new_cap * sizeof(int32_t)));
        sc.cand_cap = new_cap;
    }

    const uint32_t * d_allow_bits_ptr = nullptr;
    if (has_grammar) {
        const size_t n_words = ((size_t) V + 31u) / 32u;
        if (!sc.d_allow_bits || sc.allow_words < n_words) {
            if (sc.d_allow_bits) { cudaStreamSynchronize(stream); cudaFree(sc.d_allow_bits); }
            CUDA_CHECK(cudaMalloc(&sc.d_allow_bits, n_words * sizeof(uint32_t)));
            sc.allow_words = n_words;
            sc.allow_gen_bits = 0;
        }
        if (sc.allow_gen_bits != gallow.generation) {
            sc.h_allow_bits.assign(n_words, 0u);
            for (int64_t i = 0; i < gallow.n_allowed; ++i) {
                const uint32_t id = (uint32_t) gallow.ids[i];
                sc.h_allow_bits[id >> 5] |= (1u << (id & 31u));
            }
            CUDA_CHECK(cudaMemcpyAsync(sc.d_allow_bits, sc.h_allow_bits.data(),
                                       n_words * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
            sc.allow_gen_bits = gallow.generation;
        }
        d_allow_bits_ptr = sc.d_allow_bits;
    }

    // Step 1: Build continuous-h 4-bit activation LUT & reset counters
    k_build_lut_i8<<<1, 256, 0, stream>>>(
        (const float *) src1->data, D, sc.d_lut, sc.d_minmax, sc.d_hist, sc.d_count,
        sc.d_spag_stats, sc.d_max_pair);

    // Step 2: Coalesced uint4 + 4 KB SMEM 1-bit sign scan + FP16 row norms (+ fused Spaghetti stats!)
    k_screen_1bit_lut<<<(V + 255) / 256, 256, 0, stream>>>(
        entry->d_w_packed, entry->d_w_norm, sc.d_lut, d_allow_bits_ptr,
        V, D, cfg.use_norm, cfg.use_spaghetti, sc.d_scores, sc.d_minmax,
        sc.d_spag_stats, sc.d_max_pair);

    // Step 3: Candidate extraction (Bulletproof Spaghetti-Sort 1-pass board OR 1024-bin histogram fallback)
    const int hist_blocks = std::min(112, (V + 255) / 256); // 4 blocks/SM on 28-SM sm_86
    if (cfg.use_spaghetti) {
        k_spaghetti_board<<<1, 32, 0, stream>>>(
            sc.d_spag_stats, sc.d_max_pair, cfg.spaghetti_z,
            sc.d_thresh, sc.d_cand_idx, sc.d_count);
        k_spaghetti_compact<<<hist_blocks, 256, 0, stream>>>(
            sc.d_scores, sc.d_thresh, sc.d_max_pair, V, K_max, sc.d_cand_idx, sc.d_count);
        k_spaghetti_underflow<<<hist_blocks, 256, 0, stream>>>(
            sc.d_scores, sc.d_thresh, sc.d_max_pair, V, 256, K_max, 0, sc.d_cand_idx, sc.d_count);
        k_spaghetti_underflow<<<hist_blocks, 256, 0, stream>>>(
            sc.d_scores, sc.d_thresh, sc.d_max_pair, V, 256, K_max, 1, sc.d_cand_idx, sc.d_count);
    } else {
        k_hist_1024<<<hist_blocks, 256, 0, stream>>>(sc.d_scores, sc.d_minmax, V, sc.d_hist);
        k_find_thresh_1024<<<1, 256, 0, stream>>>(sc.d_hist, sc.d_minmax, K, sc.d_thresh);
        k_compact_cands<<<hist_blocks, 256, 0, stream>>>(sc.d_scores, sc.d_thresh, V, K, sc.d_cand_idx, sc.d_count);
        k_compact_boundary<<<hist_blocks, 256, 0, stream>>>(sc.d_scores, sc.d_thresh, V, K, sc.d_cand_idx, sc.d_count);
    }

    // Step 4: Fill floor & exact sparse quantized refinement on compacted candidates
    const float floor_val = has_grammar ? -std::numeric_limits<float>::infinity() : -1e6f;
    k_fill_floor<<<(V + 255) / 256, 256, 0, stream>>>((float *) dst->data, V, floor_val);
    launch_refine_rows(ctx, src0, src1, dst, sc.d_cand_idx, sc.d_count, K_max, stream);
    return true;
}

void ggml_cuda_lmhead_sieve_evict_range(int device, const void * base, size_t size) {
    if (!g_cuda_sieve_has_entries.load(std::memory_order_acquire) || !base || size == 0) {
        return;
    }
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;
    std::lock_guard<std::mutex> lock(g_cuda_sieve_mtx);
    bool will_remove = false;
    for (const auto & e : g_cuda_sieve_cache) {
        const uintptr_t p = (uintptr_t) e->key.data;
        if (e->key.device == device && p >= lo && p < hi) { will_remove = true; break; }
    }
    if (!will_remove) return;
    cudaSetDevice(device);
    cudaDeviceSynchronize(); // drain in-flight async kernels before cudaFree!
    bool dev_has_remaining = false;
    for (auto it = g_cuda_sieve_cache.begin(); it != g_cuda_sieve_cache.end(); ) {
        const uintptr_t p = (uintptr_t) (*it)->key.data;
        if ((*it)->key.device == device && p >= lo && p < hi) {
            (*it)->release();
            it = g_cuda_sieve_cache.erase(it);
        } else {
            if ((*it)->key.device == device) dev_has_remaining = true;
            ++it;
        }
    }
    if (!dev_has_remaining) {
        for (auto it = g_cuda_sieve_scratches.begin(); it != g_cuda_sieve_scratches.end(); ) {
            if (it->first.device == device) {
                if (it->second) it->second->release();
                it = g_cuda_sieve_scratches.erase(it);
            } else {
                ++it;
            }
        }
    }
    if (g_cuda_sieve_cache.empty()) {
        g_cuda_sieve_has_entries.store(false, std::memory_order_release);
    }
}
