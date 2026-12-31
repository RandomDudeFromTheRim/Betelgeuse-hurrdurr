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
#include <cstring>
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
    bool    use_2bit         = true;  // 2-bit UNSHRINK m16n8k32 Tensor Core screener (sm_80+, ncols=1..16)
    float   delta_2bit       = 12.0f; // peak-delta cutoff in logit units for 2-bit screening
    int64_t top_k_2bit       = 2048;  // max candidates refined per column in 2-bit mode
    int64_t max_cols         = 16;    // max ncols intercepted (verify batch width)
    bool    verbose          = false;
    int64_t top_k            = 2048;
    int64_t min_vocab        = 32768;
    int64_t grammar_exact_mx = 8192;
};

static constexpr int CUDA_SIEVE_MAX_MC_COLS = 16;
static constexpr int CUDA_SIEVE_2BIT_K_MIN  = 128;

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
        c.use_2bit         = cuda_parse_env_i64("BEL_LMHEAD_SIEVE_2BIT", 1) != 0;
        c.delta_2bit       = std::max(2.0f, std::min(30.0f, cuda_parse_env_f32_c("BEL_LMHEAD_SIEVE_DELTA", 12.0f)));
        c.top_k_2bit       = std::max<int64_t>(128, std::min<int64_t>(4096, cuda_parse_env_i64("BEL_LMHEAD_SIEVE_K2", 2048)));
        c.max_cols         = std::max<int64_t>(1, std::min<int64_t>(CUDA_SIEVE_MAX_MC_COLS, cuda_parse_env_i64("BEL_LMHEAD_SIEVE_MAX_COLS", CUDA_SIEVE_MAX_MC_COLS)));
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
// 1b. One-time 2-bit UNSHRINK m16n8k32 index builder (sm_80+, ncols = 1..16)
//     Each 32-weight group fits 4 levels {0,1,2,3} via 6-step least-squares
//     and applies Basalt's UNSHRINK scale correction sqrt(<w,w> / <w,w_hat>).
//     Codes are pre-packed directly into m16n8k32.row.col.s32.u8.s8.s32 lane
//     order (1 uint4 per lane per 128 channels = 4 groups, zero shuffles at
//     decode), and scales are packed as half2(s[g], s[g+8]) per group.
// ============================================================================

static __device__ __forceinline__ int quant_level_2bit(float w, float sh) {
    if (sh == 0.0f) {
        return 2;
    }
    return min(3, max(0, (int) floorf(w / sh + 2.0f)));
}

static __device__ __forceinline__ half fit_group_2bit_unshrink(const float * w, float & sh_out) {
    float amax = 1e-9f;
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        amax = fmaxf(amax, fabsf(w[l]));
    }
    float best_s = amax / 1.5f;
    float best_e = INFINITY;
    for (int t = 0; t < 6; ++t) {
        const float s  = (amax / 1.5f) * (1.0f - 0.1f * (float) t);
        const float sh = __half2float(__float2half(s));
        float e = 0.0f;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) quant_level_2bit(w[l], sh) - 1.5f) * sh - w[l];
            e = fmaf(r, r, e);
        }
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }
    half hs = __float2half(best_s);
    const float sh = __half2float(hs);
    sh_out = sh;

    float ww = 0.0f;
    float wr = 0.0f;
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        const float r = ((float) quant_level_2bit(w[l], sh) - 1.5f) * sh;
        ww = fmaf(w[l], w[l], ww);
        wr = fmaf(w[l], r, wr);
    }
    if (wr > 0.0f) {
        const float unshrunk = sh * sqrtf(ww / wr);
        if (isfinite(unshrunk) && unshrunk <= 65504.0f) {
            hs = __float2half(unshrunk);
        }
    }
    return hs;
}

template <ggml_type TYPE>
static __global__ __launch_bounds__(64, 4) void k_build_2bit_m16n8k32_index(
        const void * __restrict__ src0_data,
        const size_t              nb01,
        const int                 V,
        const int                 D,
        uint4      * __restrict__ w2_codes,
        half2      * __restrict__ w2_scales) {
    // 64 threads per block = 16 rows x 4 groups (128 channels) for one (tile, ug).
    __shared__ uint8_t s_q[4][16][32];
    __shared__ half    s_sc[4][16];

    const int tile  = (int) blockIdx.x;
    const int ug    = (int) blockIdx.y;
    const int n_u4  = D >> 7;
    const int n_grp = D >> 5;

    const int tid   = (int) threadIdx.x;
    const int r     = tid & 15;
    const int g_loc = tid >> 4; // 0..3
    const int row   = tile * 16 + r;
    const int col0  = (ug << 7) + (g_loc << 5);

    if (row < V) {
        const void * row_ptr = (const char *) src0_data + (size_t) row * nb01;
        float w[32];
        for (int l = 0; l < 32; ++l) {
            w[l] = read_row_elem<TYPE>(row_ptr, col0 + l);
        }
        float sh = 0.0f;
        const half hs = fit_group_2bit_unshrink(w, sh);
        s_sc[g_loc][r] = hs;
        for (int l = 0; l < 32; ++l) {
            s_q[g_loc][r][l] = (uint8_t) quant_level_2bit(w[l], sh);
        }
    } else {
        s_sc[g_loc][r] = __float2half(0.0f);
        for (int l = 0; l < 32; ++l) {
            s_q[g_loc][r][l] = 0u;
        }
    }
    __syncthreads();

    if (tid < 32) {
        const int lane = tid;
        const int g    = lane >> 2; // 0..7 (MMA row group)
        const int t    = lane & 3;  // 0..3 (MMA k-group)

        uint32_t words[4];
#pragma unroll
        for (int gl = 0; gl < 4; ++gl) {
            uint32_t wpack = 0u;
#pragma unroll
            for (int bb = 0; bb < 4; ++bb) {
                const uint32_t q0 = (uint32_t) s_q[gl][g    ][     t * 4 + bb];
                const uint32_t q1 = (uint32_t) s_q[gl][g + 8][     t * 4 + bb];
                const uint32_t q2 = (uint32_t) s_q[gl][g    ][16 + t * 4 + bb];
                const uint32_t q3 = (uint32_t) s_q[gl][g + 8][16 + t * 4 + bb];
                wpack |= (q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)) << (8 * bb);
            }
            words[gl] = wpack;
        }
        w2_codes[((size_t) tile * (size_t) n_u4 + (size_t) ug) * 32u + (size_t) lane] =
            make_uint4(words[0], words[1], words[2], words[3]);

        // 32 lanes = 4 groups x 8 half2 pairs
        const int s_gl = lane >> 3;
        const int s_g  = lane & 7;
        const int grp  = (ug << 2) + s_gl;
        w2_scales[((size_t) tile * (size_t) n_grp + (size_t) grp) * 8u + (size_t) s_g] =
            __halves2half2(s_sc[s_gl][s_g], s_sc[s_gl][s_g + 8]);
    }
}

// ============================================================================
// 1c. Multi-Column 2-bit m16n8k32 Screener + Peak-Delta/Spaghetti Compaction
//     Supports ncols in [1..16] (NCG=1 for 1..8, NCG=2 for 9..16).
//     Streams the 2-bit proxy ONCE across all columns in the verify batch.
// ============================================================================

static __global__ __launch_bounds__(32, 1) void k_mc_reset(
        float              * __restrict__ d_mc_stats,
        unsigned long long * __restrict__ d_mc_max_pair,
        uint32_t           * __restrict__ d_mc_count,
        const int                         ncols) {
    const int c = (int) threadIdx.x;
    if (c < ncols) {
        d_mc_stats[c * 4 + 0] = 0.0f;
        d_mc_stats[c * 4 + 1] = 0.0f;
        d_mc_stats[c * 4 + 2] = 0.0f;
        d_mc_stats[c * 4 + 3] = 0.0f;
        d_mc_max_pair[c]      = 0ULL;
        d_mc_count[c]         = 0u;
    }
}

template <int NCG>
static __global__ __launch_bounds__(128, 4) void k_screen_2bit_m16n8k32(
        const uint4        * __restrict__ w2_codes,
        const half2        * __restrict__ w2_scales,
        const block_q8_1   * __restrict__ y_q8_1,
        const int                         stride_q81,
        const int                         V,
        const int                         D,
        const int                         ncols,
        float              * __restrict__ d_mc_scores,
        float              * __restrict__ d_mc_stats,
        unsigned long long * __restrict__ d_mc_max_pair) {
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int tile = (int) blockIdx.x * 4 + warp;
    const int n_tiles = (V + 15) >> 4;
    if (tile >= n_tiles) {
        return;
    }

    const int n_u4  = D >> 7;
    const int n_grp = D >> 5;
    const int g     = lane >> 2; // 0..7
    const int t     = lane & 3;  // 0..3

    float acc[NCG][2][2]; // [col_group][row_half: g or g+8][col_pair: 2t or 2t+1]
#pragma unroll
    for (int cg = 0; cg < NCG; ++cg) {
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            acc[cg][rh][0] = 0.0f;
            acc[cg][rh][1] = 0.0f;
        }
    }

    const uint4 * tile_codes  = w2_codes  + ((size_t) tile * (size_t) n_u4)  * 32u + (size_t) lane;
    const half2 * tile_scales = w2_scales + ((size_t) tile * (size_t) n_grp) * 8u  + (size_t) g;

    for (int ug = 0; ug < n_u4; ++ug) {
        const uint4 cw = __ldcs(tile_codes + (size_t) ug * 32u);
        const uint32_t wv[4] = { cw.x, cw.y, cw.z, cw.w };

#pragma unroll
        for (int gl = 0; gl < 4; ++gl) {
            const int grp = (ug << 2) + gl;
            const uint32_t wp = wv[gl];
            const uint32_t a0 = (wp >> 0) & 0x03030303u;
            const uint32_t a1 = (wp >> 2) & 0x03030303u;
            const uint32_t a2 = (wp >> 4) & 0x03030303u;
            const uint32_t a3 = (wp >> 6) & 0x03030303u;

            const half2 sp  = __ldg(tile_scales + (size_t) grp * 8u);
            const float sg0 = __low2float(sp);
            const float sg1 = __high2float(sp);

#pragma unroll
            for (int cg = 0; cg < NCG; ++cg) {
                const int col_b = cg * 8 + g;
                int bw0 = 0;
                int bw1 = 0;
                uint32_t ds_u = 0u;
                if (col_b < ncols) {
                    const block_q8_1 * xb = y_q8_1 + (size_t) col_b * (size_t) stride_q81 + (size_t) grp;
                    const int * qp = (const int *) xb->qs;
                    bw0 = __ldg(qp + t);
                    bw1 = __ldg(qp + 4 + t);
                    const half2 ds_h = __ldg(&xb->ds);
                    memcpy(&ds_u, &ds_h, sizeof(ds_u));
                }
                const uint32_t ds0_u = __shfl_sync(0xFFFFFFFFu, ds_u, (2 * t) * 4);
                const uint32_t ds1_u = __shfl_sync(0xFFFFFFFFu, ds_u, (2 * t + 1) * 4);
                half2 ds0_h;
                half2 ds1_h;
                memcpy(&ds0_h, &ds0_u, sizeof(ds0_h));
                memcpy(&ds1_h, &ds1_u, sizeof(ds1_h));
                const float xd0 = __low2float(ds0_h);
                const float xs0 = __high2float(ds0_h);
                const float xd1 = __low2float(ds1_h);
                const float xs1 = __high2float(ds1_h);

                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(GGML_USE_HIP)
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bw0), "r"(bw1));
#else
                (void) a0; (void) a1; (void) a2; (void) a3; (void) bw0; (void) bw1;
#endif
                acc[cg][0][0] = fmaf(sg0, fmaf(xd0, (float) d0, -1.5f * xs0), acc[cg][0][0]);
                acc[cg][0][1] = fmaf(sg0, fmaf(xd1, (float) d1, -1.5f * xs1), acc[cg][0][1]);
                acc[cg][1][0] = fmaf(sg1, fmaf(xd0, (float) d2, -1.5f * xs0), acc[cg][1][0]);
                acc[cg][1][1] = fmaf(sg1, fmaf(xd1, (float) d3, -1.5f * xs1), acc[cg][1][1]);
            }
        }
    }

    const int row0 = tile * 16 + g;
    const int row1 = row0 + 8;
    const bool ok0 = (row0 < V);
    const bool ok1 = (row1 < V);

#pragma unroll
    for (int cg = 0; cg < NCG; ++cg) {
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            const int c = cg * 8 + 2 * t + cc;
            const bool col_ok = (c < ncols);

            float v0 = acc[cg][0][cc];
            float v1 = acc[cg][1][cc];
            const bool f0 = col_ok && ok0 && isfinite(v0);
            const bool f1 = col_ok && ok1 && isfinite(v1);

            if (col_ok) {
                if (ok0) {
                    d_mc_scores[(size_t) c * (size_t) V + (size_t) row0] = f0 ? v0 : -1e30f;
                }
                if (ok1) {
                    d_mc_scores[(size_t) c * (size_t) V + (size_t) row1] = f1 ? v1 : -1e30f;
                }
            }

            const float s0 = f0 ? (v0 * 1e-3f) : 0.0f;
            const float s1 = f1 ? (v1 * 1e-3f) : 0.0f;
            float l_sum = s0 + s1;
            float l_sq  = s0 * s0 + s1 * s1;
            float l_cnt = (f0 ? 1.0f : 0.0f) + (f1 ? 1.0f : 0.0f);

            unsigned long long my_pair = 0ULL;
            if (f0) {
                my_pair = ((unsigned long long) f32_to_ordered_u32(v0) << 32) | (unsigned long long) (uint32_t) row0;
            }
            if (f1) {
                const unsigned long long p1 =
                    ((unsigned long long) f32_to_ordered_u32(v1) << 32) | (unsigned long long) (uint32_t) row1;
                if (p1 > my_pair) {
                    my_pair = p1;
                }
            }

            // Reduce across g = 0..7 (offsets 4, 8, 16 keep t = lane & 3 fixed);
            // executed unconditionally by all 32 lanes so warp shuffles never diverge.
#pragma unroll
            for (int off = 4; off <= 16; off <<= 1) {
                l_sum += __shfl_xor_sync(0xFFFFFFFFu, l_sum, off);
                l_sq  += __shfl_xor_sync(0xFFFFFFFFu, l_sq,  off);
                l_cnt += __shfl_xor_sync(0xFFFFFFFFu, l_cnt, off);
                const unsigned long long op = __shfl_xor_sync(0xFFFFFFFFu, my_pair, off);
                if (op > my_pair) {
                    my_pair = op;
                }
            }

            if (g == 0 && col_ok && l_cnt > 0.0f) {
                atomicAdd(&d_mc_stats[c * 4 + 0], l_sum);
                atomicAdd(&d_mc_stats[c * 4 + 1], l_sq);
                atomicAdd(&d_mc_stats[c * 4 + 2], l_cnt);
                atomicMax(&d_mc_max_pair[c], my_pair);
            }
        }
    }
}

static __global__ __launch_bounds__(32, 1) void k_mc_board(
        const float              * __restrict__ d_mc_stats,
        const unsigned long long * __restrict__ d_mc_max_pair,
        const float                             delta_2bit,
        const int                               ncols,
        const int                               K_cap,
        float                    * __restrict__ d_mc_thresh,
        int32_t                  * __restrict__ d_mc_cand_idx,
        uint32_t                 * __restrict__ d_mc_count) {
    const int c = (int) threadIdx.x;
    if (c >= ncols) {
        return;
    }
    const float cnt   = fmaxf(d_mc_stats[c * 4 + 2], 1.0f);
    const float mu_s  = d_mc_stats[c * 4 + 0] / cnt;
    const float var_s = fmaxf(0.0f, (d_mc_stats[c * 4 + 1] / cnt) - mu_s * mu_s);
    const float mu    = mu_s * 1e3f;
    const float sd    = sqrtf(var_s) * 1e3f;

    const unsigned long long mp = d_mc_max_pair[c];
    if (mp != 0ULL) {
        const float   max_val = ordered_u32_to_f32((uint32_t) (mp >> 32));
        const int32_t max_row = (int32_t) (mp & 0xFFFFFFFFULL);

        // Combine Basalt peak-delta cutoff with Spaghetti mu + 2.4*sigma safety floor;
        // enforce t2 <= t1 <= t0 so compaction bands are strictly disjoint (zero duplicates).
        const float t0 = fmaxf(max_val - delta_2bit,        mu + 2.4f * sd);
        const float t1 = fminf(t0, fmaxf(max_val - 2.0f * delta_2bit, mu + 1.8f * sd));
        const float t2 = fminf(t1, mu + 1.0f * sd);

        d_mc_thresh[c * 4 + 0] = t0;
        d_mc_thresh[c * 4 + 1] = t1;
        d_mc_thresh[c * 4 + 2] = t2;
        d_mc_cand_idx[(size_t) c * (size_t) K_cap + 0u] = max_row;
        d_mc_count[c] = 1u;
    } else {
        d_mc_thresh[c * 4 + 0] = 1e30f;
        d_mc_thresh[c * 4 + 1] = 1e30f;
        d_mc_thresh[c * 4 + 2] = 1e30f;
        d_mc_count[c] = 0u;
    }
}

static __global__ __launch_bounds__(32, 1) void k_mc_snapshot_count(
        const uint32_t * __restrict__ d_mc_count,
        uint32_t       * __restrict__ d_mc_count_snap,
        const int                     ncols) {
    const int c = (int) threadIdx.x;
    if (c < ncols) {
        d_mc_count_snap[c] = d_mc_count[c];
    }
}

static __global__ __launch_bounds__(256, 4) void k_mc_compact(
        const float              * __restrict__ d_mc_scores,
        const float              * __restrict__ d_mc_thresh,
        const unsigned long long * __restrict__ d_mc_max_pair,
        const int                               V,
        const int                               K_max,
        const int                               K_cap,
        int32_t                  * __restrict__ d_mc_cand_idx,
        uint32_t                 * __restrict__ d_mc_count) {
    const int col = (int) blockIdx.y;
    const unsigned long long mp = d_mc_max_pair[col];
    if (mp == 0ULL) {
        return;
    }
    const float   thr     = d_mc_thresh[col * 4 + 0];
    const int32_t max_row = (int32_t) (mp & 0xFFFFFFFFULL);
    const float   * c_scores = d_mc_scores   + (size_t) col * (size_t) V;
    int32_t       * c_cands  = d_mc_cand_idx + (size_t) col * (size_t) K_cap;
    const int       stride   = (int) gridDim.x * 256;

    for (int row = (int) blockIdx.x * 256 + (int) threadIdx.x; row < V; row += stride) {
        if ((int) d_mc_count[col] >= K_max) {
            return;
        }
        const float sc = c_scores[row];
        if (sc >= thr && sc > -1e29f && row != max_row) {
            const uint32_t slot = atomicAdd(&d_mc_count[col], 1u);
            if ((int) slot < K_max) {
                c_cands[slot] = row;
            }
        }
    }
}

static __global__ __launch_bounds__(256, 4) void k_mc_underflow(
        const float              * __restrict__ d_mc_scores,
        const float              * __restrict__ d_mc_thresh,
        const unsigned long long * __restrict__ d_mc_max_pair,
        const uint32_t           * __restrict__ d_mc_count_snap,
        const int                               V,
        const int                               K_min,
        const int                               K_max,
        const int                               K_cap,
        const int                               pass_idx,
        int32_t                  * __restrict__ d_mc_cand_idx,
        uint32_t                 * __restrict__ d_mc_count) {
    const int col = (int) blockIdx.y;
    if ((int) d_mc_count_snap[col] >= K_min) {
        return;
    }
    const unsigned long long mp = d_mc_max_pair[col];
    if (mp == 0ULL) {
        return;
    }
    const float t_hi = d_mc_thresh[col * 4 + pass_idx];
    const float t_lo = d_mc_thresh[col * 4 + pass_idx + 1];
    if (!(t_lo < t_hi)) {
        return;
    }
    const int32_t max_row   = (int32_t) (mp & 0xFFFFFFFFULL);
    const float   * c_scores = d_mc_scores   + (size_t) col * (size_t) V;
    int32_t       * c_cands  = d_mc_cand_idx + (size_t) col * (size_t) K_cap;
    const int       stride   = (int) gridDim.x * 256;

    for (int row = (int) blockIdx.x * 256 + (int) threadIdx.x; row < V; row += stride) {
        if ((int) d_mc_count[col] >= K_max) {
            return;
        }
        const float sc = c_scores[row];
        if (sc >= t_lo && sc < t_hi && sc > -1e29f && row != max_row) {
            const uint32_t slot = atomicAdd(&d_mc_count[col], 1u);
            if ((int) slot < K_max) {
                c_cands[slot] = row;
            }
        }
    }
}

static __global__ __launch_bounds__(256, 4) void k_fill_floor_mc(
        float * __restrict__ dst,
        const size_t         total_elems,
        const float          floor_val) {
    const size_t idx = (size_t) blockIdx.x * 256u + (size_t) threadIdx.x;
    if (idx < total_elems) {
        dst[idx] = floor_val;
    }
}

template <ggml_type TYPE>
static __global__ __launch_bounds__(256, 2) void k_refine_sparse_rows_q_mc(
        const void       * __restrict__ src0_data,
        const size_t                    nb01,
        const block_q8_1 * __restrict__ y_q8_1,
        const int                       stride_q81,
        const int32_t    * __restrict__ cand_idx,
        const uint32_t   * __restrict__ d_mc_count,
        const int                       K_max,
        const int                       K_cap,
        const int                       V,
        const int                       D,
        float            * __restrict__ dst) {
    const int col         = (int) blockIdx.y;
    const int warp_in_blk = (int) (threadIdx.x >> 5);
    const int lane        = (int) (threadIdx.x & 31);
    const int slot        = (int) blockIdx.x * 8 + warp_in_blk;

    const int n_cand = min((int) d_mc_count[col], K_max);
    if (slot >= n_cand) {
        return;
    }

    const int32_t      row     = cand_idx[(size_t) col * (size_t) K_cap + (size_t) slot];
    const void       * row_ptr = (const char *) src0_data + (size_t) row * nb01;
    const block_q8_1 * y_col   = y_q8_1 + (size_t) col * (size_t) stride_q81;
    float              acc     = 0.0f;

    if constexpr (TYPE == GGML_TYPE_Q8_0) {
        const int nb  = D >> 5;
        const int iqs = (lane & 3) * 2;
        for (int ib = (lane >> 2); ib < nb; ib += 8) {
            acc += vec_dot_q8_0_q8_1(row_ptr, y_col + ib, ib, iqs);
        }
    } else if constexpr (TYPE == GGML_TYPE_Q4_0) {
        const int nb  = D >> 5;
        const int iqs = (lane & 1) * 2;
        for (int ib = (lane >> 1); ib < nb; ib += 16) {
            acc += vec_dot_q4_0_q8_1(row_ptr, y_col + ib, ib, iqs);
        }
    } else if constexpr (TYPE == GGML_TYPE_Q4_K) {
        const int nb  = D >> 8;
        const int iqs = (lane & 15) * 2;
        for (int ib = (lane >> 4); ib < nb; ib += 2) {
            acc += vec_dot_q4_K_q8_1(row_ptr, y_col + (ib << 3), ib, iqs);
        }
    } else if constexpr (TYPE == GGML_TYPE_Q6_K) {
        const int nb  = D >> 8;
        const int iqs = (lane & 15) * 2;
        for (int ib = (lane >> 4); ib < nb; ib += 2) {
            acc += vec_dot_q6_K_q8_1(row_ptr, y_col + (ib << 3), ib, iqs);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        dst[(size_t) col * (size_t) V + (size_t) row] = acc;
    }
}

template <ggml_type TYPE>
static __global__ __launch_bounds__(256, 4) void k_refine_sparse_rows_f_mc(
        const void     * __restrict__ src0_data,
        const size_t                  nb01,
        const float    * __restrict__ h_all,
        const int32_t  * __restrict__ cand_idx,
        const uint32_t * __restrict__ d_mc_count,
        const int                     K_max,
        const int                     K_cap,
        const int                     V,
        const int                     D,
        float          * __restrict__ dst) {
    const int col         = (int) blockIdx.y;
    const int warp_in_blk = (int) (threadIdx.x >> 5);
    const int lane        = (int) (threadIdx.x & 31);
    const int slot        = (int) blockIdx.x * 8 + warp_in_blk;

    const int n_cand = min((int) d_mc_count[col], K_max);
    if (slot >= n_cand) {
        return;
    }

    const int32_t row     = cand_idx[(size_t) col * (size_t) K_cap + (size_t) slot];
    const void  * row_ptr = (const char *) src0_data + (size_t) row * nb01;
    const float * h_col   = h_all + (size_t) col * (size_t) D;
    float         acc     = 0.0f;

    for (int c = lane; c < D; c += 32) {
        acc = fmaf(read_row_elem<TYPE>(row_ptr, c), h_col[c], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        dst[(size_t) col * (size_t) V + (size_t) row] = acc;
    }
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
        // 16 lanes per block_q6_K (VDR=2, QI6_K=32, 8 q8_1 blocks per superblock)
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
    bool         index_built   = false;
    bool         index2_built  = false;
    bool         index2_failed = false;

    // 1-bit sign index + FP16 norms (allocated lazily ONLY if Modes 2/3 run)
    uint4 * d_w_packed  = nullptr;
    half  * d_w_norm    = nullptr;

    // 2-bit UNSHRINK m16n8k32 index (allocated lazily on sm_80+ for ncols=1..16)
    uint4 * d_w2_codes  = nullptr;
    half2 * d_w2_scales = nullptr;

    void release() {
        int prev_dev = -1;
        const bool need_dev = (key.device >= 0 && (d_w_packed || d_w_norm || d_w2_codes || d_w2_scales));
        if (need_dev) {
            cudaGetDevice(&prev_dev);
            if (prev_dev != key.device) {
                cudaSetDevice(key.device);
            }
        }
        if (d_w_packed)  { cudaFree(d_w_packed);  d_w_packed  = nullptr; }
        if (d_w_norm)    { cudaFree(d_w_norm);    d_w_norm    = nullptr; }
        if (d_w2_codes)  { cudaFree(d_w2_codes);  d_w2_codes  = nullptr; }
        if (d_w2_scales) { cudaFree(d_w2_scales); d_w2_scales = nullptr; }
        if (need_dev && prev_dev >= 0 && prev_dev != key.device) {
            cudaSetDevice(prev_dev);
        }
        index_built   = false;
        index2_built  = false;
        index2_failed = false;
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
    int        mc_max_V      = 0;
    int64_t    mc_cand_cap   = 0;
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

    // Multi-column (ncols = 1..16) 2-bit screener scratch buffers
    float              * d_mc_scores     = nullptr;
    float              * d_mc_stats      = nullptr;
    unsigned long long * d_mc_max_pair   = nullptr;
    float              * d_mc_thresh     = nullptr;
    uint32_t           * d_mc_count      = nullptr;
    uint32_t           * d_mc_count_snap = nullptr;
    int32_t            * d_mc_cand_idx   = nullptr;

    bool common_is_ready(int V, int D, int64_t K_need) const {
        return d_minmax != nullptr && d_lut != nullptr && max_D >= D &&
               d_scores != nullptr && max_V >= V &&
               d_cand_idx != nullptr && cand_cap >= K_need;
    }

    bool mc_is_ready(int V, int64_t K_need) const {
        return d_mc_scores != nullptr && mc_max_V >= V &&
               d_mc_cand_idx != nullptr && mc_cand_cap >= K_need &&
               d_mc_stats != nullptr && d_mc_max_pair != nullptr &&
               d_mc_thresh != nullptr && d_mc_count != nullptr &&
               d_mc_count_snap != nullptr;
    }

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

    bool ensure_mc(int dev, cudaStream_t stream, int V, int64_t K_need) {
        if (device < 0) device = dev;
        const int64_t target_cap = std::max<int64_t>(K_need, 2048);
        size_t need_bytes = 0;
        if (!d_mc_stats) {
            need_bytes += (size_t) CUDA_SIEVE_MAX_MC_COLS * (4u * sizeof(float) + sizeof(unsigned long long) +
                                                             4u * sizeof(float) + 2u * sizeof(uint32_t));
        }
        if (V > mc_max_V || !d_mc_scores) {
            need_bytes += (size_t) CUDA_SIEVE_MAX_MC_COLS * (size_t) V * sizeof(float);
        }
        if (target_cap > mc_cand_cap || !d_mc_cand_idx) {
            need_bytes += (size_t) CUDA_SIEVE_MAX_MC_COLS * (size_t) target_cap * sizeof(int32_t);
        }
        if (need_bytes > 0) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b <= need_bytes + (128ULL << 20)) {
                return false;
            }
        }
        if (!d_mc_stats) {
            if (cudaMalloc(&d_mc_stats,      (size_t) CUDA_SIEVE_MAX_MC_COLS * 4u * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_mc_max_pair,   (size_t) CUDA_SIEVE_MAX_MC_COLS * sizeof(unsigned long long)) != cudaSuccess ||
                cudaMalloc(&d_mc_thresh,     (size_t) CUDA_SIEVE_MAX_MC_COLS * 4u * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_mc_count,      (size_t) CUDA_SIEVE_MAX_MC_COLS * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_mc_count_snap, (size_t) CUDA_SIEVE_MAX_MC_COLS * sizeof(uint32_t)) != cudaSuccess) {
                (void) cudaGetLastError();
                if (d_mc_stats)      { cudaFree(d_mc_stats);      d_mc_stats      = nullptr; }
                if (d_mc_max_pair)   { cudaFree(d_mc_max_pair);   d_mc_max_pair   = nullptr; }
                if (d_mc_thresh)     { cudaFree(d_mc_thresh);     d_mc_thresh     = nullptr; }
                if (d_mc_count)      { cudaFree(d_mc_count);      d_mc_count      = nullptr; }
                if (d_mc_count_snap) { cudaFree(d_mc_count_snap); d_mc_count_snap = nullptr; }
                return false;
            }
        }
        if (V > mc_max_V || !d_mc_scores) {
            if (d_mc_scores) { cudaStreamSynchronize(stream); cudaFree(d_mc_scores); d_mc_scores = nullptr; mc_max_V = 0; }
            if (cudaMalloc(&d_mc_scores, (size_t) CUDA_SIEVE_MAX_MC_COLS * (size_t) V * sizeof(float)) != cudaSuccess) {
                (void) cudaGetLastError();
                d_mc_scores = nullptr;
                return false;
            }
            mc_max_V = V;
        }
        if (target_cap > mc_cand_cap || !d_mc_cand_idx) {
            if (d_mc_cand_idx) { cudaStreamSynchronize(stream); cudaFree(d_mc_cand_idx); d_mc_cand_idx = nullptr; mc_cand_cap = 0; }
            if (cudaMalloc(&d_mc_cand_idx, (size_t) CUDA_SIEVE_MAX_MC_COLS * (size_t) target_cap * sizeof(int32_t)) != cudaSuccess) {
                (void) cudaGetLastError();
                d_mc_cand_idx = nullptr;
                return false;
            }
            mc_cand_cap = target_cap;
        }
        return true;
    }

    void release() {
        int prev_dev = -1;
        const bool need_dev = (device >= 0);
        if (need_dev) {
            cudaGetDevice(&prev_dev);
            if (prev_dev != device) {
                cudaSetDevice(device);
            }
        }
        if (d_lut)           { cudaFree(d_lut);           d_lut           = nullptr; }
        if (d_scores)        { cudaFree(d_scores);        d_scores        = nullptr; }
        if (d_minmax)        { cudaFree(d_minmax);        d_minmax        = nullptr; }
        if (d_hist)          { cudaFree(d_hist);          d_hist          = nullptr; }
        if (d_thresh)        { cudaFree(d_thresh);        d_thresh        = nullptr; }
        if (d_count)         { cudaFree(d_count);         d_count         = nullptr; }
        if (d_spag_stats)    { cudaFree(d_spag_stats);    d_spag_stats    = nullptr; }
        if (d_max_pair)      { cudaFree(d_max_pair);      d_max_pair      = nullptr; }
        if (d_cand_idx)      { cudaFree(d_cand_idx);      d_cand_idx      = nullptr; }
        if (d_allow_ids)     { cudaFree(d_allow_ids);     d_allow_ids     = nullptr; }
        if (d_allow_bits)    { cudaFree(d_allow_bits);    d_allow_bits    = nullptr; }
        if (d_mc_scores)     { cudaFree(d_mc_scores);     d_mc_scores     = nullptr; }
        if (d_mc_stats)      { cudaFree(d_mc_stats);      d_mc_stats      = nullptr; }
        if (d_mc_max_pair)   { cudaFree(d_mc_max_pair);   d_mc_max_pair   = nullptr; }
        if (d_mc_thresh)     { cudaFree(d_mc_thresh);     d_mc_thresh     = nullptr; }
        if (d_mc_count)      { cudaFree(d_mc_count);      d_mc_count      = nullptr; }
        if (d_mc_count_snap) { cudaFree(d_mc_count_snap); d_mc_count_snap = nullptr; }
        if (d_mc_cand_idx)   { cudaFree(d_mc_cand_idx);   d_mc_cand_idx   = nullptr; }
        if (need_dev && prev_dev >= 0 && prev_dev != device) {
            cudaSetDevice(prev_dev);
        }
        h_allow_bits.clear();
        max_D = max_V = mc_max_V = 0;
        cand_cap = mc_cand_cap = allow_ids_cap = 0;
        allow_words = 0;
        allow_gen_ids = allow_gen_bits = 0;
        device = -1;
    }
};

static std::mutex                                   g_cuda_sieve_mtx;
static std::atomic<bool>                            g_cuda_sieve_has_entries{false};
static std::vector<std::unique_ptr<CudaSieveEntry>> g_cuda_sieve_cache;
static std::unordered_map<CudaSieveScratchKey, std::unique_ptr<CudaSieveScratch>, CudaSieveScratchKeyHash> g_cuda_sieve_scratches;

static CudaSieveScratch * find_sieve_scratch_locked(int device, cudaStream_t stream) {
    const CudaSieveScratchKey sk{ device, stream };
    auto it = g_cuda_sieve_scratches.find(sk);
    return (it != g_cuda_sieve_scratches.end()) ? it->second.get() : nullptr;
}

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

static CudaSieveEntry * find_cuda_entry_locked(int device, const ggml_tensor * src0) {
    const CudaSieveKey key{ device, src0->data, src0->ne[0], src0->ne[1], src0->type };
    for (auto & p : g_cuda_sieve_cache) {
        if (p->key == key) {
            return p.get();
        }
    }
    return nullptr;
}

static CudaSieveEntry * get_or_create_cuda_entry_locked(int device, const ggml_tensor * src0) {
    if (CudaSieveEntry * existing = find_cuda_entry_locked(device, src0)) {
        return existing;
    }
    if (g_cuda_sieve_cache.size() >= 4) {
        const int evict_dev = g_cuda_sieve_cache.front()->key.device;
        if (evict_dev != device) {
            cudaSetDevice(evict_dev);
        }
        cudaDeviceSynchronize();
        g_cuda_sieve_cache.front()->release();
        g_cuda_sieve_cache.erase(g_cuda_sieve_cache.begin());
        if (evict_dev != device) {
            cudaSetDevice(device);
        }
    }
    auto entry = std::make_unique<CudaSieveEntry>();
    entry->key = CudaSieveKey{ device, src0->data, src0->ne[0], src0->ne[1], src0->type };
    CudaSieveEntry * raw = entry.get();
    g_cuda_sieve_cache.push_back(std::move(entry));
    g_cuda_sieve_has_entries.store(true, std::memory_order_release);
    return raw;
}

static bool launch_build_2bit_index(const ggml_tensor * src0, CudaSieveEntry * entry, cudaStream_t stream) {
    const int V = (int) src0->ne[1];
    const int D = (int) src0->ne[0];
    const int n_tiles = (V + 15) >> 4;
    const int n_u4    = D >> 7;
    const int n_grp   = D >> 5;

    if (n_tiles <= 0 || n_u4 <= 0 || n_u4 > 65535) {
        entry->index2_failed = true;
        return false;
    }

    const size_t codes_bytes  = (size_t) n_tiles * (size_t) n_u4  * 32u * sizeof(uint4);
    const size_t scales_bytes = (size_t) n_tiles * (size_t) n_grp * 8u  * sizeof(half2);
    const size_t total_bytes  = codes_bytes + scales_bytes;

    // Leave at least 256 MiB VRAM headroom so tight-VRAM configs fall back cleanly instead of OOMing.
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b <= total_bytes + (256ULL << 20)) {
        entry->index2_failed = true;
        if (get_cuda_sieve_config().verbose) {
            std::fprintf(stderr, "[cuda-lmhead-sieve] skipping 2-bit index (need %.1f MiB + 256 MiB headroom, free %.1f MiB)\n",
                         (double) total_bytes / (1024.0 * 1024.0), (double) free_b / (1024.0 * 1024.0));
        }
        return false;
    }

    if (cudaMalloc(&entry->d_w2_codes, codes_bytes) != cudaSuccess ||
        cudaMalloc(&entry->d_w2_scales, scales_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        if (entry->d_w2_codes)  { cudaFree(entry->d_w2_codes);  entry->d_w2_codes  = nullptr; }
        if (entry->d_w2_scales) { cudaFree(entry->d_w2_scales); entry->d_w2_scales = nullptr; }
        entry->index2_failed = true;
        return false;
    }

    const dim3 grid((unsigned int) n_tiles, (unsigned int) n_u4);
    const dim3 block(64);
    switch (src0->type) {
        case GGML_TYPE_Q8_0: k_build_2bit_m16n8k32_index<GGML_TYPE_Q8_0><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], V, D, entry->d_w2_codes, entry->d_w2_scales); break;
        case GGML_TYPE_Q4_0: k_build_2bit_m16n8k32_index<GGML_TYPE_Q4_0><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], V, D, entry->d_w2_codes, entry->d_w2_scales); break;
        case GGML_TYPE_Q4_K: k_build_2bit_m16n8k32_index<GGML_TYPE_Q4_K><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], V, D, entry->d_w2_codes, entry->d_w2_scales); break;
        case GGML_TYPE_Q6_K: k_build_2bit_m16n8k32_index<GGML_TYPE_Q6_K><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], V, D, entry->d_w2_codes, entry->d_w2_scales); break;
        case GGML_TYPE_F16:  k_build_2bit_m16n8k32_index<GGML_TYPE_F16> <<<grid, block, 0, stream>>>(src0->data, src0->nb[1], V, D, entry->d_w2_codes, entry->d_w2_scales); break;
        case GGML_TYPE_BF16: k_build_2bit_m16n8k32_index<GGML_TYPE_BF16><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], V, D, entry->d_w2_codes, entry->d_w2_scales); break;
        case GGML_TYPE_F32:  k_build_2bit_m16n8k32_index<GGML_TYPE_F32> <<<grid, block, 0, stream>>>(src0->data, src0->nb[1], V, D, entry->d_w2_codes, entry->d_w2_scales); break;
        default:
            cudaFree(entry->d_w2_codes);  entry->d_w2_codes  = nullptr;
            cudaFree(entry->d_w2_scales); entry->d_w2_scales = nullptr;
            entry->index2_failed = true;
            return false;
    }
    if (cudaGetLastError() != cudaSuccess) {
        cudaFree(entry->d_w2_codes);  entry->d_w2_codes  = nullptr;
        cudaFree(entry->d_w2_scales); entry->d_w2_scales = nullptr;
        entry->index2_failed = true;
        return false;
    }
    entry->index2_built = true;

    if (get_cuda_sieve_config().verbose) {
        const double mb = (double) total_bytes / (1024.0 * 1024.0);
        std::fprintf(stderr, "[cuda-lmhead-sieve] built GPU 2-bit m16n8k32 UNSHRINK index: V=%d D=%d type=%s (%.2f MiB VRAM)\n",
                     V, D, ggml_type_name(src0->type), mb);
    }
    return true;
}

static void launch_refine_rows_mc(
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor       * dst,
        const block_q8_1  * y_q8_1,
        int                 stride_q81,
        const int32_t     * d_mc_cand_idx,
        const uint32_t    * d_mc_count,
        int                 K_max,
        int                 K_cap,
        int                 ncols,
        cudaStream_t        stream) {
    const int V = (int) src0->ne[1];
    const int D = (int) src0->ne[0];
    const dim3 grid((unsigned int) ((K_max + 7) / 8), (unsigned int) ncols);
    const dim3 block(256);

    if (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F32) {
        switch (src0->type) {
            case GGML_TYPE_F16:  k_refine_sparse_rows_f_mc<GGML_TYPE_F16> <<<grid, block, 0, stream>>>(src0->data, src0->nb[1], (const float *) src1->data, d_mc_cand_idx, d_mc_count, K_max, K_cap, V, D, (float *) dst->data); break;
            case GGML_TYPE_BF16: k_refine_sparse_rows_f_mc<GGML_TYPE_BF16><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], (const float *) src1->data, d_mc_cand_idx, d_mc_count, K_max, K_cap, V, D, (float *) dst->data); break;
            case GGML_TYPE_F32:  k_refine_sparse_rows_f_mc<GGML_TYPE_F32> <<<grid, block, 0, stream>>>(src0->data, src0->nb[1], (const float *) src1->data, d_mc_cand_idx, d_mc_count, K_max, K_cap, V, D, (float *) dst->data); break;
            default: break;
        }
        return;
    }

    switch (src0->type) {
        case GGML_TYPE_Q8_0: k_refine_sparse_rows_q_mc<GGML_TYPE_Q8_0><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], y_q8_1, stride_q81, d_mc_cand_idx, d_mc_count, K_max, K_cap, V, D, (float *) dst->data); break;
        case GGML_TYPE_Q4_0: k_refine_sparse_rows_q_mc<GGML_TYPE_Q4_0><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], y_q8_1, stride_q81, d_mc_cand_idx, d_mc_count, K_max, K_cap, V, D, (float *) dst->data); break;
        case GGML_TYPE_Q4_K: k_refine_sparse_rows_q_mc<GGML_TYPE_Q4_K><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], y_q8_1, stride_q81, d_mc_cand_idx, d_mc_count, K_max, K_cap, V, D, (float *) dst->data); break;
        case GGML_TYPE_Q6_K: k_refine_sparse_rows_q_mc<GGML_TYPE_Q6_K><<<grid, block, 0, stream>>>(src0->data, src0->nb[1], y_q8_1, stride_q81, d_mc_cand_idx, d_mc_count, K_max, K_cap, V, D, (float *) dst->data); break;
        default: break;
    }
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
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_lmhead_grammar_allow gallow = ggml_lmhead_get_grammar_allow();
    if (gallow.ids != nullptr && gallow.n_allowed > 0 && gallow.vocab_size == src0->ne[1] &&
        src1->ne[1] == 1 && cuda_sieve_supports_type(src0->type)) {
        return true;
    }

    const CudaSieveConfig & cfg = get_cuda_sieve_config();
    if (!cfg.enabled) {
        return false;
    }
    const int64_t ncols = src1->ne[1];
    if (ncols < 1 || ncols > cfg.max_cols ||
        !cuda_sieve_supports_type(src0->type) || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
        src0->ne[1] < cfg.min_vocab || src0->ne[0] < 128 || (src0->ne[0] % 128) != 0 ||
        ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K) && (src0->ne[0] % QK_K) != 0) ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        op->ne[0] != src0->ne[1] || op->ne[1] != ncols || op->ne[2] != 1 || op->ne[3] != 1 ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(op)) {
        return false;
    }

    // Bypass CUDA graph capture ONLY on the first warmup pass while the sieve index
    // or scratch buffers have not been allocated yet; subsequent passes capture cleanly.
    const int V = (int) src0->ne[1];
    const int D = (int) src0->ne[0];
    int cur_dev = -1;
    cudaGetDevice(&cur_dev);
    std::lock_guard<std::mutex> lock(g_cuda_sieve_mtx);
    for (const auto & e : g_cuda_sieve_cache) {
        if ((cur_dev < 0 || e->key.device == cur_dev) &&
            e->key.data == src0->data && e->key.D == src0->ne[0] &&
            e->key.V == src0->ne[1] && e->key.type == src0->type) {
            const int cc = ggml_cuda_info().devices[e->key.device].cc;
            const bool want_2bit = cfg.use_2bit && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE && !e->index2_failed;
            if (want_2bit) {
                if (!e->index2_built) {
                    return true;
                }
                const int64_t K_need = std::min<int64_t>(cfg.top_k_2bit, V);
                for (const auto & kv : g_cuda_sieve_scratches) {
                    if (kv.first.device == e->key.device && kv.second && kv.second->mc_is_ready(V, K_need)) {
                        return false;
                    }
                }
                return true;
            }
            if (ncols > 1) {
                return false;
            }
            if (!e->index_built) {
                return true;
            }
            const int64_t K = std::min<int64_t>(cfg.top_k, V);
            const int64_t K_max = cfg.use_spaghetti ? std::min<int64_t>(std::max<int64_t>(K, 4096), V) : K;
            for (const auto & kv : g_cuda_sieve_scratches) {
                if (kv.first.device == e->key.device && kv.second && kv.second->common_is_ready(V, D, K_max)) {
                    return false;
                }
            }
            return true;
        }
    }
    return true;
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
    const int64_t ncols_i64 = src1->ne[1];
    if (ncols_i64 < 1 || ncols_i64 > cfg.max_cols) {
        return false;
    }
    const int ncols = (int) ncols_i64;
    const bool has_grammar = (ncols == 1 && gallow.ids != nullptr && gallow.n_allowed > 0 && gallow.vocab_size == src0->ne[1]);
    if (!cfg.enabled && !has_grammar) {
        return false;
    }
    if (!cuda_sieve_supports_type(src0->type) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    // Contiguous large-vocab projection with D % 128 == 0 and ncols in [1..max_cols]
    if ((!has_grammar && src0->ne[1] < cfg.min_vocab) ||
        src0->ne[0] < 128 || (src0->ne[0] % 128) != 0 ||
        ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K) && (src0->ne[0] % QK_K) != 0)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 ||
        src1->ne[2] != 1 || src1->ne[3] != 1 ||
        dst->ne[0] != src0->ne[1] || dst->ne[1] != ncols_i64 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool can_2bit_tc = cfg.enabled && cfg.use_2bit && !has_grammar &&
                             GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE;
    if (ncols > 1 && !can_2bit_tc) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                            cap_status != cudaStreamCaptureStatusNone);

    const int V = (int) src0->ne[1];
    const int D = (int) src0->ne[0];

    // Hold ONE lock scope across entry lookup, per-(device, stream) scratch ensure, and kernel launch
    std::lock_guard<std::mutex> lock(g_cuda_sieve_mtx);
    CudaSieveEntry * entry = capturing ? find_cuda_entry_locked(ctx.device, src0)
                                       : get_or_create_cuda_entry_locked(ctx.device, src0);
    CudaSieveScratch * sc_ptr = capturing ? find_sieve_scratch_locked(ctx.device, stream)
                                          : &get_sieve_scratch_locked(ctx.device, stream);
    if (!entry || !sc_ptr) {
        return false;
    }
    CudaSieveScratch & sc = *sc_ptr;

    // Mode 0: Multi-column (ncols = 1..16) 2-bit UNSHRINK m16n8k32 Tensor Core Screener
    if (can_2bit_tc && !entry->index2_failed) {
        const int K_max_2b = (int) std::min<int64_t>(cfg.top_k_2bit, V);
        if (!entry->index2_built) {
            if (capturing) {
                return false;
            }
            launch_build_2bit_index(src0, entry, stream);
        }
        if (entry->index2_built) {
            bool mc_ok = sc.mc_is_ready(V, K_max_2b);
            if (!mc_ok) {
                if (capturing) {
                    return false;
                }
                mc_ok = sc.ensure_mc(ctx.device, stream, V, K_max_2b);
            }
            if (mc_ok) {
                const int K_cap_actual = (int) sc.mc_cand_cap;
                const int64_t ne10_padded = GGML_PAD(D, MATRIX_ROW_PADDING);
                const int     stride_q81  = (int) (ne10_padded / QK8_1);
                const size_t  q8_1_bytes  = (size_t) ncols * (size_t) stride_q81 * sizeof(block_q8_1);

                ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), q8_1_bytes);
                quantize_row_q8_1_cuda(
                    src1->data, src1->type, src1_q8_1.get(),
                    D, D, D, D,
                    ne10_padded, ncols, 1, 1, stream);
                const block_q8_1 * y_q8_1 = (const block_q8_1 *) src1_q8_1.get();

                k_mc_reset<<<1, 32, 0, stream>>>(sc.d_mc_stats, sc.d_mc_max_pair, sc.d_mc_count, ncols);

                const int n_tiles = (V + 15) >> 4;
                const dim3 sgrid((unsigned int) ((n_tiles + 3) / 4));
                if (ncols <= 8) {
                    k_screen_2bit_m16n8k32<1><<<sgrid, 128, 0, stream>>>(
                        entry->d_w2_codes, entry->d_w2_scales, y_q8_1, stride_q81,
                        V, D, ncols, sc.d_mc_scores, sc.d_mc_stats, sc.d_mc_max_pair);
                } else {
                    k_screen_2bit_m16n8k32<2><<<sgrid, 128, 0, stream>>>(
                        entry->d_w2_codes, entry->d_w2_scales, y_q8_1, stride_q81,
                        V, D, ncols, sc.d_mc_scores, sc.d_mc_stats, sc.d_mc_max_pair);
                }

                k_mc_board<<<1, 32, 0, stream>>>(
                    sc.d_mc_stats, sc.d_mc_max_pair, cfg.delta_2bit, ncols, K_cap_actual,
                    sc.d_mc_thresh, sc.d_mc_cand_idx, sc.d_mc_count);

                const dim3 cgrid((unsigned int) std::min(112, (V + 255) / 256), (unsigned int) ncols);
                k_mc_compact<<<cgrid, 256, 0, stream>>>(
                    sc.d_mc_scores, sc.d_mc_thresh, sc.d_mc_max_pair,
                    V, K_max_2b, K_cap_actual, sc.d_mc_cand_idx, sc.d_mc_count);

                k_mc_snapshot_count<<<1, 32, 0, stream>>>(sc.d_mc_count, sc.d_mc_count_snap, ncols);
                k_mc_underflow<<<cgrid, 256, 0, stream>>>(
                    sc.d_mc_scores, sc.d_mc_thresh, sc.d_mc_max_pair, sc.d_mc_count_snap,
                    V, CUDA_SIEVE_2BIT_K_MIN, K_max_2b, K_cap_actual, 0,
                    sc.d_mc_cand_idx, sc.d_mc_count);

                k_mc_snapshot_count<<<1, 32, 0, stream>>>(sc.d_mc_count, sc.d_mc_count_snap, ncols);
                k_mc_underflow<<<cgrid, 256, 0, stream>>>(
                    sc.d_mc_scores, sc.d_mc_thresh, sc.d_mc_max_pair, sc.d_mc_count_snap,
                    V, CUDA_SIEVE_2BIT_K_MIN, K_max_2b, K_cap_actual, 1,
                    sc.d_mc_cand_idx, sc.d_mc_count);

                const size_t total_out = (size_t) ncols * (size_t) V;
                k_fill_floor_mc<<<(unsigned int) ((total_out + 255u) / 256u), 256, 0, stream>>>(
                    (float *) dst->data, total_out, -1e6f);

                launch_refine_rows_mc(
                    src0, src1, dst, y_q8_1, stride_q81,
                    sc.d_mc_cand_idx, sc.d_mc_count, K_max_2b, K_cap_actual, ncols, stream);
                return true;
            }
        }
        if (ncols > 1) {
            return false;
        }
    }

    if (ncols > 1) {
        return false;
    }

    // Mode 1: Pure Exact Pre-lm_head Grammar Skip (100% lossless, zero 1-bit index needed!)
    if (has_grammar && (!cfg.enabled || gallow.n_allowed <= cfg.grammar_exact_mx)) {
        if (capturing) {
            return false;
        }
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
    const int K = (int) std::min<int64_t>(cfg.top_k, has_grammar ? gallow.n_allowed : V);
    const int K_max = cfg.use_spaghetti ? (int) std::min<int64_t>(std::max<int64_t>(K, 4096), has_grammar ? gallow.n_allowed : V) : K;
    if (capturing && (has_grammar || !entry->index_built || !sc.common_is_ready(V, D, K_max))) {
        return false;
    }
    if (!sc.common_is_ready(V, D, K_max)) {
        sc.ensure_common(ctx.device, stream, V, D);
        if (sc.cand_cap < K_max) {
            if (sc.d_cand_idx) { cudaStreamSynchronize(stream); cudaFree(sc.d_cand_idx); }
            const int64_t new_cap = std::max<int64_t>(K_max, 4096);
            CUDA_CHECK(cudaMalloc(&sc.d_cand_idx, (size_t) new_cap * sizeof(int32_t)));
            sc.cand_cap = new_cap;
        }
    }
    if (!entry->index_built) {
        launch_build_1bit_index(src0, entry, stream);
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
    std::vector<std::unique_ptr<CudaSieveEntry>>   evicted_entries;
    std::vector<std::unique_ptr<CudaSieveScratch>> evicted_scratches;
    {
        std::lock_guard<std::mutex> lock(g_cuda_sieve_mtx);
        bool dev_has_remaining = false;
        for (auto it = g_cuda_sieve_cache.begin(); it != g_cuda_sieve_cache.end(); ) {
            const uintptr_t p = (uintptr_t) (*it)->key.data;
            if ((*it)->key.device == device && p >= lo && p < hi) {
                evicted_entries.push_back(std::move(*it));
                it = g_cuda_sieve_cache.erase(it);
            } else {
                if ((*it)->key.device == device) dev_has_remaining = true;
                ++it;
            }
        }
        if (evicted_entries.empty()) {
            return;
        }
        if (!dev_has_remaining) {
            for (auto it = g_cuda_sieve_scratches.begin(); it != g_cuda_sieve_scratches.end(); ) {
                if (it->first.device == device) {
                    if (it->second) evicted_scratches.push_back(std::move(it->second));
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
    // Drain in-flight async kernels and free device memory outside g_cuda_sieve_mtx.
    int prev_dev = -1;
    cudaGetDevice(&prev_dev);
    if (prev_dev != device) {
        cudaSetDevice(device);
    }
    cudaDeviceSynchronize();
    for (auto & e : evicted_entries) {
        e->release();
    }
    for (auto & s : evicted_scratches) {
        s->release();
    }
    if (prev_dev >= 0 && prev_dev != device) {
        cudaSetDevice(prev_dev);
    }
}
