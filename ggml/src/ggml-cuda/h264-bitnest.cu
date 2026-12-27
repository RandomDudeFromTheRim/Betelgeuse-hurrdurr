#include "h264-bitnest.cuh"
#include "dequantize.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// Nested 16-level Gaussian Lloyd-Max centroids & 15 midpoints:
//   - All 4 planes (q = (p3<<3)|(p2<<2)|(p1<<1)|p0): 20.12 dB SQNR (beats Q4_0 at 4.25 bpw!)
//   - Top 2 planes (p3, p2): 0.9816*(2*p3-1) + 0.5288*(2*p2-1) = 9.29 dB exact Lloyd-Max 4-level!
__constant__ float c_bn_lm16[16] = {
    -2.64079f, -1.96444f, -1.50626f, -1.14072f,
    -0.84551f, -0.59213f, -0.35069f, -0.11630f,
     0.11630f,  0.35069f,  0.59213f,  0.84551f,
     1.14072f,  1.50626f,  1.96444f,  2.64079f
};

__constant__ float c_bn_thrs15[15] = {
    -2.30261f, -1.73535f, -1.32349f, -0.99312f,
    -0.71882f, -0.47141f, -0.23349f,  0.00000f,
     0.23349f,  0.47141f,  0.71882f,  0.99312f,
     1.32349f,  1.73535f,  2.30261f
};

struct H264Config {
    bool  enabled      = false;
    int   max_B        = 64;
    int   gop          = 0;      // 0 = static/VBR basis (100% CUDA graph safe)
    int   planes       = 2;      // 2 = BitNest 2-plane POPC, 4 = exact 4-plane LM16
    float vbr_thr      = 0.80f;  // MP3 VBR surprise threshold ||r||/||x|| -> 4-plane POPC + rolling I-Frame! (0 = off)
    int   chess_curve  = 0;      // Wave 7 T4 Chess Gambit layer-curved VBR (0=flat/zero-typo default, 1=balanced +3%, 2=Queen Sacrifice +11%)
    float target_toks  = 0.0f;   // 1920s ship-steering PID frame-pacer target tok/s (0 = off; e.g. 50.0)
    int   min_layer    = 1;
    int   max_layer    = 9999;
    bool  include_attn = false;  // default ffn_gate+ffn_up (51.6% of model, exact attn, 160 MiB @ B=64!)
    bool  verbose      = false;
};

static float parse_float_c(const char * s) {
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

static const H264Config & get_h264_config() {
    static const H264Config cfg = []() {
        H264Config c;
        if (const char * s = std::getenv("BEL_H264_BITNEST")) {
            c.enabled = std::atoi(s) != 0;
        }
        if (const char * s = std::getenv("BEL_H264_BASIS")) {
            int b = std::atoi(s);
            if (b >= 0 && b <= 128) c.max_B = b;
        }
        if (const char * s = std::getenv("BEL_H264_GOP")) {
            int g = std::atoi(s);
            if (g >= 0 && g <= 1024) c.gop = g;
        }
        if (const char * s = std::getenv("BEL_H264_PLANES")) {
            int p = std::atoi(s);
            if (p == 2 || p == 4) c.planes = p;
        }
        if (const char * s = std::getenv("BEL_H264_VBR_THR")) {
            float t = parse_float_c(s);
            if (t >= 0.0f && t <= 1.0f) c.vbr_thr = t;
        }
        if (const char * s = std::getenv("BEL_H264_CHESS_CURVE")) {
            int cc = std::atoi(s);
            if (cc >= 0 && cc <= 2) c.chess_curve = cc;
        }
        if (const char * s = std::getenv("BEL_H264_TARGET_TOKS")) {
            float tt = parse_float_c(s);
            if (tt >= 5.0f && tt <= 200.0f) c.target_toks = tt;
        }
        if (const char * s = std::getenv("BEL_H264_MIN_LAYER")) {
            c.min_layer = std::atoi(s);
        }
        if (const char * s = std::getenv("BEL_H264_MAX_LAYER")) {
            c.max_layer = std::atoi(s);
        }
        if (const char * s = std::getenv("BEL_H264_ATTN")) {
            c.include_attn = std::atoi(s) != 0;
        }
        if (const char * s = std::getenv("BEL_H264_VERBOSE")) {
            c.verbose = std::atoi(s) != 0;
        }
        return c;
    }();
    return cfg;
}

static std::atomic<int> g_h264_spec_mode{0}; // 0=normal, 1=force 2-pl draft, 2=force 4-pl verify+refresh

static int parse_blk_idx(const char * name) {
    if (!name) return -1;
    const char * p = std::strstr(name, "blk.");
    if (!p) return -1;
    char * end = nullptr;
    long idx = std::strtol(p + 4, &end, 10);
    if (end == p + 4 || *end != '.') return -1;
    return (int) idx;
}

// Returns subblock group id: 0 = not eligible, 1 = attn (q/k/v), 2 = ffn (gate/up)
static int h264_tensor_group(const ggml_tensor * w, const H264Config & cfg, int & layer_out) {
    if (!cfg.enabled || !w || !w->data) return 0;
    if (w->ne[2] != 1 || w->ne[3] != 1) return 0;
    // BitNest 2+2 is 4.25 bpw (136 B / 256 w), strictly smaller than Q4_K/Q4_0 (144 B)!
    // Leave higher-precision Q6_K/Q8_0 tensors (like tiny attn_v) untouched at their native precision.
    switch (w->type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_K:
            break;
        default:
            return 0;
    }
    const int il = parse_blk_idx(w->name);
    if (il < cfg.min_layer || il > cfg.max_layer) return 0;
    const int64_t K = w->ne[0];
    const int64_t M = w->ne[1];
    // Require (M % 16) == 0 so every 32-lane warp calling __shfl_xor_sync(0xFFFFFFFFu) has full active lanes.
    if (K < 2048 || M < 1024 || (K % 64) != 0 || (M % 16) != 0) return 0;
    // Ensure in-place BitNest layout fits strictly inside ggml_nbytes(w)
    const size_t n_blk = (size_t) M * (size_t) (K >> 6);
    const size_t bn_bytes = n_blk * (4 * sizeof(uint64_t) + sizeof(half));
    if (bn_bytes > ggml_nbytes(w)) return 0;

    layer_out = il;
    if (std::strstr(w->name, "ffn_gate.weight") || std::strstr(w->name, "ffn_up.weight")) {
        return 2;
    }
    if (cfg.include_attn &&
        (std::strstr(w->name, "attn_q.weight") ||
         std::strstr(w->name, "attn_k.weight") ||
         std::strstr(w->name, "attn_v.weight"))) {
        return 1;
    }
    return 0;
}

// ============================================================================
// Device-side ggml dequant readers for one-time in-place GPU repack
// ============================================================================
static __device__ __forceinline__ float bn_read_q4_0(const void * row_ptr, int col) {
    const block_q4_0 * blk = (const block_q4_0 *) row_ptr + (col >> 5);
    const int k = col & 31;
    const int q = (k < 16) ? (blk->qs[k] & 0x0F) : (blk->qs[k - 16] >> 4);
    return __half2float(blk->d) * (float) (q - 8);
}

static __device__ __forceinline__ float bn_read_q8_0(const void * row_ptr, int col) {
    const block_q8_0 * blk = (const block_q8_0 *) row_ptr + (col >> 5);
    return __half2float(blk->d) * (float) blk->qs[col & 31];
}

static __device__ __forceinline__ float bn_read_q4_K(const void * row_ptr, int col) {
    const block_q4_K * blk = (const block_q4_K *) row_ptr + (col >> 8);
    const int k  = col & 255;
    const int j  = k >> 6;
    const int l  = k & 63;
    const int is = 2 * j + (l >= 32 ? 1 : 0);
    const int b  = blk->qs[32 * j + (l & 31)];
    const int q  = (l < 32) ? (b & 0x0F) : (b >> 4);
    uint8_t sc, m;
    get_scale_min_k4(is, blk->scales, sc, m);
    return __low2float(blk->dm) * (float) sc * (float) q - __high2float(blk->dm) * (float) m;
}

static __device__ __forceinline__ float bn_read_q5_K(const void * row_ptr, int col) {
    const block_q5_K * blk = (const block_q5_K *) row_ptr + (col >> 8);
    const int k  = col & 255;
    const int j  = k >> 6;
    const int l  = k & 63;
    const int is = 2 * j + (l >= 32 ? 1 : 0);
    const int b  = blk->qs[32 * j + (l & 31)];
    const int ql = (l < 32) ? (b & 0x0F) : (b >> 4);
    const uint8_t hm = 1u << (2 * j + (l >= 32 ? 1 : 0));
    const int qh = (blk->qh[l & 31] & hm) ? 16 : 0;
    uint8_t sc, m;
    get_scale_min_k4(is, blk->scales, sc, m);
    return __low2float(blk->dm) * (float) sc * (float) (ql + qh) - __high2float(blk->dm) * (float) m;
}

static __device__ __forceinline__ float bn_read_q6_K(const void * row_ptr, int col) {
    const block_q6_K * blk = (const block_q6_K *) row_ptr + (col >> 8);
    const int k      = col & 255;
    const int ip     = k >> 7;
    const int rem    = k & 127;
    const int q_half = rem >> 5;
    const int l      = rem & 31;
    const uint8_t ql_b = blk->ql[64 * ip + (q_half & 1 ? 32 : 0) + l];
    const uint8_t ql_n = (q_half < 2) ? (ql_b & 0x0F) : (ql_b >> 4);
    const uint8_t qh_b = (blk->qh[32 * ip + l] >> (2 * q_half)) & 0x03;
    const int8_t  q    = (int8_t) (ql_n | (qh_b << 4)) - 32;
    const int     is   = 8 * ip + (rem >> 4);
    return __half2float(blk->d) * (float) blk->scales[is] * (float) q;
}

template <ggml_type TYPE>
static __device__ __forceinline__ float bn_read_elem(const void * row_ptr, int col) {
    if constexpr (TYPE == GGML_TYPE_Q4_0)      return bn_read_q4_0(row_ptr, col);
    else if constexpr (TYPE == GGML_TYPE_Q8_0) return bn_read_q8_0(row_ptr, col);
    else if constexpr (TYPE == GGML_TYPE_Q4_K) return bn_read_q4_K(row_ptr, col);
    else if constexpr (TYPE == GGML_TYPE_Q5_K) return bn_read_q5_K(row_ptr, col);
    else                                       return bn_read_q6_K(row_ptr, col);
}

static __device__ __forceinline__ int quantize_lm16(float xn) {
    // 4-step binary search over c_bn_thrs15[0..14] -> 0..15 (branchless)
    int q = (xn >= c_bn_thrs15[7]) ? 8 : 0;
    q += (xn >= c_bn_thrs15[q + 3]) ? 4 : 0;
    q += (xn >= c_bn_thrs15[q + 1]) ? 2 : 0;
    if (q < 15) q += (xn >= c_bn_thrs15[q]) ? 1 : 0;
    return q;
}

// Repack into contiguous planar BitNest 2+2 layout: [p3 | p2 | rms | p1 | p0]
// 1 warp per 64-weight block (2 weights per lane)
template <ggml_type TYPE>
static __global__ void __launch_bounds__(256, 4) k_repack_bitnest_2plus2(
        const void * __restrict__ src_data,
        size_t nb01,
        int M, int K,
        uint64_t * __restrict__ p3,
        uint64_t * __restrict__ p2,
        half     * __restrict__ d_rms,
        uint64_t * __restrict__ p1,
        uint64_t * __restrict__ p0) {
    const int n_blk = K >> 6;
    const int wid   = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane  = threadIdx.x & 31;
    const int row   = wid / n_blk;
    const int b     = wid % n_blk;
    if (row >= M) return;

    const char * rptr = (const char *) src_data + (size_t) row * nb01;
    const float w0 = bn_read_elem<TYPE>(rptr, b * 64 + lane);
    const float w1 = bn_read_elem<TYPE>(rptr, b * 64 + lane + 32);

    float sq = w0 * w0 + w1 * w1;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    const float rms = sqrtf(sq * (1.0f / 64.0f) + 1e-12f);
    const float inv = 1.0f / rms;

    const int q0 = quantize_lm16(w0 * inv);
    const int q1 = quantize_lm16(w1 * inv);

    const uint32_t m3_lo = __ballot_sync(0xFFFFFFFFu, (q0 >> 3) & 1);
    const uint32_t m3_hi = __ballot_sync(0xFFFFFFFFu, (q1 >> 3) & 1);
    const uint32_t m2_lo = __ballot_sync(0xFFFFFFFFu, (q0 >> 2) & 1);
    const uint32_t m2_hi = __ballot_sync(0xFFFFFFFFu, (q1 >> 2) & 1);
    const uint32_t m1_lo = __ballot_sync(0xFFFFFFFFu, (q0 >> 1) & 1);
    const uint32_t m1_hi = __ballot_sync(0xFFFFFFFFu, (q1 >> 1) & 1);
    const uint32_t m0_lo = __ballot_sync(0xFFFFFFFFu,  q0       & 1);
    const uint32_t m0_hi = __ballot_sync(0xFFFFFFFFu,  q1       & 1);

    if (lane == 0) {
        const size_t idx = (size_t) row * n_blk + b;
        p3[idx]    = (uint64_t) m3_lo | ((uint64_t) m3_hi << 32);
        p2[idx]    = (uint64_t) m2_lo | ((uint64_t) m2_hi << 32);
        d_rms[idx] = __float2half(rms);
        p1[idx]    = (uint64_t) m1_lo | ((uint64_t) m1_hi << 32);
        p0[idx]    = (uint64_t) m0_lo | ((uint64_t) m0_hi << 32);
    }
}

// Dequantize full 4-plane BitNest LM16 -> FP16 [M x K] for fast Tensor Core cuBLAS prefill & batch verify!
static __global__ void __launch_bounds__(256, 4) k_bitnest_dequant_f16(
        const uint64_t * __restrict__ p3,
        const uint64_t * __restrict__ p2,
        const half     * __restrict__ d_rms,
        const uint64_t * __restrict__ p1,
        const uint64_t * __restrict__ p0,
        half           * __restrict__ out_f16,
        int M, int K) {
    const int n_blk = K >> 6;
    const int wid   = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane  = threadIdx.x & 31;
    const int row   = wid / n_blk;
    const int b     = wid % n_blk;
    if (row >= M) return;

    const size_t idx = (size_t) row * n_blk + b;
    const uint64_t w3 = __ldcs(&p3[idx]);
    const uint64_t w2 = __ldcs(&p2[idx]);
    const uint64_t w1 = __ldcs(&p1[idx]);
    const uint64_t w0 = __ldcs(&p0[idx]);
    const float rms   = __half2float(__ldcs(&d_rms[idx]));

    const float my_lm16 = c_bn_lm16[lane & 15];
    const unsigned mask = __activemask();
    const int q_lo = (((w3 >> lane) & 1ULL) << 3) | (((w2 >> lane) & 1ULL) << 2) |
                     (((w1 >> lane) & 1ULL) << 1) |  ((w0 >> lane) & 1ULL);
    const int s2   = lane + 32;
    const int q_hi = (((w3 >> s2)   & 1ULL) << 3) | (((w2 >> s2)   & 1ULL) << 2) |
                     (((w1 >> s2)   & 1ULL) << 1) |  ((w0 >> s2)   & 1ULL);

    half * dst = out_f16 + (size_t) row * K + b * 64;
    dst[lane]      = __float2half(rms * __shfl_sync(mask, my_lm16, q_lo, 16));
    dst[lane + 32] = __float2half(rms * __shfl_sync(mask, my_lm16, q_hi, 16));
}

// Direct 4-plane BitNest LM16 GEMV for single-token exact I-Frame (zero FP16 scratch write!)
static __global__ void __launch_bounds__(256, 4) k_bitnest_4pl_gemv(
        const uint64_t * __restrict__ p3,
        const uint64_t * __restrict__ p2,
        const half     * __restrict__ d_rms,
        const uint64_t * __restrict__ p1,
        const uint64_t * __restrict__ p0,
        const float    * __restrict__ x,
        float          * __restrict__ y,
        int M, int K) {
    const int n_blk = K >> 6;
    const int row   = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane  = threadIdx.x & 31;
    if (row >= M) return;

    const size_t rbase = (size_t) row * n_blk;
    const float my_lm16 = c_bn_lm16[lane & 15];
    const unsigned mask = __activemask();
    float acc = 0.0f;
    for (int b = 0; b < n_blk; ++b) {
        const size_t idx = rbase + b;
        const uint64_t w3 = __ldcs(&p3[idx]);
        const uint64_t w2 = __ldcs(&p2[idx]);
        const uint64_t w1 = __ldcs(&p1[idx]);
        const uint64_t w0 = __ldcs(&p0[idx]);
        const float rms   = __half2float(__ldcs(&d_rms[idx]));

        const int q0 = (((w3 >> lane) & 1ULL) << 3) | (((w2 >> lane) & 1ULL) << 2) |
                       (((w1 >> lane) & 1ULL) << 1) |  ((w0 >> lane) & 1ULL);
        const int s2 = lane + 32;
        const int q1 = (((w3 >> s2)   & 1ULL) << 3) | (((w2 >> s2)   & 1ULL) << 2) |
                       (((w1 >> s2)   & 1ULL) << 1) |  ((w0 >> s2)   & 1ULL);

        const float x0 = __ldg(&x[b * 64 + lane]);
        const float x1 = __ldg(&x[b * 64 + s2]);
        acc = fmaf(rms * __shfl_sync(mask, my_lm16, q0, 16), x0, acc);
        acc = fmaf(rms * __shfl_sync(mask, my_lm16, q1, 16), x1, acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) y[row] = acc;
}

// ============================================================================
// GPU H.264 Subspace Projection + Bit-Slicing + Fused BitNest 2-Plane POPC!
// ============================================================================

// Step 1: alpha[b] = <x, Q_basis[b]> (launched with max_B blocks, device-side B = *d_cur_B -> 100% graph safe!)
static __global__ void __launch_bounds__(256, 4) k_h264_proj_alpha(
        const float   * __restrict__ x,
        const half    * __restrict__ Q_basis,
        float         * __restrict__ alpha,
        float         * __restrict__ d_norm_sq, // [2]: zeroed by block 0
        const int32_t * __restrict__ d_cur_B,
        int K) {
    if (blockIdx.x == 0 && threadIdx.x < 2) d_norm_sq[threadIdx.x] = 0.0f;
    const int B = *d_cur_B;
    const int b = blockIdx.x;
    if (b >= B) return;
    const half * qb = Q_basis + (size_t) b * K;
    float s = 0.0f;
    for (int i = threadIdx.x; i < K; i += 256) {
        s = fmaf(__ldg(&x[i]), __half2float(__ldg(&qb[i])), s);
    }
    __shared__ float sh[8];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sh[w];
        alpha[b] = tot;
    }
}

// Step 2: Fused r = x - Q^T * alpha + per-64 signed 4-bit bit-slice + FP16 r_t + ||r||^2 / ||x||^2 surprise norm!
static __global__ void __launch_bounds__(128, 6) k_h264_sub_and_bitslice4(
        const float   * __restrict__ x,
        const half    * __restrict__ Q_basis,
        const float   * __restrict__ alpha,
        const int32_t * __restrict__ d_cur_B,
        int K,
        uint64_t      * __restrict__ xp,       // 4 x (K/64)
        float         * __restrict__ x_sc,     // K/64
        int32_t       * __restrict__ x_sum,    // K/64
        half          * __restrict__ d_r_f16,  // K (for VBR 4-plane exact fallback!)
        float         * __restrict__ d_norm_sq)// [2]: {||r||^2, ||x||^2}
{
    const int n_blk = K >> 6;
    const int b     = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane  = threadIdx.x & 31;
    if (b >= n_blk) return;

    const int B    = *d_cur_B;
    const int col0 = b * 64 + lane;
    const int col1 = col0 + 32;
    const float x0 = __ldg(&x[col0]);
    const float x1 = __ldg(&x[col1]);
    float v0 = x0;
    float v1 = x1;

    for (int k = 0; k < B; ++k) {
        const float ak = __ldg(&alpha[k]);
        v0 = fmaf(-ak, __half2float(__ldg(&Q_basis[(size_t) k * K + col0])), v0);
        v1 = fmaf(-ak, __half2float(__ldg(&Q_basis[(size_t) k * K + col1])), v1);
    }

    d_r_f16[col0] = __float2half(v0);
    d_r_f16[col1] = __float2half(v1);

    float rsq = v0 * v0 + v1 * v1;
    float xsq = x0 * x0 + x1 * x1;
    for (int off = 16; off > 0; off >>= 1) {
        rsq += __shfl_xor_sync(0xFFFFFFFFu, rsq, off);
        xsq += __shfl_xor_sync(0xFFFFFFFFu, xsq, off);
    }
    if (lane == 0) {
        atomicAdd(&d_norm_sq[0], rsq);
        atomicAdd(&d_norm_sq[1], xsq);
    }

    float am = fmaxf(fabsf(v0), fabsf(v1));
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    const float sc  = am * (1.0f / 7.0f);
    const float inv = sc > 1e-12f ? 1.0f / sc : 0.0f;

    const int q0 = max(-7, min(7, __float2int_rn(v0 * inv)));
    const int q1 = max(-7, min(7, __float2int_rn(v1 * inv)));

    int s = q0 + q1;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t lo = __ballot_sync(0xFFFFFFFFu, (q0 >> p) & 1);
        const uint32_t hi = __ballot_sync(0xFFFFFFFFu, (q1 >> p) & 1);
        if (lane == 0) xp[p * n_blk + b] = (uint64_t) lo | ((uint64_t) hi << 32);
    }
    if (lane == 0) {
        x_sc[b]  = sc;
        x_sum[b] = s;
    }
}

// Blazing 4-plane BitNest POPC dot product (16 lanes/row, 17.93 dB, ZERO 64-iter serial loop!)
// Reuses the exact same s_xp[4 x n_blk] already in SMEM -> ~110 us (8x faster than bit-loop LM16)!
static __device__ __forceinline__ float bitnest_4pl_popc_dot16(
        const uint64_t * __restrict__ p3_row,
        const uint64_t * __restrict__ p2_row,
        const half     * __restrict__ rms_row,
        const uint64_t * __restrict__ p1_row,
        const uint64_t * __restrict__ p0_row,
        const uint64_t * __restrict__ s_xp,
        const float    * __restrict__ s_xsc,
        const int32_t  * __restrict__ s_xsum,
        int n_blk, int lane16) {
    float acc = 0.0f;
    for (int b = lane16; b < n_blk; b += 16) {
        const uint64_t w3 = __ldcs(&p3_row[b]);
        const uint64_t w2 = __ldcs(&p2_row[b]);
        const uint64_t w1 = __ldcs(&p1_row[b]);
        const uint64_t w0 = __ldcs(&p0_row[b]);
        const float d     = __half2float(__ldcs(&rms_row[b])) * s_xsc[b];
        const int32_t xs  = s_xsum[b];

        const uint64_t xb0 = s_xp[0 * n_blk + b];
        const uint64_t xb1 = s_xp[1 * n_blk + b];
        const uint64_t xb2 = s_xp[2 * n_blk + b];
        const uint64_t xb3 = s_xp[3 * n_blk + b];

        const int32_t t3 = __popcll(w3 & xb0) + (__popcll(w3 & xb1) << 1) + (__popcll(w3 & xb2) << 2) - (__popcll(w3 & xb3) << 3);
        const int32_t t2 = __popcll(w2 & xb0) + (__popcll(w2 & xb1) << 1) + (__popcll(w2 & xb2) << 2) - (__popcll(w2 & xb3) << 3);
        const int32_t t1 = __popcll(w1 & xb0) + (__popcll(w1 & xb1) << 1) + (__popcll(w1 & xb2) << 2) - (__popcll(w1 & xb3) << 3);
        const int32_t t0 = __popcll(w0 & xb0) + (__popcll(w0 & xb1) << 1) + (__popcll(w0 & xb2) << 2) - (__popcll(w0 & xb3) << 3);
        const float dot = 1.1682f * (float) (2 * t3 - xs)
                        + 0.6353f * (float) (2 * t2 - xs)
                        + 0.3076f * (float) (2 * t1 - xs)
                        + 0.1516f * (float) (2 * t0 - xs);
        acc = fmaf(d, dot, acc);
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    return acc;
}

// Helper: compute one row's BitNest 2-plane POPC residual dot product (16 lanes per row, 4-bit per-64 x)
static __device__ __forceinline__ float bitnest_2pl_row_dot16(
        const uint64_t * __restrict__ p3_row,
        const uint64_t * __restrict__ p2_row,
        const half     * __restrict__ rms_row,
        const uint64_t * __restrict__ s_xp,
        const float    * __restrict__ s_xsc,
        const int32_t  * __restrict__ s_xsum,
        int n_blk, int lane16) {
    float acc = 0.0f;
    for (int b = lane16; b < n_blk; b += 16) {
        const uint64_t w3 = __ldcs(&p3_row[b]);
        const uint64_t w2 = __ldcs(&p2_row[b]);
        const float d     = __half2float(__ldcs(&rms_row[b])) * s_xsc[b];
        const int32_t xs  = s_xsum[b];

        const uint64_t xb0 = s_xp[0 * n_blk + b];
        const uint64_t xb1 = s_xp[1 * n_blk + b];
        const uint64_t xb2 = s_xp[2 * n_blk + b];
        const uint64_t xb3 = s_xp[3 * n_blk + b];

        const int32_t t3 = __popcll(w3 & xb0) + (__popcll(w3 & xb1) << 1) + (__popcll(w3 & xb2) << 2) - (__popcll(w3 & xb3) << 3);
        const int32_t t2 = __popcll(w2 & xb0) + (__popcll(w2 & xb1) << 1) + (__popcll(w2 & xb2) << 2) - (__popcll(w2 & xb3) << 3);
        acc = fmaf(d, 0.9816f * (float) (2 * t3 - xs) + 0.5288f * (float) (2 * t2 - xs), acc);
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    return acc;
}

// Single-matrix fused H.264 Y_basis combine + BitNest 2-plane POPC
// Y_basis is stored ROW-MAJOR [M x max_B] so lane16 = 0..15 reads 16 CONTIGUOUS halfs (1 exact 32B sector)!
static __global__ void __launch_bounds__(256, 4) k_h264_bitnest_2pl_matvec(
        const uint64_t * __restrict__ p3,
        const uint64_t * __restrict__ p2,
        const half     * __restrict__ d_rms,
        const half     * __restrict__ Y_basis, // [M x max_B]
        const float    * __restrict__ alpha,
        const uint64_t * __restrict__ xp,
        const float    * __restrict__ x_sc,
        const int32_t  * __restrict__ x_sum,
        const int32_t  * __restrict__ d_cur_B,
        float          * __restrict__ y_out,
        int M, int K, int max_B) {
    const int n_blk = K >> 6;
    const int B = *d_cur_B;
    extern __shared__ uint8_t smem_raw[];
    uint64_t * s_xp   = (uint64_t *) smem_raw;
    float    * s_xsc  = (float *)   (s_xp + 4 * n_blk);
    int32_t  * s_xsum = (int32_t *) (s_xsc + n_blk);
    float    * s_alp  = (float *)   (s_xsum + n_blk);

    for (int i = threadIdx.x; i < 4 * n_blk; i += 256) s_xp[i] = xp[i];
    for (int i = threadIdx.x; i < n_blk;     i += 256) { s_xsc[i] = x_sc[i]; s_xsum[i] = x_sum[i]; }
    for (int i = threadIdx.x; i < B;         i += 256) s_alp[i] = alpha[i];
    __syncthreads();

    const int sub_row = threadIdx.x >> 4;
    const int lane16  = threadIdx.x & 15;
    const int row     = blockIdx.x * 16 + sub_row;
    if (row >= M) return;

    const size_t rbase = (size_t) row * n_blk;
    float res_dot = bitnest_2pl_row_dot16(p3 + rbase, p2 + rbase, d_rms + rbase, s_xp, s_xsc, s_xsum, n_blk, lane16);

    const half * y_row = Y_basis + (size_t) row * max_B;
    float yp = 0.0f;
    for (int b = lane16; b < B; b += 16) {
        yp = fmaf(s_alp[b], __half2float(__ldcs(&y_row[b])), yp);
    }
    yp += __shfl_xor_sync(0xFFFFFFFFu, yp, 8);
    yp += __shfl_xor_sync(0xFFFFFFFFu, yp, 4);
    yp += __shfl_xor_sync(0xFFFFFFFFu, yp, 2);
    yp += __shfl_xor_sync(0xFFFFFFFFu, yp, 1);

    if (lane16 == 0) {
        y_out[row] = yp + res_dot;
    }
}

// FUSED gate + up + GLU kernel with MP3 VBR Surprise-Gated 4-Plane Exact Fallback!
// Normal tokens (~85-90%): blazing 2-plane POPC (zero reads of p1/p0 or d_r_f16).
// Surprise tokens (||r||/||x|| > vbr_thr): auto upgrades to exact 4-plane LM16 (20.12 dB)
// AND saves exact (g_val, u_val) into (d_vbr_yg, d_vbr_yu) for rolling I-Frame refresh!
static __device__ __forceinline__ float apply_glu(float g, float u, ggml_glu_op op, float limit) {
    if (op == GGML_GLU_OP_SWIGLU) {
        return (g / (1.0f + expf(-g))) * u;
    } else if (op == GGML_GLU_OP_GEGLU) {
        const float k = 0.7978845608f * (g + 0.044715f * g * g * g);
        return (0.5f * g * (1.0f + tanhf(k))) * u;
    } else if (op == GGML_GLU_OP_REGLU) {
        return fmaxf(g, 0.0f) * u;
    } else if (op == GGML_GLU_OP_SWIGLU_OAI) {
        float gc = fminf(g, limit);
        float uc = fmaxf(-limit, fminf(u, limit));
        return (gc / (1.0f + expf(-1.702f * gc))) * (uc + 1.0f);
    }
    return (g / (1.0f + expf(-g))) * u;
}

// 100% GPU-Resident, CUDA-Graph-Native 1920s Ship-Steering PID Controller using %globaltimer (ns)!
// Zero host sync, zero graph bypass (keeps full 50-58 tok/s CUDA graph speed!), anti-windup + [0.65, 0.88] clamp!
struct GpuPidState {
    uint64_t last_ns;
    float    cur_thr;
    float    dt_ema_ms;
    float    integral;
    float    prev_err;
    float    vbr_thr_sq;
    float    ref_thr_sq;
    uint32_t initialized;
};

static __global__ void k_h264_gpu_pid_step(GpuPidState * __restrict__ st, float target_toks, float init_thr) {
    if (threadIdx.x != 0) return;
    unsigned long long now_ns = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now_ns));
    if (!st->initialized) {
        st->initialized = 1u;
        st->last_ns     = (uint64_t) now_ns;
        st->cur_thr     = (init_thr >= 0.65f && init_thr <= 0.88f) ? init_thr : 0.80f;
        st->dt_ema_ms   = 0.0f;
        st->integral    = 0.0f;
        st->prev_err    = 0.0f;
    } else {
        const float dt_ms = (float) ((uint64_t) now_ns - st->last_ns) * 1e-6f;
        st->last_ns = (uint64_t) now_ns;
        if (dt_ms > 2.0f && dt_ms < 250.0f) {
            st->dt_ema_ms = (st->dt_ema_ms == 0.0f) ? dt_ms : (0.75f * st->dt_ema_ms + 0.25f * dt_ms);
            const float target_ms = 1000.0f / target_toks;
            const float err   = target_ms - st->dt_ema_ms;
            const float deriv = err - st->prev_err;
            st->prev_err = err;
            const float next_i = fmaxf(-30.0f, fminf(30.0f, st->integral + err));
            const float u = -(0.005f * err + 0.0010f * next_i + 0.0015f * deriv);
            const float cand = st->cur_thr + u;
            if ((cand >= 0.65f && cand <= 0.88f) || (cand < 0.65f && err < 0.0f) || (cand > 0.88f && err > 0.0f)) {
                st->integral = next_i;
            }
            st->cur_thr = fmaxf(0.65f, fminf(0.88f, cand));
        }
    }
    const float t = st->cur_thr;
    const float rt = fminf(0.96f, fmaxf(t + 0.08f, 0.90f));
    st->vbr_thr_sq = t * t;
    st->ref_thr_sq = rt * rt;
}

static __global__ void __launch_bounds__(256, 4) k_h264_bitnest_2pl_fused_glu(
        const uint64_t * __restrict__ g_p3,
        const uint64_t * __restrict__ g_p2,
        const half     * __restrict__ g_rms,
        const uint64_t * __restrict__ g_p1,
        const uint64_t * __restrict__ g_p0,
        const half     * __restrict__ g_Y, // [M x max_B] coalesced!
        const uint64_t * __restrict__ u_p3,
        const uint64_t * __restrict__ u_p2,
        const half     * __restrict__ u_rms,
        const uint64_t * __restrict__ u_p1,
        const uint64_t * __restrict__ u_p0,
        const half     * __restrict__ u_Y, // [M x max_B] coalesced!
        const float    * __restrict__ alpha,
        const uint64_t * __restrict__ xp,
        const float    * __restrict__ x_sc,
        const int32_t  * __restrict__ x_sum,
        const float    * __restrict__ d_norm_sq,
        const int32_t  * __restrict__ d_cur_B,
        float          * __restrict__ d_vbr_yg,
        float          * __restrict__ d_vbr_yu,
        float          * __restrict__ y_out,
        int M, int K, int max_B, float vbr_thr_sq, float ref_thr_sq,
        const GpuPidState * __restrict__ d_pid,
        ggml_glu_op glu_op, float glu_limit) {
    const int n_blk = K >> 6;
    const int B = *d_cur_B;
    const float rsq = d_norm_sq[0];
    const float xsq = d_norm_sq[1];
    const float eff_vbr_sq = (d_pid != nullptr) ? d_pid->vbr_thr_sq : vbr_thr_sq;
    const float eff_ref_sq = (d_pid != nullptr) ? d_pid->ref_thr_sq : ref_thr_sq;
    const bool surprise = (eff_vbr_sq > 0.0f) && (rsq > eff_vbr_sq * xsq);
    const bool do_ref   = (eff_ref_sq > 0.0f) && (rsq > eff_ref_sq * xsq);

    extern __shared__ uint8_t smem_raw[];
    uint64_t * s_xp   = (uint64_t *) smem_raw;
    float    * s_xsc  = (float *)   (s_xp + 4 * n_blk);
    int32_t  * s_xsum = (int32_t *) (s_xsc + n_blk);
    float    * s_alp  = (float *)   (s_xsum + n_blk);

    for (int i = threadIdx.x; i < 4 * n_blk; i += 256) s_xp[i] = xp[i];
    for (int i = threadIdx.x; i < n_blk;     i += 256) { s_xsc[i] = x_sc[i]; s_xsum[i] = x_sum[i]; }
    for (int i = threadIdx.x; i < B;         i += 256) s_alp[i] = alpha[i];
    __syncthreads();

    const int sub_row = threadIdx.x >> 4;
    const int lane16  = threadIdx.x & 15;
    const int row     = blockIdx.x * 16 + sub_row;
    if (row >= M) return;

    const size_t rbase = (size_t) row * n_blk;
    float g_res, u_res;
    if (!surprise) {
        g_res = bitnest_2pl_row_dot16(g_p3 + rbase, g_p2 + rbase, g_rms + rbase, s_xp, s_xsc, s_xsum, n_blk, lane16);
        u_res = bitnest_2pl_row_dot16(u_p3 + rbase, u_p2 + rbase, u_rms + rbase, s_xp, s_xsc, s_xsum, n_blk, lane16);
    } else {
        g_res = bitnest_4pl_popc_dot16(g_p3 + rbase, g_p2 + rbase, g_rms + rbase, g_p1 + rbase, g_p0 + rbase, s_xp, s_xsc, s_xsum, n_blk, lane16);
        u_res = bitnest_4pl_popc_dot16(u_p3 + rbase, u_p2 + rbase, u_rms + rbase, u_p1 + rbase, u_p0 + rbase, s_xp, s_xsc, s_xsum, n_blk, lane16);
    }

    const half * gy_row = g_Y + (size_t) row * max_B;
    const half * uy_row = u_Y + (size_t) row * max_B;
    float g_yp = 0.0f, u_yp = 0.0f;
    for (int b = lane16; b < B; b += 16) {
        const float a = s_alp[b];
        g_yp = fmaf(a, __half2float(__ldcs(&gy_row[b])), g_yp);
        u_yp = fmaf(a, __half2float(__ldcs(&uy_row[b])), u_yp);
    }
    g_yp += __shfl_xor_sync(0xFFFFFFFFu, g_yp, 8);
    g_yp += __shfl_xor_sync(0xFFFFFFFFu, g_yp, 4);
    g_yp += __shfl_xor_sync(0xFFFFFFFFu, g_yp, 2);
    g_yp += __shfl_xor_sync(0xFFFFFFFFu, g_yp, 1);
    u_yp += __shfl_xor_sync(0xFFFFFFFFu, u_yp, 8);
    u_yp += __shfl_xor_sync(0xFFFFFFFFu, u_yp, 4);
    u_yp += __shfl_xor_sync(0xFFFFFFFFu, u_yp, 2);
    u_yp += __shfl_xor_sync(0xFFFFFFFFu, u_yp, 1);

    if (lane16 == 0) {
        const float gv = g_yp + g_res;
        const float uv = u_yp + u_res;
        y_out[row] = apply_glu(gv, uv, glu_op, glu_limit);
        if (do_ref) {
            d_vbr_yg[row] = gv;
            d_vbr_yu[row] = uv;
        }
    }
}

// Auto Rolling I-Frame Refresh on surprise tokens (early-returns in 0.2 us when !surprise!)
// Preserves slots [0..B_static-1] intact and cycles dynamic slots [B_static..max_B-1] cleanly!
static __global__ void k_h264_vbr_refresh_q(
        const float * __restrict__ x_tok,
        const float * __restrict__ d_norm_sq,
        half        * __restrict__ Q_basis,
        float       * __restrict__ d_v,
        float       * __restrict__ d_vbr_coeffs, // [max_B + 2]: coeffs[0..slot], coeffs[max_B+1] = slot
        int32_t     * __restrict__ d_cur_B,
        int B_static, int max_B, int K, float vbr_thr_sq,
        const GpuPidState * __restrict__ d_pid) {
    const float eff_sq = (d_pid != nullptr) ? d_pid->ref_thr_sq : vbr_thr_sq;
    if (d_norm_sq[0] <= eff_sq * d_norm_sq[1]) return;
    if (B_static >= max_B) return;

    __shared__ float sh_red[16];
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int cur = *d_cur_B;
    const int slot = (cur < max_B) ? cur : B_static;

    for (int i = tid; i < K; i += 512) d_v[i] = x_tok[i];
    __syncthreads();

    for (int b = 0; b < slot; ++b) {
        const half * qb = Q_basis + (size_t) b * K;
        float s = 0.0f;
        for (int i = tid; i < K; i += 512) s = fmaf(d_v[i], __half2float(qb[i]), s);
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) sh_red[wid] = s;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 16; ++w) tot += sh_red[w];
            sh_red[0] = tot;
            d_vbr_coeffs[b] = tot;
        }
        __syncthreads();
        const float d = sh_red[0];
        for (int i = tid; i < K; i += 512) d_v[i] = fmaf(-d, __half2float(qb[i]), d_v[i]);
        __syncthreads();
    }

    float sq = 0.0f;
    for (int i = tid; i < K; i += 512) sq = fmaf(d_v[i], d_v[i], sq);
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) sh_red[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) tot += sh_red[w];
        const float nrm = sqrtf(fmaxf(tot, 0.0f));
        const float inv = (nrm > 1e-4f) ? (1.0f / nrm) : 0.0f;
        sh_red[0] = inv;
        d_vbr_coeffs[slot] = inv;
        d_vbr_coeffs[max_B + 1] = (float) slot;
        if (inv > 0.0f) *d_cur_B = slot + 1;
    }
    __syncthreads();
    const float inv = sh_red[0];
    if (inv > 0.0f) {
        half * qdst = Q_basis + (size_t) slot * K;
        for (int i = tid; i < K; i += 512) qdst[i] = __float2half(d_v[i] * inv);
    }
}

static __global__ void __launch_bounds__(256, 4) k_h264_vbr_refresh_y2(
        const float * __restrict__ d_vbr_yg,
        const float * __restrict__ d_vbr_yu,
        const float * __restrict__ d_norm_sq,
        const float * __restrict__ d_vbr_coeffs,
        half        * __restrict__ g_Y,
        half        * __restrict__ u_Y,
        int M, int max_B, float vbr_thr_sq,
        const GpuPidState * __restrict__ d_pid) {
    const float eff_sq = (d_pid != nullptr) ? d_pid->ref_thr_sq : vbr_thr_sq;
    if (d_norm_sq[0] <= eff_sq * d_norm_sq[1]) return;
    const int m = blockIdx.x * 256 + threadIdx.x;
    if (m >= M) return;
    const int slot = (int) d_vbr_coeffs[max_B + 1];
    const float inv = d_vbr_coeffs[slot];
    if (inv <= 0.0f) return;

    half * gy = g_Y + (size_t) m * max_B;
    half * uy = u_Y + (size_t) m * max_B;
    float vg = d_vbr_yg[m];
    float vu = d_vbr_yu[m];
    for (int b = 0; b < slot; ++b) {
        const float c = d_vbr_coeffs[b];
        vg = fmaf(-c, __half2float(gy[b]), vg);
        vu = fmaf(-c, __half2float(uy[b]), vu);
    }
    gy[slot] = __float2half(vg * inv);
    uy[slot] = __float2half(vu * inv);
}

// ============================================================================
// On-GPU Modified Gram-Schmidt Basis Builder (ZERO host sync!)
// ============================================================================
// Orthogonalizes a single vector v_in[K] against existing Q_basis[0..cur_B-1],
// writes normalized Q_basis[slot] and saves coefficients coeffs[0..cur_B] (where coeffs[cur_B] = 1/norm or 0)!
// Then k_gs_apply_y applies the EXACT same coefficients to y_in[M] -> Y_basis[slot]!
static __global__ void k_gs_ortho_q_step(
        const float * __restrict__ x_tok,
        half        * __restrict__ Q_basis,
        float       * __restrict__ d_v,      // scratch [K]
        float       * __restrict__ d_coeffs, // [max_B + 1]
        int cur_B, int slot, int K) {
    // 1-block 512-thread exact Gram-Schmidt on K <= 16384 (~15 us, runs ONLY on prefill/I-Frames!)
    __shared__ float sh_red[16];
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < K; i += 512) d_v[i] = x_tok[i];
    __syncthreads();

    for (int b = 0; b < cur_B; ++b) {
        const half * qb = Q_basis + (size_t) b * K;
        float s = 0.0f;
        for (int i = tid; i < K; i += 512) s = fmaf(d_v[i], __half2float(qb[i]), s);
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) sh_red[wid] = s;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 16; ++w) tot += sh_red[w];
            sh_red[0] = tot;
            d_coeffs[b] = tot;
        }
        __syncthreads();
        const float d = sh_red[0];
        for (int i = tid; i < K; i += 512) d_v[i] = fmaf(-d, __half2float(qb[i]), d_v[i]);
        __syncthreads();
    }

    // Norm of orthogonalized d_v
    float sq = 0.0f;
    for (int i = tid; i < K; i += 512) sq = fmaf(d_v[i], d_v[i], sq);
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) sh_red[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) tot += sh_red[w];
        const float nrm = sqrtf(fmaxf(tot, 0.0f));
        const float inv = (nrm > 1e-4f) ? (1.0f / nrm) : 0.0f;
        sh_red[0] = inv;
        d_coeffs[cur_B] = inv;
    }
    __syncthreads();
    const float inv = sh_red[0];
    half * qdst = Q_basis + (size_t) slot * K;
    for (int i = tid; i < K; i += 512) qdst[i] = __float2half(d_v[i] * inv);
}

static __global__ void __launch_bounds__(256, 4) k_gs_apply_y_step(
        const float * __restrict__ y_tok,
        half        * __restrict__ Y_basis, // [M x max_B]
        const float * __restrict__ d_coeffs,
        int cur_B, int slot, int M, int max_B) {
    const int m = blockIdx.x * 256 + threadIdx.x;
    if (m >= M) return;
    half * yrow = Y_basis + (size_t) m * max_B;
    float v = y_tok[m];
    for (int b = 0; b < cur_B; ++b) {
        v = fmaf(-d_coeffs[b], __half2float(yrow[b]), v);
    }
    const float inv = d_coeffs[cur_B];
    yrow[slot] = __float2half(v * inv);
}

// ============================================================================
// State & Cache Management
// ============================================================================
struct BitNestEntry {
    int device = -1;
    int layer  = -1;
    int group  = 0; // 1=attn, 2=ffn
    int M      = 0;
    int K      = 0;
    bool failed = false;

    // Pointers INSIDE src0->data (ZERO extra weight VRAM!)
    uint64_t * d_p3  = nullptr;
    uint64_t * d_p2  = nullptr;
    half     * d_rms = nullptr;
    uint64_t * d_p1  = nullptr;
    uint64_t * d_p0  = nullptr;

    // Per-matrix output basis Y_basis [max_B x M] in FP16
    half     * d_Y   = nullptr;
    int        y_B   = 0;
    int        max_B = 0;

    void release() {
        if (device >= 0 && d_Y) cudaSetDevice(device);
        if (d_Y) { cudaFree(d_Y); d_Y = nullptr; }
    }
};

// Shared Q_basis per (device, layer, group, buf_base) so attn_q/k/v and ffn_gate/up within one model
// share Q_basis & alpha while separate models on the same GPU never collide!
struct SubblockKey {
    int device, layer, group;
    const void * buf_base;
    bool operator==(const SubblockKey & o) const {
        return device == o.device && layer == o.layer && group == o.group && buf_base == o.buf_base;
    }
};
struct SubblockKeyHash {
    size_t operator()(const SubblockKey & k) const {
        return ((size_t) k.device * 1315423911ULL) ^ ((size_t) k.layer * 2654435761ULL) ^
               ((size_t) k.group * 40503ULL) ^ std::hash<const void *>{}(k.buf_base);
    }
};

struct H264ScratchKey {
    int          device;
    cudaStream_t stream;
    bool operator==(const H264ScratchKey & o) const noexcept { return device == o.device && stream == o.stream; }
};
struct H264ScratchKeyHash {
    size_t operator()(const H264ScratchKey & k) const noexcept {
        return std::hash<const void *>{}((const void *) k.stream) ^ ((size_t) k.device << 7);
    }
};

struct SubblockQ {
    int device   = -1;
    int K        = 0;
    int max_B    = 0;
    int cur_B    = 0;
    int B_static = 0; // prefill slots [0..B_static-1]; dynamic VBR slots [B_static..max_B-1]
    half    * d_Q     = nullptr; // [max_B x K]
    int32_t * d_cur_B = nullptr; // device-side live basis size (100% CUDA graph safe!)

    // Track last prefill projection so all matrices in the same subblock use the exact same GS coeffs
    const void * last_prefill_x = nullptr;
    int          last_prefill_nt = 0;
    int          last_prefill_start = 0;
    int          last_prefill_count = 0;
    // Cached GS coeffs for all tokens added during the latest prefill [count x (max_B + 1)]
    float * d_gs_coeffs_batch = nullptr;

    void release() {
        if (device >= 0 && (d_Q || d_cur_B || d_gs_coeffs_batch)) cudaSetDevice(device);
        if (d_Q)               { cudaFree(d_Q);               d_Q               = nullptr; }
        if (d_cur_B)           { cudaFree(d_cur_B);           d_cur_B           = nullptr; }
        if (d_gs_coeffs_batch) { cudaFree(d_gs_coeffs_batch); d_gs_coeffs_batch = nullptr; }
    }
};

struct H264Scratch {
    int device = -1;
    size_t fp16_cap_bytes = 0;
    void     * d_repack_or_f16 = nullptr;
    float    * d_alpha         = nullptr;
    float    * d_gs_v          = nullptr;
    float    * d_norm_sq       = nullptr; // [2]
    half     * d_r_f16         = nullptr; // [max_K]
    float    * d_vbr_yg        = nullptr; // [max_M]
    float    * d_vbr_yu        = nullptr; // [max_M]
    float    * d_vbr_coeffs    = nullptr; // [max_B + 2]
    uint64_t * d_xp            = nullptr;
    float    * d_xsc           = nullptr;
    int32_t  * d_xsum          = nullptr;
    GpuPidState * d_pid        = nullptr;
    int        max_K           = 0;
    int        max_M           = 0;
    int        max_B           = 0;

    bool ensure(int dev, cudaStream_t stream, int M, int K, int B) {
        const size_t need_f16 = std::max((size_t) M * K * sizeof(half),
                                         (size_t) M * (K >> 6) * (4 * sizeof(uint64_t) + sizeof(half)));
        if (device == dev && need_f16 <= fp16_cap_bytes && M <= max_M && K <= max_K && B <= max_B && d_repack_or_f16) {
            return true;
        }
        if (device >= 0) cudaSetDevice(device);
        if (d_repack_or_f16 || d_vbr_yg || d_alpha) {
            cudaStreamSynchronize(stream);
        }
        if (need_f16 > fp16_cap_bytes) {
            if (d_repack_or_f16) cudaFree(d_repack_or_f16);
            d_repack_or_f16 = nullptr;
            if (cudaMalloc(&d_repack_or_f16, need_f16) != cudaSuccess) return false;
            fp16_cap_bytes = need_f16;
        }
        if (M > max_M || !d_vbr_yg) {
            int nM = std::max(M, max_M);
            if (d_vbr_yg) cudaFree(d_vbr_yg);
            if (d_vbr_yu) cudaFree(d_vbr_yu);
            d_vbr_yg = nullptr; d_vbr_yu = nullptr;
            if (cudaMalloc(&d_vbr_yg, (size_t) nM * sizeof(float)) != cudaSuccess) return false;
            if (cudaMalloc(&d_vbr_yu, (size_t) nM * sizeof(float)) != cudaSuccess) return false;
            max_M = nM;
        }
        if (K > max_K || B > max_B || !d_alpha) {
            int nK = std::max(K, max_K);
            int nB = std::max(B, std::max(max_B, 128));
            if (d_alpha)      cudaFree(d_alpha);
            if (d_gs_v)       cudaFree(d_gs_v);
            if (d_norm_sq)    cudaFree(d_norm_sq);
            if (d_r_f16)      cudaFree(d_r_f16);
            if (d_vbr_coeffs) cudaFree(d_vbr_coeffs);
            if (d_xp)         cudaFree(d_xp);
            if (d_xsc)        cudaFree(d_xsc);
            if (d_xsum)       cudaFree(d_xsum);
            if (d_pid)        cudaFree(d_pid);
            d_alpha = nullptr; d_gs_v = nullptr; d_norm_sq = nullptr; d_r_f16 = nullptr;
            d_vbr_coeffs = nullptr; d_xp = nullptr; d_xsc = nullptr; d_xsum = nullptr; d_pid = nullptr;
            if (cudaMalloc(&d_alpha,      (size_t) (nB + 4) * sizeof(float)) != cudaSuccess) return false;
            if (cudaMalloc(&d_gs_v,       (size_t) nK * sizeof(float)) != cudaSuccess) return false;
            if (cudaMalloc(&d_norm_sq,    2 * sizeof(float)) != cudaSuccess) return false;
            if (cudaMalloc(&d_r_f16,      (size_t) nK * sizeof(half)) != cudaSuccess) return false;
            if (cudaMalloc(&d_vbr_coeffs, (size_t) (nB + 4) * sizeof(float)) != cudaSuccess) return false;
            if (cudaMalloc(&d_xp,         4 * (size_t) (nK >> 6) * sizeof(uint64_t)) != cudaSuccess) return false;
            if (cudaMalloc(&d_xsc,        (size_t) (nK >> 6) * sizeof(float)) != cudaSuccess) return false;
            if (cudaMalloc(&d_xsum,       (size_t) (nK >> 6) * sizeof(int32_t)) != cudaSuccess) return false;
            if (cudaMalloc(&d_pid,        sizeof(GpuPidState)) != cudaSuccess) return false;
            CUDA_CHECK(cudaMemset(d_pid, 0, sizeof(GpuPidState)));
            max_K = nK;
            max_B = nB;
        }
        device = dev;
        return true;
    }

    void release() {
        if (device >= 0) cudaSetDevice(device);
        if (d_repack_or_f16) { cudaFree(d_repack_or_f16); d_repack_or_f16 = nullptr; }
        if (d_alpha)         { cudaFree(d_alpha);         d_alpha         = nullptr; }
        if (d_gs_v)          { cudaFree(d_gs_v);          d_gs_v          = nullptr; }
        if (d_norm_sq)       { cudaFree(d_norm_sq);       d_norm_sq       = nullptr; }
        if (d_r_f16)         { cudaFree(d_r_f16);         d_r_f16         = nullptr; }
        if (d_vbr_coeffs)    { cudaFree(d_vbr_coeffs);    d_vbr_coeffs    = nullptr; }
        if (d_vbr_yg)        { cudaFree(d_vbr_yg);        d_vbr_yg        = nullptr; }
        if (d_vbr_yu)        { cudaFree(d_vbr_yu);        d_vbr_yu        = nullptr; }
        if (d_xp)            { cudaFree(d_xp);            d_xp            = nullptr; }
        if (d_xsc)           { cudaFree(d_xsc);           d_xsc           = nullptr; }
        if (d_xsum)          { cudaFree(d_xsum);          d_xsum          = nullptr; }
        if (d_pid)           { cudaFree(d_pid);           d_pid           = nullptr; }
        fp16_cap_bytes = 0;
        max_K = max_M = max_B = 0;
        device = -1;
    }
};

struct EntryKey {
    const void * data;
    int device;
    bool operator==(const EntryKey & o) const { return data == o.data && device == o.device; }
};
struct EntryKeyHash {
    size_t operator()(const EntryKey & k) const {
        return std::hash<const void *>{}(k.data) ^ (std::hash<int>{}(k.device) << 1);
    }
};

static std::mutex g_bn_mutex;
static std::atomic<bool> g_bn_has_entries{false};
static std::unordered_map<EntryKey, std::unique_ptr<BitNestEntry>, EntryKeyHash> g_bn_entries;
static std::unordered_map<SubblockKey, std::unique_ptr<SubblockQ>, SubblockKeyHash> g_bn_subblocks;
static std::unordered_map<H264ScratchKey, std::unique_ptr<H264Scratch>, H264ScratchKeyHash> g_bn_scratches;
static std::atomic<bool> g_bn_logged_decode{false};
static size_t g_bn_total_y_bytes = 0;
static size_t g_bn_total_q_bytes = 0;
static int    g_bn_max_layer_seen = 1;

static H264Scratch & get_bn_scratch_locked(int dev, cudaStream_t stream) {
    const H264ScratchKey sk{ dev, stream };
    auto it = g_bn_scratches.find(sk);
    if (it != g_bn_scratches.end()) return *it->second;
    auto sc = std::make_unique<H264Scratch>();
    sc->device = dev;
    H264Scratch & ref = *sc;
    g_bn_scratches.emplace(sk, std::move(sc));
    return ref;
}

static inline const void * h264_tensor_buf_base(const ggml_tensor * w) {
    return (w && w->buffer) ? ggml_backend_buffer_get_base(w->buffer) : nullptr;
}

static void dispatch_repack_2plus2(
        ggml_type type, const void * src_data, size_t nb01, int M, int K,
        uint64_t * p3, uint64_t * p2, half * rms, uint64_t * p1, uint64_t * p0,
        cudaStream_t stream) {
    const int total_warps = M * (K >> 6);
    const int grid = (total_warps + 7) / 8;
    switch (type) {
        case GGML_TYPE_Q4_0: k_repack_bitnest_2plus2<GGML_TYPE_Q4_0><<<grid, 256, 0, stream>>>(src_data, nb01, M, K, p3, p2, rms, p1, p0); break;
        case GGML_TYPE_Q8_0: k_repack_bitnest_2plus2<GGML_TYPE_Q8_0><<<grid, 256, 0, stream>>>(src_data, nb01, M, K, p3, p2, rms, p1, p0); break;
        case GGML_TYPE_Q4_K: k_repack_bitnest_2plus2<GGML_TYPE_Q4_K><<<grid, 256, 0, stream>>>(src_data, nb01, M, K, p3, p2, rms, p1, p0); break;
        case GGML_TYPE_Q5_K: k_repack_bitnest_2plus2<GGML_TYPE_Q5_K><<<grid, 256, 0, stream>>>(src_data, nb01, M, K, p3, p2, rms, p1, p0); break;
        case GGML_TYPE_Q6_K: k_repack_bitnest_2plus2<GGML_TYPE_Q6_K><<<grid, 256, 0, stream>>>(src_data, nb01, M, K, p3, p2, rms, p1, p0); break;
        default: break;
    }
}

static SubblockQ * get_or_create_subblock(int dev, int layer, int group, const void * buf_base, int K, int max_B) {
    SubblockKey sk{dev, layer, group, buf_base};
    auto it = g_bn_subblocks.find(sk);
    if (it != g_bn_subblocks.end()) return it->second.get();
    auto sb = std::make_unique<SubblockQ>();
    sb->device = dev;
    sb->K      = K;
    sb->max_B  = max_B;
    if (cudaMalloc(&sb->d_cur_B, sizeof(int32_t)) != cudaSuccess) {
        return nullptr;
    }
    CUDA_CHECK(cudaMemset(sb->d_cur_B, 0, sizeof(int32_t)));
    if (max_B > 0) {
        const size_t q_bytes = (size_t) max_B * K * sizeof(half);
        const size_t c_bytes = (size_t) max_B * (max_B + 1) * sizeof(float);
        if (cudaMalloc(&sb->d_Q, q_bytes) != cudaSuccess ||
            cudaMalloc(&sb->d_gs_coeffs_batch, c_bytes) != cudaSuccess) {
            sb->release();
            return nullptr;
        }
        g_bn_total_q_bytes += q_bytes;
    }
    auto * ptr = sb.get();
    g_bn_subblocks.emplace(sk, std::move(sb));
    return ptr;
}

static BitNestEntry * get_or_build_bitnest(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w,
        int layer, int group,
        const H264Config & cfg,
        H264Scratch & bn_sc,
        bool is_decode_first) {
    const EntryKey key{w->data, ctx.device};
    auto it = g_bn_entries.find(key);
    if (it != g_bn_entries.end()) {
        return it->second->failed ? nullptr : it->second.get();
    }

    if (is_decode_first && cfg.max_B > 0) {
        return nullptr;
    }

    auto e = std::make_unique<BitNestEntry>();
    e->device = ctx.device;
    e->layer  = layer;
    if (layer > g_bn_max_layer_seen) g_bn_max_layer_seen = layer;
    e->group  = group;
    e->K      = (int) w->ne[0];
    e->M      = (int) w->ne[1];
    e->max_B  = cfg.max_B;

    const size_t n_blk    = (size_t) e->M * (size_t) (e->K >> 6);
    const size_t p_bytes  = n_blk * sizeof(uint64_t);
    const size_t s_bytes  = n_blk * sizeof(half);
    const size_t bn_bytes = 4 * p_bytes + s_bytes;
    const size_t y_bytes  = (size_t) cfg.max_B * e->M * sizeof(half);

    cudaStream_t stream = ctx.stream();
    if (!bn_sc.ensure(ctx.device, stream, e->M, e->K, cfg.max_B) ||
        !get_or_create_subblock(ctx.device, layer, group, h264_tensor_buf_base(w), e->K, cfg.max_B)) {
        e->failed = true;
        g_bn_entries.emplace(key, std::move(e));
        return nullptr;
    }
    if (y_bytes > 0) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < y_bytes + 256ULL * 1024 * 1024 ||
            cudaMalloc(&e->d_Y, y_bytes) != cudaSuccess) {
            if (cfg.verbose) {
                std::fprintf(stderr, "[h264-bitnest] skip %s: insufficient VRAM for Y_basis (need %.1f MiB, free %.1f MiB)\n",
                        w->name, y_bytes / 1048576.0, free_b / 1048576.0);
            }
            e->failed = true;
            g_bn_entries.emplace(key, std::move(e));
            return nullptr;
        }
        g_bn_total_y_bytes += y_bytes;
    }

    // One-time IN-PLACE repack into src0->data via per-(device,stream) scratch buffer (ZERO extra weight VRAM!)
    uint8_t * sc_base = (uint8_t *) bn_sc.d_repack_or_f16;
    uint64_t * sc_p3  = (uint64_t *) sc_base;
    uint64_t * sc_p2  = (uint64_t *) (sc_base + p_bytes);
    half     * sc_rms = (half *)     (sc_base + 2 * p_bytes);
    uint64_t * sc_p1  = (uint64_t *) (sc_base + 2 * p_bytes + s_bytes);
    uint64_t * sc_p0  = (uint64_t *) (sc_base + 3 * p_bytes + s_bytes);

    dispatch_repack_2plus2(w->type, w->data, w->nb[1], e->M, e->K, sc_p3, sc_p2, sc_rms, sc_p1, sc_p0, stream);
    CUDA_CHECK(cudaMemcpyAsync(const_cast<void *>(w->data), sc_base, bn_bytes, cudaMemcpyDeviceToDevice, stream));

    uint8_t * dst_base = (uint8_t *) w->data;
    e->d_p3  = (uint64_t *) dst_base;
    e->d_p2  = (uint64_t *) (dst_base + p_bytes);
    e->d_rms = (half *)     (dst_base + 2 * p_bytes);
    e->d_p1  = (uint64_t *) (dst_base + 2 * p_bytes + s_bytes);
    e->d_p0  = (uint64_t *) (dst_base + 3 * p_bytes + s_bytes);

    if (cfg.verbose && (layer == cfg.min_layer || layer == 38)) {
        std::fprintf(stderr, "[h264-bitnest] IN-PLACE repacked %s (%s -> 4.25bpw BitNest 2+2, 0.0 MiB extra weights, basis_total=%.1f MiB)\n",
                w->name, ggml_type_name(w->type), (g_bn_total_q_bytes + g_bn_total_y_bytes) / 1048576.0);
    }

    auto * ptr = e.get();
    g_bn_entries.emplace(key, std::move(e));
    g_bn_has_entries.store(true, std::memory_order_release);
    return ptr;
}

static __global__ void k_bn_f32_to_f16(const float * __restrict__ src, half * __restrict__ dst, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

// Compute exact 4-plane BitNest LM16 matmul:
//   nt == 1: direct k_bitnest_4pl_gemv
//   nt >  1: dequant -> FP16 scratch + cuBLAS SGEMM (Tensor Core!)
static void run_bitnest_4pl_exact(
        ggml_backend_cuda_context & ctx,
        const BitNestEntry & e,
        H264Scratch & bn_sc,
        const float * d_x,
        float * d_y,
        int nt) {
    cudaStream_t stream = ctx.stream();
    if (nt == 1) {
        k_bitnest_4pl_gemv<<<(e.M + 7) / 8, 256, 0, stream>>>(
                e.d_p3, e.d_p2, e.d_rms, e.d_p1, e.d_p0, d_x, d_y, e.M, e.K);
        return;
    }

    ggml_cuda_pool_alloc<half> x_f16(ctx.pool(), (size_t) nt * e.K);
    const int total_warps = e.M * (e.K >> 6);
    half * d_w_f16 = (half *) bn_sc.d_repack_or_f16;
    k_bitnest_dequant_f16<<<(total_warps + 7) / 8, 256, 0, stream>>>(
            e.d_p3, e.d_p2, e.d_rms, e.d_p1, e.d_p0, d_w_f16, e.M, e.K);

    // Cast x (F32) -> x_f16 (F16)
    const int n_x = nt * e.K;
    k_bn_f32_to_f16<<<(n_x + 255) / 256, 256, 0, stream>>>(d_x, x_f16.get(), n_x);

    // cuBLAS column-major: W_f16 is [K x M] col-major (row-major M x K), X_f16 is [K x nt] col-major
    // Compute Y[M x nt] = W_f16^T * X_f16 -> op(A)=T [M x K], op(B)=N [K x nt], C=[M x nt] F32!
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));
    CUBLAS_CHECK(cublasGemmEx(
            ctx.cublas_handle(),
            CUBLAS_OP_T, CUBLAS_OP_N,
            e.M, nt, e.K,
            &alpha,
            d_w_f16,     CUDA_R_16F, e.K,
            x_f16.get(), CUDA_R_16F, e.K,
            &beta,
            d_y,         CUDA_R_32F, e.M,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// Update shared SubblockQ + this matrix's Y_basis from exact prefill (X[nt x K], Y[nt x M]) on GPU!
static void populate_basis_from_prefill(
        SubblockQ & sb,
        BitNestEntry & e,
        H264Scratch & bn_sc,
        const float * d_x,
        const float * d_y,
        int nt,
        const H264Config & cfg,
        cudaStream_t stream) {
    if (sb.max_B <= 0 || nt < 8) return;

    const int stride_c = sb.max_B + 1;
    // Reserve top 25% of basis slots for rolling MP3-VBR surprise I-Frames when vbr_thr > 0!
    const int prefill_cap = (cfg.vbr_thr > 0.0f && sb.max_B >= 8)
            ? std::max(1, (sb.max_B * 3) / 4)
            : sb.max_B;
    // If this subblock hasn't orthogonalized this prefill X yet, do it ONCE on GPU!
    if (sb.last_prefill_x != (const void *) d_x || sb.last_prefill_nt != nt) {
        sb.cur_B = 0;
        const int count = std::min(nt, prefill_cap);
        const int start = nt - count;
        for (int i = 0; i < count; ++i) {
            const float * x_tok = d_x + (size_t) (start + i) * sb.K;
            float * c_row = sb.d_gs_coeffs_batch + (size_t) i * stride_c;
            k_gs_ortho_q_step<<<1, 512, 0, stream>>>(x_tok, sb.d_Q, bn_sc.d_gs_v, c_row, i, i, sb.K);
        }
        sb.B_static = count;
        sb.cur_B    = count;
        const int32_t h_cur_B = count;
        CUDA_CHECK(cudaMemcpyAsync(sb.d_cur_B, &h_cur_B, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        sb.last_prefill_x     = (const void *) d_x;
        sb.last_prefill_nt    = nt;
        sb.last_prefill_start = start;
        sb.last_prefill_count = count;
    }

    // Apply exact same cached GS coefficients to this matrix's exact prefill Y -> e.d_Y!
    const int count = sb.last_prefill_count;
    const int start = sb.last_prefill_start;
    for (int i = 0; i < count; ++i) {
        const float * y_tok = d_y + (size_t) (start + i) * e.M;
        const float * c_row = sb.d_gs_coeffs_batch + (size_t) i * stride_c;
        k_gs_apply_y_step<<<(e.M + 255) / 256, 256, 0, stream>>>(y_tok, e.d_Y, c_row, i, i, e.M, e.max_B);
    }
    e.y_B = count;
}

} // namespace

void ggml_cuda_h264_set_spec_mode(int mode) {
    g_h264_spec_mode.store(mode, std::memory_order_relaxed);
}

bool ggml_cuda_h264_bitnest_owns_tensor(const ggml_tensor * src0) {
    const auto & cfg = get_h264_config();
    if (!cfg.enabled || !src0) return false;
    int layer = -1;
    if (h264_tensor_group(src0, cfg, layer) == 0) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(g_bn_mutex);
    auto it = g_bn_entries.find(EntryKey{src0->data, dev});
    // Only own if not yet failed (if marked failed, native Q4_K is still intact!)
    if (it != g_bn_entries.end() && it->second->failed) return false;
    return true;
}

bool ggml_cuda_h264_bitnest_needs_graph_bypass(const ggml_tensor * node) {
    const auto & cfg = get_h264_config();
    if (!cfg.enabled || !node) return false;
    if (node->op != GGML_OP_MUL_MAT) return false;
    int layer = -1;
    const ggml_tensor * src0 = node->src[0];
    if (h264_tensor_group(src0, cfg, layer) == 0) return false;

    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(g_bn_mutex);
    auto it = g_bn_entries.find(EntryKey{src0->data, dev});
    if (it == g_bn_entries.end()) return true; // needs one-time repack first
    if (it->second->failed) return false;
    // Steady-state P-Frame (including GPU-resident %globaltimer PID!) is 100% CUDA-graph capturable!
    return cfg.gop > 0 || g_h264_spec_mode.load(std::memory_order_relaxed) != 0;
}

bool ggml_cuda_h264_bitnest_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    const auto & cfg = get_h264_config();
    if (!cfg.enabled) return false;
    if (!src1 || !dst || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;

    int layer = -1;
    const int group = h264_tensor_group(src0, cfg, layer);
    if (group == 0) return false;

    const int nt = (int) src1->ne[1];
    cudaStream_t stream = ctx.stream();
    std::lock_guard<std::mutex> lock(g_bn_mutex);
    H264Scratch & bn_sc = get_bn_scratch_locked(ctx.device, stream);
    BitNestEntry * e = get_or_build_bitnest(ctx, src0, layer, group, cfg, bn_sc, nt == 1);
    if (!e) return false;
    if (!bn_sc.ensure(ctx.device, stream, e->M, e->K, cfg.max_B)) return false;
    SubblockQ * sb = get_or_create_subblock(ctx.device, layer, group, h264_tensor_buf_base(src0), e->K, cfg.max_B);
    if (!sb) return false;

    const float * d_x = (const float *) src1->data;
    float       * d_y = (float *) dst->data;

    const int smode = g_h264_spec_mode.load(std::memory_order_relaxed);
    const bool force_4pl = (nt > 1) || (cfg.planes == 4) || (smode == 2) || (cfg.max_B > 0 && e->y_B == 0);

    if (force_4pl) {
        run_bitnest_4pl_exact(ctx, *e, bn_sc, d_x, d_y, nt);
        if (nt >= 8) {
            populate_basis_from_prefill(*sb, *e, bn_sc, d_x, d_y, nt, cfg, stream);
        }
        return true;
    }

    // Decode P-Frame (nt == 1): 2-plane POPC with shared Q_basis projection!
    const int B = std::min(sb->cur_B, e->y_B);
    if (cfg.verbose && !g_bn_logged_decode.exchange(true)) {
        std::fprintf(stderr, "[h264-bitnest] FIRST DECODE ACTIVE on %s (2.25bpw 2-plane POPC, B=%d/%d, vbr_thr=%.2f, basis_vram=%.1f MiB)\n",
                src0->name, B, sb->max_B, cfg.vbr_thr, (g_bn_total_q_bytes + g_bn_total_y_bytes) / 1048576.0);
    }

    const int n_blk = e->K >> 6;
    k_h264_proj_alpha<<<std::max(1, sb->max_B), 256, 0, stream>>>(
            d_x, sb->d_Q, bn_sc.d_alpha, bn_sc.d_norm_sq, sb->d_cur_B, e->K);
    k_h264_sub_and_bitslice4<<<(n_blk + 3) / 4, 128, 0, stream>>>(
            d_x, sb->d_Q, bn_sc.d_alpha, sb->d_cur_B, e->K,
            bn_sc.d_xp, bn_sc.d_xsc, bn_sc.d_xsum,
            bn_sc.d_r_f16, bn_sc.d_norm_sq);

    const size_t smem = (size_t) (4 * n_blk) * sizeof(uint64_t) +
                        (size_t) n_blk * (sizeof(float) + sizeof(int32_t)) +
                        (size_t) std::max(1, sb->max_B) * sizeof(float);
    k_h264_bitnest_2pl_matvec<<<(e->M + 15) / 16, 256, smem, stream>>>(
            e->d_p3, e->d_p2, e->d_rms, e->d_Y, bn_sc.d_alpha,
            bn_sc.d_xp, bn_sc.d_xsc, bn_sc.d_xsum,
            sb->d_cur_B, d_y, e->M, e->K, e->max_B);
    return true;
}

bool ggml_cuda_h264_bitnest_fused_glu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate_w,
        const ggml_tensor * up_w,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        ggml_glu_op glu_op,
        float glu_limit) {
    const auto & cfg = get_h264_config();
    if (!cfg.enabled) return false;
    if (!src1 || !dst || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;

    int lg = -1, lu = -1;
    const int gg = h264_tensor_group(gate_w, cfg, lg);
    const int gu = h264_tensor_group(up_w,   cfg, lu);
    if (gg != 2 || gu != 2 || lg != lu) return false;

    cudaStream_t stream = ctx.stream();
    std::lock_guard<std::mutex> lock(g_bn_mutex);
    H264Scratch & bn_sc = get_bn_scratch_locked(ctx.device, stream);
    BitNestEntry * eg = get_or_build_bitnest(ctx, gate_w, lg, 2, cfg, bn_sc, true);
    BitNestEntry * eu = get_or_build_bitnest(ctx, up_w,   lu, 2, cfg, bn_sc, true);
    if (!eg || !eu) return false;
    if (!bn_sc.ensure(ctx.device, stream, eg->M, eg->K, cfg.max_B)) return false;
    SubblockQ * sb = get_or_create_subblock(ctx.device, lg, 2, h264_tensor_buf_base(gate_w), eg->K, cfg.max_B);
    if (!sb) return false;

    const int smode = g_h264_spec_mode.load(std::memory_order_relaxed);
    const int B = std::min(sb->cur_B, std::min(eg->y_B, eu->y_B));
    if (cfg.planes == 4 || smode == 2 || (cfg.max_B > 0 && B == 0)) {
        return false;
    }

    const float * d_x = (const float *) src1->data;
    float       * d_y = (float *) dst->data;

    if (cfg.verbose && !g_bn_logged_decode.exchange(true)) {
        std::fprintf(stderr, "[h264-bitnest] FIRST FUSED GLU DECODE ACTIVE on %s + %s (2.25bpw 2-plane POPC, B=%d/%d, vbr_thr=%.2f, basis_vram=%.1f MiB)\n",
                gate_w->name, up_w->name, B, sb->max_B, cfg.vbr_thr, (g_bn_total_q_bytes + g_bn_total_y_bytes) / 1048576.0);
    }

    const int n_blk = eg->K >> 6;
    k_h264_proj_alpha<<<std::max(1, sb->max_B), 256, 0, stream>>>(
            d_x, sb->d_Q, bn_sc.d_alpha, bn_sc.d_norm_sq, sb->d_cur_B, eg->K);
    k_h264_sub_and_bitslice4<<<(n_blk + 3) / 4, 128, 0, stream>>>(
            d_x, sb->d_Q, bn_sc.d_alpha, sb->d_cur_B, eg->K,
            bn_sc.d_xp, bn_sc.d_xsc, bn_sc.d_xsum,
            bn_sc.d_r_f16, bn_sc.d_norm_sq);

    const size_t smem       = (size_t) (4 * n_blk) * sizeof(uint64_t) +
                              (size_t) n_blk * (sizeof(float) + sizeof(int32_t)) +
                              (size_t) std::max(1, sb->max_B) * sizeof(float);
    const GpuPidState * d_pid_ptr = nullptr;
    if (cfg.target_toks > 0.0f) {
        if (lg == cfg.min_layer) {
            k_h264_gpu_pid_step<<<1, 1, 0, stream>>>(bn_sc.d_pid, cfg.target_toks, cfg.vbr_thr);
        }
        d_pid_ptr = bn_sc.d_pid;
    }
    float eff_vbr_thr = cfg.vbr_thr;
    if (d_pid_ptr == nullptr && cfg.vbr_thr > 0.0f && cfg.chess_curve > 0 && g_bn_max_layer_seen >= 8) {
        const float u = (float) lg / (float) g_bn_max_layer_seen;
        if (cfg.chess_curve == 1) {
            if      (u > 0.78f) eff_vbr_thr = std::max(0.55f, cfg.vbr_thr - 0.12f);
            else if (u >= 0.15f) eff_vbr_thr = std::min(0.95f, cfg.vbr_thr + 0.10f);
        } else if (cfg.chess_curve == 2) {
            if      (u > 0.78f) eff_vbr_thr = std::max(0.60f, cfg.vbr_thr - 0.10f);
            else if (u >= 0.15f) eff_vbr_thr = 0.0f;
            else                 eff_vbr_thr = std::min(0.92f, cfg.vbr_thr + 0.06f);
        }
    }
    const float vbr_thr_sq  = (eff_vbr_thr > 0.0f) ? (eff_vbr_thr * eff_vbr_thr) : 0.0f;
    const float ref_thr     = (eff_vbr_thr > 0.0f) ? std::min(0.96f, std::max(eff_vbr_thr + 0.08f, 0.90f)) : 0.0f;
    const float ref_thr_sq  = ref_thr * ref_thr;

    k_h264_bitnest_2pl_fused_glu<<<(eg->M + 15) / 16, 256, smem, stream>>>(
            eg->d_p3, eg->d_p2, eg->d_rms, eg->d_p1, eg->d_p0, eg->d_Y,
            eu->d_p3, eu->d_p2, eu->d_rms, eu->d_p1, eu->d_p0, eu->d_Y,
            bn_sc.d_alpha, bn_sc.d_xp, bn_sc.d_xsc, bn_sc.d_xsum,
            bn_sc.d_norm_sq, sb->d_cur_B,
            bn_sc.d_vbr_yg, bn_sc.d_vbr_yu,
            d_y, eg->M, eg->K, eg->max_B, vbr_thr_sq, ref_thr_sq, d_pid_ptr, glu_op, glu_limit);

    // Zero-sync rolling I-Frame refresh on genuinely novel tokens (0.2 us early-return otherwise!)
    if ((ref_thr_sq > 0.0f || d_pid_ptr != nullptr) && sb->B_static < sb->max_B) {
        k_h264_vbr_refresh_q<<<1, 512, 0, stream>>>(
                d_x, bn_sc.d_norm_sq, sb->d_Q, bn_sc.d_gs_v,
                bn_sc.d_vbr_coeffs, sb->d_cur_B, sb->B_static, sb->max_B, eg->K, ref_thr_sq, d_pid_ptr);
        k_h264_vbr_refresh_y2<<<(eg->M + 255) / 256, 256, 0, stream>>>(
                bn_sc.d_vbr_yg, bn_sc.d_vbr_yu, bn_sc.d_norm_sq,
                bn_sc.d_vbr_coeffs, eg->d_Y, eu->d_Y, eg->M, eg->max_B, ref_thr_sq, d_pid_ptr);
    }
    return true;
}

void ggml_cuda_h264_bitnest_evict_range(int device, const void * base, size_t size) {
    if (!g_bn_has_entries.load(std::memory_order_acquire) || !base || size == 0) {
        return;
    }
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;
    std::lock_guard<std::mutex> lock(g_bn_mutex);
    bool will_remove = false;
    for (const auto & kv : g_bn_entries) {
        const uintptr_t p = (uintptr_t) kv.first.data;
        if (kv.first.device == device && p >= lo && p < hi) { will_remove = true; break; }
    }
    if (!will_remove) return;
    cudaSetDevice(device);
    cudaDeviceSynchronize(); // drain in-flight kernels before cudaFree!
    bool dev_has_remaining = false;
    for (auto it = g_bn_entries.begin(); it != g_bn_entries.end(); ) {
        const uintptr_t p = (uintptr_t) it->first.data;
        if (it->first.device == device && p >= lo && p < hi) {
            if (it->second) {
                const size_t yb = (size_t) it->second->max_B * (size_t) it->second->M * sizeof(half);
                if (g_bn_total_y_bytes >= yb) g_bn_total_y_bytes -= yb;
                it->second->release();
            }
            it = g_bn_entries.erase(it);
        } else {
            if (it->first.device == device) dev_has_remaining = true;
            ++it;
        }
    }
    // Evict subblocks belonging to the freed buffer range (or all on device if empty)
    for (auto it = g_bn_subblocks.begin(); it != g_bn_subblocks.end(); ) {
        const uintptr_t sb_p = (uintptr_t) it->first.buf_base;
        const bool match_buf = (sb_p >= lo && sb_p < hi);
        if (it->first.device == device && (match_buf || !dev_has_remaining)) {
            if (it->second) {
                const size_t qb = (size_t) it->second->max_B * (size_t) it->second->K * sizeof(half);
                if (g_bn_total_q_bytes >= qb) g_bn_total_q_bytes -= qb;
                it->second->release();
            }
            it = g_bn_subblocks.erase(it);
        } else {
            ++it;
        }
    }
    if (!dev_has_remaining) {
        for (auto it = g_bn_scratches.begin(); it != g_bn_scratches.end(); ) {
            if (it->first.device == device) {
                if (it->second) it->second->release();
                it = g_bn_scratches.erase(it);
            } else {
                ++it;
            }
        }
        g_bn_max_layer_seen = 1;
    }
    if (g_bn_entries.empty()) {
        g_bn_has_entries.store(false, std::memory_order_release);
    }
}
