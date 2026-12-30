#include "kv-simhash.cuh"
#include "fattn-common.cuh"
#include "fattn.cuh"

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_kv_simhash_enabled() {
    return false;
}

void ggml_cuda_kv_simhash_on_set_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
}

bool ggml_cuda_kv_simhash_prepare(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst,
        ggml_tensor & simhash_dst,
        ggml_tensor & simhash_kv_rows,
        ggml_tensor & simhash_mask) {
    GGML_UNUSED_VARS(ctx, dst, simhash_dst, simhash_kv_rows, simhash_mask);
    return false;
}

void ggml_cuda_kv_simhash_evict_range(int device, const void * base, size_t size) {
    GGML_UNUSED_VARS(device, base, size);
}

#else // NVIDIA CUDA (32-lane warps)

#include <algorithm>
#include <atomic>
#include <climits>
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

constexpr int SIMHASH_N_PINNED_FIRST = 4;
constexpr int SIMHASH_MAX_BLOCKS     = 32;

struct SimhashConfig {
    bool  enabled           = false;
    bool  verbose           = false;
    bool  test_pass_through = false;
    float keep_frac         = 0.25f;
    int   min_kv            = 1024;
    int   local_window      = 64;
    int   min_keep          = 256;
    int   rope_force        = -1; // -1 = auto, 0 = norm/unrotated, 1 = split-half NeoX
};

// Strict locale-independent decimal parser; rejects trailing garbage and comma decimals.
static float simhash_parse_f32_c(const char * s, float def) {
    if (!s || !*s) return def;
    while (*s == ' ' || *s == '\t') ++s;
    bool neg = false;
    if (*s == '-') { neg = true; ++s; }
    else if (*s == '+') { ++s; }
    double val = 0.0, frac = 0.1;
    bool in_frac = false, any = false;
    for (; *s; ++s) {
        if (*s >= '0' && *s <= '9') {
            any = true;
            if (!in_frac) val = val * 10.0 + (*s - '0');
            else { val += (*s - '0') * frac; frac *= 0.1; }
        } else if (*s == '.' && !in_frac) {
            in_frac = true;
        } else {
            break;
        }
    }
    while (*s == ' ' || *s == '\t') ++s;
    if (!any || *s != '\0') return def;
    return (float) (neg ? -val : val);
}

static const SimhashConfig & get_simhash_config() {
    static const SimhashConfig cfg = []() {
        SimhashConfig c;
        if (const char * s = std::getenv("BEL_KV_SIMHASH"))         c.enabled = std::atoi(s) != 0;
        if (const char * s = std::getenv("BEL_KV_SIMHASH_VERBOSE")) c.verbose = std::atoi(s) != 0;
        // BEL_KV_SIMHASH_DET is kept as a compatibility knob; prefix-sum compaction is always deterministic.
        if (const char * s = std::getenv("BEL_KV_SIMHASH_TEST_PASS_THROUGH")) {
            c.test_pass_through = std::atoi(s) != 0;
        }
        if (const char * s = std::getenv("BEL_KV_SIMHASH_KEEP")) {
            const float f = simhash_parse_f32_c(s, c.keep_frac);
            if (f > 0.02f && f <= 1.0f) c.keep_frac = f;
        }
        if (const char * s = std::getenv("BEL_KV_SIMHASH_MIN_KV")) {
            const int v = std::atoi(s);
            if (v >= 128) c.min_kv = v;
        }
        if (const char * s = std::getenv("BEL_KV_SIMHASH_LOCAL")) {
            const int v = std::atoi(s);
            if (v >= 8 && v <= 4096) c.local_window = v;
        }
        if (const char * s = std::getenv("BEL_KV_SIMHASH_MIN_KEEP")) {
            const int v = std::atoi(s);
            if (v >= 128) c.min_keep = v;
        }
        if (const char * s = std::getenv("BEL_KV_SIMHASH_ROPE")) {
            if (std::strcmp(s, "neox") == 0)      c.rope_force = 1;
            else if (std::strcmp(s, "norm") == 0) c.rope_force = 0;
        }
        return c;
    }();
    return cfg;
}

static inline bool simhash_device_supported(int device) {
    const int cc = ggml_cuda_info().devices[device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING && turing_mma_available(cc);
}

struct SimhashMeta {
    uint64_t qcard[64];
    int      blk_hist[SIMHASH_MAX_BLOCKS][65];
    int      blk_valid[SIMHASH_MAX_BLOCKS];
    int      blk_pinned[SIMHASH_MAX_BLOCKS];
    int      blk_gt_off[SIMHASH_MAX_BLOCKS];
    int      blk_eq_take[SIMHASH_MAX_BLOCKS];
    int      blk_eq_off[SIMHASH_MAX_BLOCKS];
    int      last_valid;
    int      n_valid;
    int      pin_first_end; // exclusive upper bound for the first SIMHASH_N_PINNED_FIRST valid tokens
    int      local_start;   // inclusive lower bound for the last local_window valid tokens
    int      grid_mb;
    int      thr;
    int      pass_through;
    int      total_out;
};

// Map card bit b to a low-frequency / unrotated channel in [0 .. hd - 1]:
//   hd == 64  (32 bits): NeoX split-half -> [16..31, 48..63]; normal/NoPE -> [32..63]
//   hd == 128 (64 bits): NeoX split-half -> [32..63, 96..127]; normal/NoPE -> [64..127]
//   hd == 256 (64 bits): NeoX split-half -> [96..127, 224..255]; normal/NoPE -> [192..255]
__device__ __forceinline__ int simhash_dim_index(int b, int hd, bool split_half) {
    if (hd == 64) {
        if (split_half) {
            return (b < 16) ? (16 + b) : (48 + (b - 16));
        }
        return 32 + b;
    }
    if (hd == 128) {
        if (split_half) {
            return (b < 32) ? (32 + b) : (96 + (b - 32));
        }
        return 64 + b;
    }
    if (split_half) {
        return (b < 32) ? (96 + b) : (224 + (b - 32));
    }
    return 192 + b;
}

static __global__ void k_simhash_compute_kbar(
        const float * __restrict__ src,
        float       * __restrict__ kbar,
        int64_t D, int64_t nt, int64_t s01) {
    const int64_t d = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const int64_t t0 = (nt > 8) ? SIMHASH_N_PINNED_FIRST : 0;
    const float inv_n = 1.0f / (float) (nt - t0);
    float sum = 0.0f;
    for (int64_t t = t0; t < nt; ++t) {
        sum += src[t * s01 + d];
    }
    kbar[d] = sum * inv_n;
}

template <typename idx_t>
static __global__ void k_simhash_punch_cards(
        const float * __restrict__ src,
        const idx_t * __restrict__ idxs,
        const float * __restrict__ kbar,
        uint64_t    * __restrict__ cards,
        int64_t nt, int64_t s01, int64_t cap_tokens,
        int nh_k, int hd, bool split_half) {
    const int64_t item  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = nt * (int64_t) nh_k;
    if (item >= total) return;

    const int64_t ti   = item / nh_k;
    const int     kh   = (int) (item - ti * nh_k);
    const int64_t slot = (int64_t) idxs[ti];
    if (slot < 0 || slot >= cap_tokens) return;

    const float * kt = src + ti * s01 + (int64_t) kh * hd;
    const float * kb = kbar ? (kbar + (int64_t) kh * hd) : nullptr;
    const int card_bits = (hd == 64) ? 32 : 64;

    uint64_t card = 0ULL;
    for (int b = 0; b < card_bits; ++b) {
        const int d = simhash_dim_index(b, hd, split_half);
        const float v = kt[d] - (kb ? kb[d] : 0.0f);
        if (v >= 0.0f) {
            card |= (1ULL << b);
        }
    }
    cards[slot * (int64_t) nh_k + kh] = card;
}

// Computes Q sign cards, last_valid/n_valid, and hole-aware pinned bounds.
static __global__ void __launch_bounds__(256, 1) k_simhash_prep_meta(
        const float * __restrict__ Q,
        const half  * __restrict__ mask,
        SimhashMeta * __restrict__ meta,
        int n_kv, int cap_tokens, int nh_q, int hd, int64_t q_s02, int local_window, bool split_half, int grid_mb) {
    const int tid = threadIdx.x;
    const int card_bits = (hd == 64) ? 32 : 64;

    if (tid < nh_q) {
        const float * qh = Q + (int64_t) tid * q_s02;
        uint64_t qc = 0ULL;
        for (int b = 0; b < card_bits; ++b) {
            const int d = simhash_dim_index(b, hd, split_half);
            if (qh[d] >= 0.0f) qc |= (1ULL << b);
        }
        meta->qcard[tid] = qc;
    }

    __shared__ int s_last;
    __shared__ int s_valid;
    if (tid == 0) { s_last = -1; s_valid = 0; }
    __syncthreads();

    const int lim = min(n_kv, cap_tokens);
    int lmax = -1, lcnt = 0;
    for (int t = tid; t < lim; t += 256) {
        if (isfinite(__half2float(mask[t]))) {
            lmax = t;
            lcnt++;
        }
    }
    if (lmax >= 0) atomicMax(&s_last, lmax);
    if (lcnt > 0)  atomicAdd(&s_valid, lcnt);
    __syncthreads();

    if (tid == 0) {
        const int lv = s_last;
        const int nv = s_valid;
        int se = 0;
        if (lv >= 0) {
            int seen = 0;
            for (int t = 0; t <= lv; ++t) {
                if (isfinite(__half2float(mask[t]))) {
                    seen++;
                    se = t + 1;
                    if (seen >= SIMHASH_N_PINNED_FIRST) break;
                }
            }
        }
        int ls = se;
        if (lv >= se) {
            int seen = 0;
            for (int t = lv; t >= se; --t) {
                if (isfinite(__half2float(mask[t]))) {
                    seen++;
                    ls = t;
                    if (seen >= local_window) break;
                }
            }
        }
        meta->last_valid    = lv;
        meta->n_valid       = nv;
        meta->pin_first_end = se;
        meta->local_start   = ls;
        meta->grid_mb       = grid_mb;
        meta->thr           = 65;
        meta->pass_through  = 0;
        meta->total_out     = 0;
    }
}

// Multi-SM scoring without global atomics: each block writes its own histogram slice.
static __global__ void __launch_bounds__(256, 2) k_simhash_score_mb(
        const half     * __restrict__ mask,
        const uint64_t * __restrict__ K_cards,
        SimhashMeta    * __restrict__ meta,
        uint8_t        * __restrict__ d_scores,
        int nh_q, int nh_k, int hd, int K_budget) {
    const int lv  = meta->last_valid;
    const int b   = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ uint64_t s_qcard[64];
    __shared__ int      s_hist[65];
    __shared__ int      s_valid;
    __shared__ int      s_pinned;

    if (tid < nh_q) s_qcard[tid] = meta->qcard[tid];
    if (tid < 65)   s_hist[tid]  = 0;
    if (tid == 0) { s_valid = 0; s_pinned = 0; }
    __syncthreads();

    if (lv >= 0) {
        const int G = meta->grid_mb;
        const int total_span = lv + 1;
        const int slice_len  = (total_span + G - 1) / G;
        const int s_beg      = b * slice_len;
        const int s_end      = min(total_span, s_beg + slice_len);

        const bool pass_thru   = (meta->n_valid <= K_budget);
        const int pin_first_end = meta->pin_first_end;
        const int local_start  = meta->local_start;
        const int grp          = max(1, nh_q / nh_k);
        const uint64_t bit_mask = (hd == 64) ? 0xFFFFFFFFULL : 0xFFFFFFFFFFFFFFFFULL;

        int v_loc = 0, p_loc = 0;
        for (int t = s_beg + tid; t < s_end; t += 256) {
            if (!isfinite(__half2float(mask[t]))) {
                d_scores[t] = 255;
                continue;
            }
            v_loc++;
            if (pass_thru || t < pin_first_end || t >= local_start) {
                d_scores[t] = 254;
                p_loc++;
                continue;
            }
            int best = 0;
            const uint64_t * kc_row = K_cards + (int64_t) t * nh_k;
            for (int kh = 0; kh < nh_k; ++kh) {
                const uint64_t kc = kc_row[kh];
                const int q0 = kh * grp;
                for (int g = 0; g < grp; ++g) {
                    const int sc = __popcll((~(s_qcard[q0 + g] ^ kc)) & bit_mask);
                    if (sc > best) best = sc;
                }
            }
            d_scores[t] = (uint8_t) best;
            atomicAdd(&s_hist[best], 1);
        }
        if (v_loc > 0) atomicAdd(&s_valid, v_loc);
        if (p_loc > 0) atomicAdd(&s_pinned, p_loc);
    }
    __syncthreads();

    if (tid < 65) {
        meta->blk_hist[b][tid] = s_hist[tid];
    }
    if (tid == 0) {
        meta->blk_valid[b]  = s_valid;
        meta->blk_pinned[b] = s_pinned;
    }
}

// Single-thread deterministic threshold, ascending prefix offsets, and newest-first tie quotas.
static __global__ void k_simhash_plan_det(SimhashMeta * __restrict__ meta, int K_budget) {
    if (threadIdx.x != 0) return;
    const int G = meta->grid_mb;

    if (meta->last_valid < 0 || meta->n_valid <= 0) {
        meta->pass_through = 1;
        meta->total_out = 0;
        for (int b = 0; b < G; ++b) {
            meta->blk_gt_off[b]  = 0;
            meta->blk_eq_take[b] = 0;
            meta->blk_eq_off[b]  = 0;
        }
        return;
    }

    if (meta->n_valid <= K_budget) {
        meta->pass_through = 1;
        int off = 0;
        for (int b = 0; b < G; ++b) {
            meta->blk_gt_off[b]  = off;
            meta->blk_eq_take[b] = 0;
            meta->blk_eq_off[b]  = 0;
            off += meta->blk_valid[b];
        }
        meta->total_out = min(off, K_budget);
        return;
    }

    meta->pass_through = 0;
    int ghist[65];
    int total_pinned = 0;
    for (int h = 0; h < 65; ++h) ghist[h] = 0;
    for (int b = 0; b < G; ++b) {
        total_pinned += meta->blk_pinned[b];
        for (int h = 0; h < 65; ++h) ghist[h] += meta->blk_hist[b][h];
    }

    const int K_mid = max(0, K_budget - total_pinned);
    int acc = 0;
    int thr = 65;
    int gt_cnt = 0;
    for (int h = 64; h >= 0; --h) {
        if (acc + ghist[h] >= K_mid) {
            thr = h;
            gt_cnt = acc;
            break;
        }
        acc += ghist[h];
    }
    meta->thr = thr;

    int gt_off = 0;
    for (int b = 0; b < G; ++b) {
        meta->blk_gt_off[b] = gt_off;
        int cnt = meta->blk_pinned[b];
        for (int h = thr + 1; h < 65; ++h) cnt += meta->blk_hist[b][h];
        gt_off += cnt;
    }

    int eq_rem = max(0, K_mid - gt_cnt);
    int eq_off = gt_off;
    for (int b = G - 1; b >= 0; --b) {
        const int avail = (thr <= 64) ? meta->blk_hist[b][thr] : 0;
        const int take  = min(eq_rem, avail);
        meta->blk_eq_take[b] = take;
        meta->blk_eq_off[b]  = eq_off;
        eq_off += take;
        eq_rem -= take;
    }
    meta->total_out = min(K_budget, eq_off);
}

__device__ __forceinline__ int block_prefix_sum_256(bool pred, int * s_warp_counts, int & chunk_total) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const unsigned wmask = __ballot_sync(0xFFFFFFFFu, pred);
    const int wcount = __popc(wmask);
    const int wrank  = __popc(wmask & ((1u << lane) - 1u));

    if (lane == 0) {
        s_warp_counts[warp] = wcount;
    }
    __syncthreads();

    int woff = 0;
    int tot  = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const int c = s_warp_counts[w];
        if (w < warp) woff += c;
        tot += c;
    }
    __syncthreads();

    chunk_total = tot;
    return woff + wrank;
}

// Deterministic multi-SM compaction without global atomics:
// pinned and (score > thr) emit ascending; (score == thr) ties emit newest-first.
static __global__ void __launch_bounds__(256, 2) k_simhash_compact_det_mb(
        const half        * __restrict__ mask,
        const uint8_t     * __restrict__ d_scores,
        const SimhashMeta * __restrict__ meta,
        int32_t           * __restrict__ d_kv_rows,
        half              * __restrict__ d_simhash_mask,
        int K_budget, int K_padded) {
    const int lv = meta->last_valid;
    if (lv < 0) return;

    const int b   = blockIdx.x;
    const int tid = threadIdx.x;
    const int G   = meta->grid_mb;
    const int total_span = lv + 1;
    const int slice_len  = (total_span + G - 1) / G;
    const int s_beg      = b * slice_len;
    const int s_end      = min(total_span, s_beg + slice_len);
    if (s_beg >= s_end) return;

    __shared__ int s_warp_counts[8];

    const bool pass_thru = (meta->pass_through != 0);
    const int thr        = meta->thr;
    const int out_lim    = pass_thru ? K_padded : K_budget;

    int cursor = meta->blk_gt_off[b];
    for (int base = s_beg; base < s_end; base += 256) {
        const int t = base + tid;
        const bool in_b = (t < s_end);
        const uint8_t sc = in_b ? d_scores[t] : 255;
        const bool take = in_b && (pass_thru ? (sc != 255)
                                             : ((sc == 254) || (sc <= 64 && (int) sc > thr)));
        int chunk_tot = 0;
        const int lidx = block_prefix_sum_256(take, s_warp_counts, chunk_tot);
        if (take) {
            const int pos = cursor + lidx;
            if (pos < out_lim) {
                d_kv_rows[pos]      = t;
                d_simhash_mask[pos] = mask[t];
            }
        }
        cursor += chunk_tot;
    }

    const int eq_take = meta->blk_eq_take[b];
    if (!pass_thru && eq_take > 0 && thr <= 64) {
        int eq_written = 0;
        const int eq_base_out = meta->blk_eq_off[b];
        for (int rbase = s_end - 1; rbase >= s_beg && eq_written < eq_take; rbase -= 256) {
            const int t = rbase - tid;
            const bool in_b = (t >= s_beg);
            const bool is_eq = in_b && ((int) d_scores[t] == thr);
            int chunk_tot = 0;
            const int lidx = block_prefix_sum_256(is_eq, s_warp_counts, chunk_tot);
            if (is_eq && (eq_written + lidx) < eq_take) {
                const int pos = eq_base_out + eq_written + lidx;
                if (pos < K_budget) {
                    d_kv_rows[pos]      = t;
                    d_simhash_mask[pos] = mask[t];
                }
            }
            eq_written += chunk_tot;
        }
    }
}

static __global__ void k_simhash_pad_tail(
        const SimhashMeta * __restrict__ meta,
        int32_t           * __restrict__ d_kv_rows,
        half              * __restrict__ d_simhash_mask,
        int K_padded) {
    const int filled = min(meta->total_out, K_padded);
    const half neg_inf = __float2half(-INFINITY);
    for (int i = filled + threadIdx.x; i < K_padded; i += blockDim.x) {
        d_kv_rows[i]      = 0;
        d_simhash_mask[i] = neg_inf;
    }
}

struct SimhashKey {
    int device;
    const void * k_buf;
    bool operator==(const SimhashKey & o) const { return device == o.device && k_buf == o.k_buf; }
};
struct SimhashKeyHash {
    size_t operator()(const SimhashKey & k) const {
        return std::hash<const void *>{}(k.k_buf) ^ ((size_t) k.device << 7);
    }
};

struct SimhashEntry {
    int        device           = -1;
    int        nh_k             = 0;
    int        hd               = 0;
    int64_t    cap_tokens       = 0;
    int64_t    n_written        = 0;
    bool       split_half       = true;
    bool       hadamard_rotated = false;
    bool       kbar_decided     = false;
    bool       use_own_kbar     = false;
    float    * d_kbar           = nullptr;
    uint64_t * d_cards          = nullptr;
};

struct SimhashStreamKey {
    int device;
    cudaStream_t stream;
    bool operator==(const SimhashStreamKey & o) const { return device == o.device && stream == o.stream; }
};
struct SimhashStreamKeyHash {
    size_t operator()(const SimhashStreamKey & k) const {
        return std::hash<const void *>{}((const void *) k.stream) ^ ((size_t) k.device << 7);
    }
};

struct SimhashScratch {
    int           device         = -1;
    int64_t       cap_kv         = 0;
    uint8_t     * d_scores       = nullptr;
    int32_t     * d_kv_rows      = nullptr;
    half        * d_simhash_mask = nullptr;
    SimhashMeta * d_meta         = nullptr;
};

static std::mutex g_simhash_mtx;
static std::atomic<bool> g_simhash_has_entries{false};
static std::unordered_map<SimhashKey, std::unique_ptr<SimhashEntry>, SimhashKeyHash> g_simhash_map;
static std::unordered_map<SimhashStreamKey, std::unique_ptr<SimhashScratch>, SimhashStreamKeyHash> g_simhash_scratches;
// Keep replaced scratches alive until all entries on that device drain in evict_range,
// so previously captured CUDA graphs referencing old scratch pointers never UAF.
static std::vector<std::unique_ptr<SimhashScratch>> g_simhash_retired_scratches;
static std::atomic<bool> g_simhash_logged_active{false};

static const ggml_tensor * find_rope_ancestor(const ggml_tensor * t, bool & hadamard_rotated) {
    hadamard_rotated = false;
    const ggml_tensor * cur = t;
    for (int depth = 0; depth < 16 && cur != nullptr; ++depth) {
        if (cur->op == GGML_OP_ROPE) return cur;
        if (cur->op == GGML_OP_MUL_MAT &&
            ggml_get_op_params_i32(cur, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
            cur->src[1] != nullptr) {
            hadamard_rotated = true;
            cur = cur->src[1];
            continue;
        }
        if (cur->view_src) {
            cur = cur->view_src;
        } else if (cur->op == GGML_OP_DIV || cur->op == GGML_OP_SCALE || cur->op == GGML_OP_MUL ||
                   cur->op == GGML_OP_CONT || cur->op == GGML_OP_CPY ||
                   cur->op == GGML_OP_RESHAPE || cur->op == GGML_OP_VIEW || cur->op == GGML_OP_PERMUTE) {
            cur = cur->src[0];
        } else {
            break;
        }
    }
    return nullptr;
}

static void free_scratch_device(SimhashScratch * sc) {
    if (!sc) return;
    if (sc->d_scores)       cudaFree(sc->d_scores);
    if (sc->d_kv_rows)      cudaFree(sc->d_kv_rows);
    if (sc->d_simhash_mask) cudaFree(sc->d_simhash_mask);
    if (sc->d_meta)         cudaFree(sc->d_meta);
    sc->d_scores = nullptr;
    sc->d_kv_rows = nullptr;
    sc->d_simhash_mask = nullptr;
    sc->d_meta = nullptr;
    sc->cap_kv = 0;
}

static bool ensure_simhash_scratch_locked(
        int device, cudaStream_t stream, int64_t need_kv, bool capturing, SimhashScratch *& out) {
    const SimhashStreamKey sk{ device, stream };
    auto it = g_simhash_scratches.find(sk);
    if (it != g_simhash_scratches.end() && it->second &&
        it->second->cap_kv >= need_kv && it->second->d_meta != nullptr) {
        out = it->second.get();
        return true;
    }
    if (capturing) {
        return false;
    }
    ggml_cuda_set_device(device);
    const int64_t alloc_kv = std::max<int64_t>(need_kv, 4096);
    auto next = std::make_unique<SimhashScratch>();
    next->device = device;
    if (cudaMalloc(&next->d_scores,       (size_t) alloc_kv * sizeof(uint8_t)) != cudaSuccess ||
        cudaMalloc(&next->d_kv_rows,      (size_t) alloc_kv * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&next->d_simhash_mask, (size_t) alloc_kv * sizeof(half))    != cudaSuccess ||
        cudaMalloc(&next->d_meta,         sizeof(SimhashMeta))                 != cudaSuccess) {
        free_scratch_device(next.get());
        return false;
    }
    next->cap_kv = alloc_kv;
    if (it != g_simhash_scratches.end()) {
        if (it->second) {
            g_simhash_retired_scratches.push_back(std::move(it->second));
        }
        it->second = std::move(next);
        out = it->second.get();
    } else {
        out = next.get();
        g_simhash_scratches.emplace(sk, std::move(next));
    }
    return true;
}

} // namespace

bool ggml_cuda_kv_simhash_enabled() {
    return get_simhash_config().enabled;
}

void ggml_cuda_kv_simhash_on_set_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst) {
    const auto & cfg = get_simhash_config();
    if (!cfg.enabled) return;
    if (!simhash_device_supported(ctx.device)) return;
    if (!src0 || !src1 || !dst || !src0->data || !src1->data || !dst->data) return;
    if (src0->type != GGML_TYPE_F32 || src0->nb[0] != sizeof(float) || (src0->nb[1] % sizeof(float)) != 0) return;
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return;
    if (src1->type != GGML_TYPE_I64 && src1->type != GGML_TYPE_I32) return;
    if (src1->nb[0] != ggml_type_size(src1->type)) return;
    if (src1->ne[0] < src0->ne[1] || src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return;
    if (dst->ne[2] != 1 || dst->ne[3] != 1) return;

    const bool is_k = (std::strstr(src1->name, "k_idxs") != nullptr) ||
                      (std::strstr(dst->name,  "k_l")    != nullptr);
    if (!is_k) return;

    const int64_t D          = src0->ne[0];
    const int64_t nt         = src0->ne[1];
    const int64_t cap_tokens = dst->ne[1];
    if (D < 64 || nt <= 0 || cap_tokens < cfg.min_kv || cap_tokens > INT32_MAX) return;

    // Require an identifiable RoPE ancestor unless the user explicitly overrides the layout.
    int hd = 0;
    bool split_half = false;
    bool hadamard_rotated = false;
    if (const ggml_tensor * rope = find_rope_ancestor(src0, hadamard_rotated)) {
        const int r_hd = (int) rope->ne[0];
        if (r_hd == 64 || r_hd == 128 || r_hd == 256) {
            const int n_dims = ((const int32_t *) rope->op_params)[1];
            const int mode   = ((const int32_t *) rope->op_params)[2];
            if (mode == GGML_ROPE_TYPE_NORMAL) {
                hd = r_hd;
                split_half = false;
            } else if (mode == GGML_ROPE_TYPE_NEOX || mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE) {
                hd = r_hd;
                split_half = (n_dims == hd);
            }
        }
    }
    if (hd == 0) {
        if (cfg.rope_force < 0 || (D % 128) != 0) {
            return;
        }
        hd = 128;
    }
    if (cfg.rope_force == 0) split_half = false;
    if (cfg.rope_force == 1) split_half = true;
    if ((D % hd) != 0) return;
    const int nh_k = (int) (D / hd);
    if (nh_k <= 0 || nh_k > 64) return;

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(ctx.stream(), &cap_status) == cudaSuccess &&
                            cap_status != cudaStreamCaptureStatusNone);

    const SimhashKey key{ ctx.device, dst->data };
    std::lock_guard<std::mutex> lock(g_simhash_mtx);

    auto it = g_simhash_map.find(key);
    SimhashEntry * entry = nullptr;
    if (it != g_simhash_map.end()) {
        entry = it->second.get();
        if (entry->nh_k != nh_k || entry->hd != hd || entry->cap_tokens < cap_tokens) {
            return;
        }
    } else {
        if (capturing) return;
        ggml_cuda_set_device(ctx.device);
        auto ne = std::make_unique<SimhashEntry>();
        ne->device           = ctx.device;
        ne->nh_k             = nh_k;
        ne->hd               = hd;
        ne->cap_tokens       = cap_tokens;
        ne->split_half       = split_half;
        ne->hadamard_rotated = hadamard_rotated;
        if (cudaMalloc(&ne->d_kbar,  (size_t) D * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&ne->d_cards, (size_t) cap_tokens * nh_k * sizeof(uint64_t)) != cudaSuccess) {
            if (ne->d_kbar)  cudaFree(ne->d_kbar);
            if (ne->d_cards) cudaFree(ne->d_cards);
            return;
        }
        CUDA_CHECK(cudaMemsetAsync(ne->d_kbar,  0, (size_t) D * sizeof(float), ctx.stream()));
        CUDA_CHECK(cudaMemsetAsync(ne->d_cards, 0, (size_t) cap_tokens * nh_k * sizeof(uint64_t), ctx.stream()));
        entry = ne.get();
        g_simhash_map.emplace(key, std::move(ne));
        g_simhash_has_entries.store(true, std::memory_order_release);
    }

    const int64_t s01 = (int64_t) (src0->nb[1] / sizeof(float));

    // Lock centering once before any non-pinned token is written so scored cards stay consistent.
    if (!entry->kbar_decided) {
        if (nt >= 16 && entry->n_written <= SIMHASH_N_PINNED_FIRST) {
            k_simhash_compute_kbar<<<(int) ((D + 255) / 256), 256, 0, ctx.stream()>>>(
                    (const float *) src0->data, entry->d_kbar, D, nt, s01);
            CUDA_CHECK(cudaGetLastError());
            entry->kbar_decided = true;
            entry->use_own_kbar = true;
        } else if (entry->n_written + nt > SIMHASH_N_PINNED_FIRST) {
            entry->kbar_decided = true;
            entry->use_own_kbar = false;
        }
    }

    const int64_t total = nt * (int64_t) nh_k;
    const int blocks = (int) ((total + 255) / 256);
    if (src1->type == GGML_TYPE_I64) {
        k_simhash_punch_cards<int64_t><<<blocks, 256, 0, ctx.stream()>>>(
                (const float *) src0->data, (const int64_t *) src1->data,
                entry->use_own_kbar ? entry->d_kbar : nullptr,
                entry->d_cards, nt, s01, entry->cap_tokens, nh_k, hd, entry->split_half);
    } else {
        k_simhash_punch_cards<int32_t><<<blocks, 256, 0, ctx.stream()>>>(
                (const float *) src0->data, (const int32_t *) src1->data,
                entry->use_own_kbar ? entry->d_kbar : nullptr,
                entry->d_cards, nt, s01, entry->cap_tokens, nh_k, hd, entry->split_half);
    }
    CUDA_CHECK(cudaGetLastError());

    entry->n_written = std::min<int64_t>(entry->cap_tokens, entry->n_written + nt);
}

bool ggml_cuda_kv_simhash_prepare(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst,
        ggml_tensor & simhash_dst,
        ggml_tensor & simhash_kv_rows,
        ggml_tensor & simhash_mask) {
    const auto & cfg = get_simhash_config();
    if (!cfg.enabled || !g_simhash_has_entries.load(std::memory_order_acquire)) {
        return false;
    }
    if (!simhash_device_supported(ctx.device)) return false;

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!Q || !K || !V || !mask || !Q->data || !K->data || !V->data || !mask->data) return false;
    if (dst->src[4] != nullptr || dst->src[5] != nullptr) return false;
    if (ggml_flash_attn_ext_has_bias(dst) || ggml_flash_attn_ext_bias_is_indexed(dst)) return false;

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    std::memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    std::memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) return false;

    if (Q->type != GGML_TYPE_F32 || Q->nb[0] != sizeof(float) || (Q->nb[2] % sizeof(float)) != 0) return false;
    if (Q->ne[1] != 1 || Q->ne[3] != 1) return false;
    if (K->ne[0] != V->ne[0] || K->ne[2] != V->ne[2] || K->ne[3] != 1 || V->ne[3] != 1) return false;
    if (Q->ne[2] <= 0 || Q->ne[2] > 64 || K->ne[2] <= 0 || K->ne[2] > 64 || (Q->ne[2] % K->ne[2]) != 0) return false;
    if (mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(half)) return false;
    if (mask->ne[0] != K->ne[1] || mask->ne[1] < 1 || mask->ne[2] != 1 || mask->ne[3] != 1) return false;
    if (K->ne[1] < cfg.min_kv || K->ne[1] > INT32_MAX) return false;

    const int n_kv = (int) K->ne[1];

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(ctx.stream(), &cap_status) == cudaSuccess &&
                            cap_status != cudaStreamCaptureStatusNone);

    const SimhashKey key{ ctx.device, K->data };
    std::lock_guard<std::mutex> lock(g_simhash_mtx);

    auto it = g_simhash_map.find(key);
    if (it == g_simhash_map.end()) return false;
    const SimhashEntry * entry = it->second.get();
    if (!entry || entry->hd != (int) K->ne[0] || entry->nh_k != (int) K->ne[2] || n_kv > entry->cap_tokens) {
        return false;
    }

    // Size activation and budget from populated tokens, not full KV capacity.
    const int n_pop = (int) std::min<int64_t>((int64_t) n_kv, entry->n_written);
    if (!cfg.test_pass_through) {
        if (n_pop < cfg.min_kv) return false;
        if (cfg.keep_frac >= 0.999f) return false;
    }
    const int K_raw = cfg.test_pass_through
            ? n_kv
            : std::max(cfg.min_keep, (int) std::lround((double) n_pop * cfg.keep_frac) + SIMHASH_N_PINNED_FIRST + cfg.local_window);
    const int K_padded = std::min(n_kv, ((K_raw + FATTN_KQ_STRIDE - 1) / FATTN_KQ_STRIDE) * FATTN_KQ_STRIDE);
    if (!cfg.test_pass_through && (K_padded >= n_pop || K_padded >= n_kv)) {
        return false;
    }
    if (K_padded % FATTN_KQ_STRIDE != 0 || K_padded <= 0) {
        return false;
    }

    SimhashScratch * sc = nullptr;
    if (!ensure_simhash_scratch_locked(ctx.device, ctx.stream(), (int64_t) n_kv, capturing, sc)) {
        return false;
    }

    std::memset(&simhash_kv_rows, 0, sizeof(simhash_kv_rows));
    simhash_kv_rows.type  = GGML_TYPE_I32;
    simhash_kv_rows.ne[0] = K_padded;
    simhash_kv_rows.ne[1] = 1;
    simhash_kv_rows.ne[2] = 1;
    simhash_kv_rows.ne[3] = 1;
    simhash_kv_rows.nb[0] = sizeof(int32_t);
    simhash_kv_rows.nb[1] = (size_t) K_padded * sizeof(int32_t);
    simhash_kv_rows.nb[2] = simhash_kv_rows.nb[1];
    simhash_kv_rows.nb[3] = simhash_kv_rows.nb[1];
    simhash_kv_rows.data  = sc->d_kv_rows;

    std::memset(&simhash_mask, 0, sizeof(simhash_mask));
    simhash_mask.type  = GGML_TYPE_F16;
    simhash_mask.ne[0] = K_padded;
    simhash_mask.ne[1] = 1;
    simhash_mask.ne[2] = 1;
    simhash_mask.ne[3] = 1;
    simhash_mask.nb[0] = sizeof(half);
    simhash_mask.nb[1] = (size_t) K_padded * sizeof(half);
    simhash_mask.nb[2] = simhash_mask.nb[1];
    simhash_mask.nb[3] = simhash_mask.nb[1];
    simhash_mask.data  = sc->d_simhash_mask;

    simhash_dst        = *dst;
    simhash_dst.src[3] = &simhash_mask;
    simhash_dst.src[5] = &simhash_kv_rows;

    // Verify flash attention kernel support before launching any screener kernel.
    if (!ggml_cuda_flash_attn_ext_supported(ctx.device, &simhash_dst)) {
        return false;
    }

    const int nsm = std::max(1, ggml_cuda_info().devices[ctx.device].nsm);
    const int grid_mb = std::max(1, std::min({ SIMHASH_MAX_BLOCKS, nsm, (n_kv + 511) / 512 }));
    const int64_t q_s02 = (int64_t) (Q->nb[2] / sizeof(float));
    cudaStream_t st = ctx.stream();

    k_simhash_prep_meta<<<1, 256, 0, st>>>(
            (const float *) Q->data, (const half *) mask->data, sc->d_meta,
            n_kv, (int) entry->cap_tokens, (int) Q->ne[2], entry->hd, q_s02, cfg.local_window, entry->split_half, grid_mb);
    CUDA_CHECK(cudaGetLastError());

    k_simhash_score_mb<<<grid_mb, 256, 0, st>>>(
            (const half *) mask->data, entry->d_cards, sc->d_meta, sc->d_scores,
            (int) Q->ne[2], entry->nh_k, entry->hd, K_padded);
    CUDA_CHECK(cudaGetLastError());

    k_simhash_plan_det<<<1, 32, 0, st>>>(sc->d_meta, K_padded);
    CUDA_CHECK(cudaGetLastError());

    k_simhash_compact_det_mb<<<grid_mb, 256, 0, st>>>(
            (const half *) mask->data, sc->d_scores, sc->d_meta, sc->d_kv_rows, sc->d_simhash_mask,
            K_padded, K_padded);
    CUDA_CHECK(cudaGetLastError());

    k_simhash_pad_tail<<<1, 256, 0, st>>>(sc->d_meta, sc->d_kv_rows, sc->d_simhash_mask, K_padded);
    CUDA_CHECK(cudaGetLastError());

    if (cfg.verbose && !g_simhash_logged_active.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                "[kv-simhash] ACTIVE (det=1, blocks=%d): %d-bit %s cards, n_pop=%d/n_kv=%d -> K_kept=%d (%.1f%% skipped, local=%d)\n",
                grid_mb, (entry->hd == 64 ? 32 : 64),
                entry->hadamard_rotated ? "Hadamard SimHash"
                    : (entry->split_half ? "Low-Freq NeoX RoPE" : "Low-Freq Norm/NoPE RoPE"),
                n_pop, n_kv, K_padded, 100.0 * (1.0 - (double) K_padded / std::max(1, n_pop)), cfg.local_window);
    }

    return true;
}

void ggml_cuda_kv_simhash_evict_range(int device, const void * base, size_t size) {
    if (!g_simhash_has_entries.load(std::memory_order_acquire) || !base || size == 0) {
        return;
    }
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;

    std::vector<std::unique_ptr<SimhashEntry>>   entries_to_free;
    std::vector<std::unique_ptr<SimhashScratch>> scratches_to_free;

    {
        std::lock_guard<std::mutex> lock(g_simhash_mtx);
        bool dev_has_remaining = false;
        for (auto it = g_simhash_map.begin(); it != g_simhash_map.end(); ) {
            const uintptr_t p = (uintptr_t) it->first.k_buf;
            if (it->first.device == device && p >= lo && p < hi) {
                entries_to_free.push_back(std::move(it->second));
                it = g_simhash_map.erase(it);
            } else {
                if (it->first.device == device) dev_has_remaining = true;
                ++it;
            }
        }
        if (entries_to_free.empty()) {
            return;
        }
        if (!dev_has_remaining) {
            for (auto it = g_simhash_scratches.begin(); it != g_simhash_scratches.end(); ) {
                if (it->first.device == device) {
                    scratches_to_free.push_back(std::move(it->second));
                    it = g_simhash_scratches.erase(it);
                } else {
                    ++it;
                }
            }
            for (auto it = g_simhash_retired_scratches.begin(); it != g_simhash_retired_scratches.end(); ) {
                if ((*it) && (*it)->device == device) {
                    scratches_to_free.push_back(std::move(*it));
                    it = g_simhash_retired_scratches.erase(it);
                } else {
                    ++it;
                }
            }
        }
        if (g_simhash_map.empty()) {
            g_simhash_has_entries.store(false, std::memory_order_release);
            g_simhash_logged_active.store(false, std::memory_order_relaxed);
        }
    }

    // Release device allocations after unlocking so sync never blocks other threads.
    ggml_cuda_set_device(device);
    cudaDeviceSynchronize();
    for (auto & e : entries_to_free) {
        if (e) {
            if (e->d_kbar)  cudaFree(e->d_kbar);
            if (e->d_cards) cudaFree(e->d_cards);
        }
    }
    for (auto & sc : scratches_to_free) {
        free_scratch_device(sc.get());
    }
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA
