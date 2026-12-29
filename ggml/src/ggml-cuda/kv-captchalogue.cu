#include "kv-captchalogue.cuh"
#include "fattn-common.cuh"
#include "fattn.cuh"

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_kv_captchalogue_enabled() {
    return false;
}

void ggml_cuda_kv_captchalogue_on_set_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst,
        bool already_mti_centered) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst, already_mti_centered);
}

bool ggml_cuda_kv_captchalogue_prepare(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst,
        ggml_tensor & cap_dst,
        ggml_tensor & cap_kv_rows,
        ggml_tensor & cap_mask) {
    GGML_UNUSED_VARS(ctx, dst, cap_dst, cap_kv_rows, cap_mask);
    return false;
}

void ggml_cuda_kv_captchalogue_evict_range(int device, const void * base, size_t size) {
    GGML_UNUSED_VARS(device, base, size);
}

#else // NVIDIA CUDA (32-lane warps)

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

constexpr int CAP_N_SINKS    = 4;
constexpr int CAP_MAX_BLOCKS = 32; // supports up to 32-block deterministic multi-SM compaction

struct CapConfig {
    bool  enabled           = false;
    bool  verbose           = false;
    bool  deterministic     = true;   // default ON: zero-atomic deterministic selection & order
    bool  test_pass_through = false;  // regression test hook: run GPU kv_rows path even at keep=1.0
    float keep_frac         = 0.25f;  // fraction of populated KV kept (0.25 = drop 75%, 1.0 = exact bypass)
    int   min_kv            = 1024;   // only activate when populated tokens >= min_kv
    int   local_window      = 64;     // always preserve latest W_local VALID tokens (hole-aware)
    int   min_keep          = 256;    // floor on kept rows (rounded to FATTN_KQ_STRIDE=128)
    int   rope_force        = -1;     // -1 = auto from GGML_OP_ROPE, 0 = norm/NoPE, 1 = split-half NeoX
};

// Strict locale-independent decimal float parser (handles optional sign, '.', digits; rejects junk)
static float cap_parse_f32_c(const char * s, float def) {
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
    if (!any) return def;
    return (float) (neg ? -val : val);
}

static const CapConfig & get_cap_config() {
    static const CapConfig cfg = []() {
        CapConfig c;
        if (const char * s = std::getenv("BEL_KV_CAPTCHALOGUE"))         c.enabled = std::atoi(s) != 0;
        if (const char * s = std::getenv("BEL_KV_CAPTCHALOGUE_VERBOSE")) c.verbose = std::atoi(s) != 0;
        if (const char * s = std::getenv("BEL_KV_CAPTCHALOGUE_DET"))     c.deterministic = std::atoi(s) != 0;
        if (const char * s = std::getenv("BEL_KV_CAPTCHALOGUE_TEST_PASS_THROUGH")) {
            c.test_pass_through = std::atoi(s) != 0;
        }
        if (const char * s = std::getenv("BEL_KV_CAPTCHALOGUE_KEEP")) {
            float f = cap_parse_f32_c(s, c.keep_frac);
            if (f > 0.02f && f <= 1.0f) c.keep_frac = f;
        }
        if (const char * s = std::getenv("BEL_KV_CAPTCHALOGUE_MIN_KV")) {
            int v = std::atoi(s);
            if (v >= 128) c.min_kv = v;
        }
        if (const char * s = std::getenv("BEL_KV_CAPTCHALOGUE_LOCAL")) {
            int v = std::atoi(s);
            if (v >= 8 && v <= 4096) c.local_window = v;
        }
        if (const char * s = std::getenv("BEL_KV_CAPTCHALOGUE_MIN_KEEP")) {
            int v = std::atoi(s);
            if (v >= 128) c.min_keep = v;
        }
        if (const char * s = std::getenv("BEL_KV_CAPTCHALOGUE_ROPE")) {
            if (std::strcmp(s, "neox") == 0)      c.rope_force = 1;
            else if (std::strcmp(s, "norm") == 0) c.rope_force = 0;
        }
        return c;
    }();
    return cfg;
}

static inline bool cap_device_supported(int device) {
    const int cc = ggml_cuda_info().devices[device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc);
}

// Device-side scratch metadata (all fits in L2 cache, zero host syncs, zero global atomics in det mode!)
struct CapMeta {
    uint64_t qcard[64];
    int      blk_hist[CAP_MAX_BLOCKS][65];
    int      blk_valid[CAP_MAX_BLOCKS];
    int      blk_pinned[CAP_MAX_BLOCKS];
    int      blk_gt_off[CAP_MAX_BLOCKS];
    int      blk_eq_take[CAP_MAX_BLOCKS];
    int      blk_eq_off[CAP_MAX_BLOCKS];
    int      last_valid;
    int      n_valid;
    int      sink_end;      // exclusive upper bound covering the first CAP_N_SINKS valid tokens
    int      local_start;   // inclusive lower bound covering the last local_window valid tokens
    int      grid_mb;
    int      thr;
    int      pass_through;  // 1 if n_valid <= K_budget (lossless pass-through)
    int      total_out;
};

// Map card bit b in [0 .. card_bits - 1] to low-frequency / NoPE head dimension in [0 .. hd - 1]:
//   - hd == 64  (card_bits = 32): NeoX split-half -> [16..31, 48..63]; Norm/NoPE -> [32..63]
//   - hd == 128 (card_bits = 64): NeoX split-half -> [32..63, 96..127]; Norm/NoPE -> [64..127]
//   - hd == 256 (card_bits = 64): NeoX split-half -> [96..127, 224..255]; Norm/NoPE -> [192..255]
__device__ __forceinline__ int cap_dim_index(int b, int hd, bool split_half) {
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
    // hd == 256
    if (split_half) {
        return (b < 32) ? (96 + b) : (224 + (b - 32));
    }
    return 192 + b;
}

static __global__ void k_cap_compute_kbar(
        const float * __restrict__ src,
        float       * __restrict__ kbar,
        int64_t D, int64_t nt, int64_t s01) {
    const int64_t d = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const int64_t t0 = (nt > 8) ? CAP_N_SINKS : 0;
    const float inv_n = 1.0f / (float) (nt - t0);
    float sum = 0.0f;
    for (int64_t t = t0; t < nt; ++t) {
        sum += src[t * s01 + d];
    }
    kbar[d] = sum * inv_n;
}

template <typename idx_t>
static __global__ void k_cap_punch_cards(
        const float * __restrict__ src,
        const idx_t * __restrict__ idxs,
        const float * __restrict__ kbar,
        uint64_t    * __restrict__ cards,
        int64_t nt, int64_t s01, int64_t cap_tokens,
        int nh_k, int hd, bool split_half) {
    const int64_t item = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = nt * (int64_t) nh_k;
    if (item >= total) return;

    const int64_t ti = item / nh_k;
    const int     kh = (int) (item - ti * nh_k);
    const int64_t slot = (int64_t) idxs[ti];
    if (slot < 0 || slot >= cap_tokens) return;

    const float * kt = src + ti * s01 + (int64_t) kh * hd;
    const float * kb = kbar ? (kbar + (int64_t) kh * hd) : nullptr;
    const int card_bits = (hd == 64) ? 32 : 64;

    uint64_t card = 0ULL;
    for (int b = 0; b < card_bits; ++b) {
        const int d = cap_dim_index(b, hd, split_half);
        const float v = kt[d] - (kb ? kb[d] : 0.0f);
        if (v >= 0.0f) {
            card |= (1ULL << b);
        }
    }
    cards[slot * (int64_t) nh_k + kh] = card;
}

// Kernel 0: Punch Q_card[0..nh_q-1], find exact last_valid/n_valid, and locate hole-aware
//           sink_end (first CAP_N_SINKS valid tokens) and local_start (last local_window valid tokens).
static __global__ void __launch_bounds__(256, 1) k_cap_prep_meta(
        const float * __restrict__ Q,
        const half  * __restrict__ mask,
        CapMeta     * __restrict__ meta,
        int n_kv, int cap_tokens, int nh_q, int hd, int q_s02, int local_window, bool split_half, int grid_mb) {
    const int tid = threadIdx.x;
    const int card_bits = (hd == 64) ? 32 : 64;

    if (tid < nh_q) {
        const float * qh = Q + (int64_t) tid * q_s02;
        uint64_t qc = 0ULL;
        for (int b = 0; b < card_bits; ++b) {
            const int d = cap_dim_index(b, hd, split_half);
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
        // Hole-aware first CAP_N_SINKS valid tokens (typically 4 iterations)
        int se = 0;
        if (lv >= 0) {
            int seen = 0;
            for (int t = 0; t <= lv; ++t) {
                if (isfinite(__half2float(mask[t]))) {
                    seen++;
                    se = t + 1;
                    if (seen >= CAP_N_SINKS) break;
                }
            }
        }
        // Hole-aware last local_window valid tokens (typically W_local iterations)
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
        meta->last_valid   = lv;
        meta->n_valid      = nv;
        meta->sink_end     = se;
        meta->local_start  = ls;
        meta->grid_mb      = grid_mb;
        meta->thr          = 65;
        meta->pass_through = 0;
        meta->total_out    = 0;
    }
}

// Kernel 1 (Multi-SM, ZERO global atomics!): Each block scores its own contiguous slice [s_beg..s_end)
//           and writes its own per-block histogram/counts into CapMeta.
static __global__ void __launch_bounds__(256, 2) k_cap_score_mb(
        const half     * __restrict__ mask,
        const uint64_t * __restrict__ K_cards,
        CapMeta        * __restrict__ meta,
        uint8_t        * __restrict__ d_scores,
        int nh_q, int nh_k, int hd, int K_budget) {
    const int lv = meta->last_valid;
    const int b  = blockIdx.x;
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

        const bool pass_thru = (meta->n_valid <= K_budget);
        const int sink_end   = meta->sink_end;
        const int local_start = meta->local_start;
        const int grp        = max(1, nh_q / nh_k);
        const uint64_t bit_mask = (hd == 64) ? 0xFFFFFFFFULL : 0xFFFFFFFFFFFFFFFFULL;

        int v_loc = 0, p_loc = 0;
        for (int t = s_beg + tid; t < s_end; t += 256) {
            const half mv = mask[t];
            if (!isfinite(__half2float(mv))) {
                d_scores[t] = 255;
                continue;
            }
            v_loc++;
            if (pass_thru || t < sink_end || t >= local_start) {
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

// Kernel 2: 1-thread exact deterministic threshold + per-block prefix offsets & newest-first tie quotas!
static __global__ void k_cap_plan_det(CapMeta * __restrict__ meta, int K_budget) {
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

    // Deterministic ascending prefix offsets for pinned + (score > thr)
    int gt_off = 0;
    for (int b = 0; b < G; ++b) {
        meta->blk_gt_off[b] = gt_off;
        int cnt = meta->blk_pinned[b];
        for (int h = thr + 1; h < 65; ++h) cnt += meta->blk_hist[b][h];
        gt_off += cnt;
    }

    // Exact newest-first deterministic tie quota across blocks (G-1 down to 0)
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

// Helper: deterministic 256-thread (8-warp) intra-block exclusive prefix sum of boolean `pred`
// Returns per-thread local index if `pred` is true, and writes total chunk count into `*chunk_total`.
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

// Kernel 3 (Multi-SM, 100% DETERMINISTIC, ZERO global atomics!):
//   - Pinned & (score > thr) emitted in strictly ascending token index order.
//   - (score == thr) ties emitted in strictly descending (newest-first) order up to exact block quota!
static __global__ void __launch_bounds__(256, 2) k_cap_compact_det_mb(
        const half    * __restrict__ mask,
        const uint8_t * __restrict__ d_scores,
        const CapMeta * __restrict__ meta,
        int32_t       * __restrict__ d_kv_rows,
        half          * __restrict__ d_cap_mask,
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

    // Pass A: forward scan [s_beg .. s_end) in 256-thread chunks -> strictly ascending t order!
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
                d_kv_rows[pos]  = t;
                d_cap_mask[pos] = mask[t];
            }
        }
        cursor += chunk_tot;
    }

    // Pass B: reverse scan (s_end - 1 down to s_beg) for exact newest-first score == thr ties!
    const int eq_take = meta->blk_eq_take[b];
    if (!pass_thru && eq_take > 0 && thr <= 64) {
        int eq_written = 0;
        const int eq_base_out = meta->blk_eq_off[b];
        for (int rbase = s_end - 1; rbase >= s_beg && eq_written < eq_take; rbase -= 256) {
            const int t = rbase - tid; // tid=0 is newest in chunk!
            const bool in_b = (t >= s_beg);
            const bool is_eq = in_b && ((int) d_scores[t] == thr);
            int chunk_tot = 0;
            const int lidx = block_prefix_sum_256(is_eq, s_warp_counts, chunk_tot);
            if (is_eq && (eq_written + lidx) < eq_take) {
                const int pos = eq_base_out + eq_written + lidx;
                if (pos < K_budget) {
                    d_kv_rows[pos]  = t;
                    d_cap_mask[pos] = mask[t];
                }
            }
            eq_written += chunk_tot;
        }
    }
}

// Kernel 4: Pad trailing [total_out .. K_padded - 1] with safe row 0 + -INF mask
static __global__ void k_cap_pad_tail(
        const CapMeta * __restrict__ meta,
        int32_t       * __restrict__ d_kv_rows,
        half          * __restrict__ d_cap_mask,
        int K_padded) {
    const int filled = min(meta->total_out, K_padded);
    const half neg_inf = __float2half(-INFINITY);
    for (int i = filled + threadIdx.x; i < K_padded; i += blockDim.x) {
        d_kv_rows[i]  = 0;
        d_cap_mask[i] = neg_inf;
    }
}

struct CapKey {
    int device;
    const void * k_buf;
    bool operator==(const CapKey & o) const { return device == o.device && k_buf == o.k_buf; }
};
struct CapKeyHash {
    size_t operator()(const CapKey & k) const {
        return std::hash<const void *>{}(k.k_buf) ^ ((size_t) k.device << 7);
    }
};

struct CapEntry {
    int        device        = -1;
    int        nh_k          = 0;
    int        hd            = 0;
    int64_t    cap_tokens    = 0;
    int64_t    n_written     = 0;     // populated token counter (capped at cap_tokens)
    bool       split_half       = true;
    bool       hadamard_rotated = false;
    bool       kbar_decided     = false; // locked once so early/late middle tokens never mix conventions
    bool       use_own_kbar  = false; // false when MTI already centered eff_src0 or short-start lock
    float    * d_kbar        = nullptr;
    uint64_t * d_cards       = nullptr;
};

struct CapStreamKey {
    int device;
    cudaStream_t stream;
    bool operator==(const CapStreamKey & o) const { return device == o.device && stream == o.stream; }
};
struct CapStreamKeyHash {
    size_t operator()(const CapStreamKey & k) const {
        return std::hash<const void *>{}((const void *) k.stream) ^ ((size_t) k.device << 7);
    }
};

struct CapScratch {
    int       device     = -1;
    int64_t   cap_kv     = 0;
    uint8_t * d_scores   = nullptr;
    int32_t * d_kv_rows  = nullptr;
    half    * d_cap_mask = nullptr;
    CapMeta * d_meta     = nullptr;
};

static std::mutex g_cap_mtx;
static std::atomic<bool> g_cap_has_entries{false};
static std::unordered_map<CapKey, std::unique_ptr<CapEntry>, CapKeyHash> g_cap_map;
static std::unordered_map<CapStreamKey, std::unique_ptr<CapScratch>, CapStreamKeyHash> g_cap_scratches;
// Retired scratches are kept alive until all CapEntries on that device drain in evict_range(),
// so previously captured CUDA graphs referencing an older scratch pointer NEVER hit UAF!
static std::vector<std::unique_ptr<CapScratch>> g_cap_retired_scratches;
static std::atomic<bool> g_cap_logged_active{false};

// Walk up to 16 hops from set_rows src0 to find the originating GGML_OP_ROPE tensor,
// stepping through orthogonal FWHT/Hadamard rotations (GGML_HINT_SRC0_IS_HADAMARD) on src[1]
// while stopping cleanly on ordinary projections (e.g. non-RoPE WK matmuls).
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

static void free_scratch_device(CapScratch * sc) {
    if (!sc) return;
    if (sc->d_scores)   cudaFree(sc->d_scores);
    if (sc->d_kv_rows)  cudaFree(sc->d_kv_rows);
    if (sc->d_cap_mask) cudaFree(sc->d_cap_mask);
    if (sc->d_meta)     cudaFree(sc->d_meta);
    sc->d_scores = nullptr; sc->d_kv_rows = nullptr; sc->d_cap_mask = nullptr; sc->d_meta = nullptr;
    sc->cap_kv = 0;
}

static bool ensure_cap_scratch_locked(
        int device, cudaStream_t stream, int64_t need_kv, bool capturing, CapScratch *& out) {
    const CapStreamKey sk{ device, stream };
    auto & ptr = g_cap_scratches[sk];
    if (ptr && ptr->cap_kv >= need_kv && ptr->d_meta != nullptr) {
        out = ptr.get();
        return true;
    }
    if (capturing) {
        return false; // never allocate inside CUDA graph capture
    }
    ggml_cuda_set_device(device);
    const int64_t alloc_kv = std::max<int64_t>(need_kv, 4096);
    auto next = std::make_unique<CapScratch>();
    next->device = device;
    if (cudaMalloc(&next->d_scores,   (size_t) alloc_kv * sizeof(uint8_t)) != cudaSuccess ||
        cudaMalloc(&next->d_kv_rows,  (size_t) alloc_kv * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&next->d_cap_mask, (size_t) alloc_kv * sizeof(half))    != cudaSuccess ||
        cudaMalloc(&next->d_meta,     sizeof(CapMeta))                     != cudaSuccess) {
        free_scratch_device(next.get());
        return false;
    }
    next->cap_kv = alloc_kv;
    if (ptr) {
        // Retire old scratch instead of freeing while a captured CUDA graph may still reference it!
        g_cap_retired_scratches.push_back(std::move(ptr));
    }
    ptr = std::move(next);
    out = ptr.get();
    return true;
}

} // namespace

bool ggml_cuda_kv_captchalogue_enabled() {
    return get_cap_config().enabled;
}

void ggml_cuda_kv_captchalogue_on_set_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst,
        bool already_mti_centered) {
    const auto & cfg = get_cap_config();
    if (!cfg.enabled) return;
    if (!cap_device_supported(ctx.device)) return;
    if (!src0 || !src1 || !dst || !dst->data) return;
    if (src0->type != GGML_TYPE_F32 || src0->nb[0] != sizeof(float)) return;
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return;
    if (src1->type != GGML_TYPE_I64 && src1->type != GGML_TYPE_I32) return;

    // Strictly K-cache writes only!
    const bool is_k = (std::strstr(src1->name, "k_idxs") != nullptr) ||
                      (std::strstr(dst->name,  "k_l")    != nullptr);
    if (!is_k) return;

    const int64_t D  = src0->ne[0];
    const int64_t nt = src0->ne[1];
    const int64_t cap_tokens = dst->ne[1];
    if (D < 64 || nt <= 0 || cap_tokens < cfg.min_kv) return;

    // Strictly detect RoPE layout from GGML_OP_ROPE (stepping through Hadamard KV rotation if present);
    // refuse unknown/non-RoPE layouts instead of silently guessing!
    int hd = 0;
    bool split_half = false;
    bool hadamard_rotated = false;
    if (const ggml_tensor * rope = find_rope_ancestor(src0, hadamard_rotated)) {
        const int r_hd = (int) rope->ne[0];
        if (r_hd == 64 || r_hd == 128 || r_hd == 256) {
            hd = r_hd;
            const int n_dims = ((const int32_t *) rope->op_params)[1];
            const int mode   = ((const int32_t *) rope->op_params)[2];
            split_half = (mode != GGML_ROPE_TYPE_NORMAL) && (n_dims == hd);
        }
    }
    if (hd == 0) {
        if (cfg.rope_force < 0) {
            return; // refuse unknown RoPE layout when auto-detecting!
        }
        // Only honor manual override if D is divisible by 128
        if (D % 128 != 0) return;
        hd = 128;
    }
    if (cfg.rope_force == 0) split_half = false;
    if (cfg.rope_force == 1) split_half = true;
    if (D % hd != 0) return;
    const int nh_k = (int) (D / hd);
    if (nh_k <= 0 || nh_k > 64) return;

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(ctx.stream(), &cap_status) == cudaSuccess &&
                            cap_status != cudaStreamCaptureStatusNone);

    const CapKey key{ ctx.device, dst->data };
    std::lock_guard<std::mutex> lock(g_cap_mtx);

    auto it = g_cap_map.find(key);
    CapEntry * entry = nullptr;
    if (it != g_cap_map.end()) {
        entry = it->second.get();
        if (entry->nh_k != nh_k || entry->hd != hd || entry->cap_tokens < cap_tokens) {
            return;
        }
    } else {
        if (capturing) return;
        ggml_cuda_set_device(ctx.device);
        auto ne = std::make_unique<CapEntry>();
        ne->device     = ctx.device;
        ne->nh_k       = nh_k;
        ne->hd         = hd;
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
        g_cap_map.emplace(key, std::move(ne));
        g_cap_has_entries.store(true, std::memory_order_release);
    }

    const int64_t s01 = (int64_t) (src0->nb[1] / sizeof(float));

    // Lock card-centering convention cleanly once so middle tokens never mix centered & uncentered cards:
    //   - If BEL_KV_MTI=1 already centered eff_src0, hash eff_src0 directly (exact post-MTI sign geometry!).
    //   - Otherwise, compute d_kbar once on the first nt>=16 write while <= CAP_N_SINKS tokens exist
    //     (slots 0..3 are pinned sinks and never scored). If > CAP_N_SINKS tokens already exist before
    //     any nt>=16 chunk, permanently lock uncentered so all scored middle tokens stay consistent.
    if (!entry->kbar_decided) {
        if (already_mti_centered) {
            entry->kbar_decided = true;
            entry->use_own_kbar = false;
        } else if (nt >= 16 && entry->n_written <= CAP_N_SINKS) {
            k_cap_compute_kbar<<<(int) ((D + 255) / 256), 256, 0, ctx.stream()>>>(
                    (const float *) src0->data, entry->d_kbar, D, nt, s01);
            CUDA_CHECK(cudaGetLastError());
            entry->kbar_decided = true;
            entry->use_own_kbar = true;
        } else if (entry->n_written + nt > CAP_N_SINKS) {
            entry->kbar_decided = true;
            entry->use_own_kbar = false;
        }
    }

    const int64_t total = nt * (int64_t) nh_k;
    const int blocks = (int) ((total + 255) / 256);
    if (src1->type == GGML_TYPE_I64) {
        k_cap_punch_cards<int64_t><<<blocks, 256, 0, ctx.stream()>>>(
                (const float *) src0->data, (const int64_t *) src1->data,
                entry->use_own_kbar ? entry->d_kbar : nullptr,
                entry->d_cards, nt, s01, entry->cap_tokens, nh_k, hd, entry->split_half);
    } else {
        k_cap_punch_cards<int32_t><<<blocks, 256, 0, ctx.stream()>>>(
                (const float *) src0->data, (const int32_t *) src1->data,
                entry->use_own_kbar ? entry->d_kbar : nullptr,
                entry->d_cards, nt, s01, entry->cap_tokens, nh_k, hd, entry->split_half);
    }
    CUDA_CHECK(cudaGetLastError());

    entry->n_written = std::min<int64_t>(entry->cap_tokens, entry->n_written + nt);
}

bool ggml_cuda_kv_captchalogue_prepare(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst,
        ggml_tensor & cap_dst,
        ggml_tensor & cap_kv_rows,
        ggml_tensor & cap_mask) {
    const auto & cfg = get_cap_config();
    if (!cfg.enabled || !g_cap_has_entries.load(std::memory_order_acquire)) {
        return false;
    }
    if (!cap_device_supported(ctx.device)) return false;

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    // Hard guards BEFORE any allocation or kernel launch:
    //   - reject existing kv_rows (src[5]), learned attn_sinks (src[4]), indexed bias, ALiBi (max_bias!=0), softcap
    if (!Q || !K || !V || !mask || dst->src[4] != nullptr || dst->src[5] != nullptr) return false;
    if (ggml_flash_attn_ext_bias_is_indexed(dst)) return false;

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    std::memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    std::memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) return false;

    // Strict shape & contiguity checks
    if (Q->type != GGML_TYPE_F32 || Q->nb[0] != sizeof(float) || Q->ne[1] != 1 || Q->ne[3] != 1) return false;
    if (K->ne[0] != V->ne[0] || K->ne[2] != V->ne[2] || K->ne[3] != 1 || V->ne[3] != 1) return false;
    if (Q->ne[2] <= 0 || Q->ne[2] > 64 || K->ne[2] <= 0 || K->ne[2] > 64 || (Q->ne[2] % K->ne[2]) != 0) return false;
    if (mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(half)) return false;
    if (mask->ne[0] != K->ne[1] || mask->ne[1] < 1 || mask->ne[2] != 1 || mask->ne[3] != 1) return false;

    const int n_kv = (int) K->ne[1];
    if (n_kv < cfg.min_kv) return false;

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(ctx.stream(), &cap_status) == cudaSuccess &&
                            cap_status != cudaStreamCaptureStatusNone);

    const CapKey key{ ctx.device, K->data };
    std::lock_guard<std::mutex> lock(g_cap_mtx);

    auto it = g_cap_map.find(key);
    if (it == g_cap_map.end()) return false;
    const CapEntry * entry = it->second.get();
    if (!entry || entry->hd != (int) K->ne[0] || entry->nh_k != (int) K->ne[2] || n_kv > entry->cap_tokens) {
        return false;
    }

    // Activation & budget sized from POPULATED tokens (n_written clamped to n_kv), NOT full -c capacity!
    const int n_pop = (int) std::min<int64_t>((int64_t) n_kv, entry->n_written);
    if (!cfg.test_pass_through) {
        if (n_pop < cfg.min_kv) return false;
        if (cfg.keep_frac >= 0.999f) return false; // keep=1.0 bypasses screener completely!
    }
    const int K_raw = cfg.test_pass_through
            ? n_kv
            : std::max(cfg.min_keep, (int) std::lround((double) n_pop * cfg.keep_frac) + CAP_N_SINKS + cfg.local_window);
    const int K_padded = std::min(n_kv, ((K_raw + FATTN_KQ_STRIDE - 1) / FATTN_KQ_STRIDE) * FATTN_KQ_STRIDE);
    if (!cfg.test_pass_through && (K_padded >= n_pop || K_padded >= n_kv)) {
        return false; // nothing to drop -> bypass screener completely!
    }
    if (K_padded % FATTN_KQ_STRIDE != 0 || K_padded <= 0) {
        return false;
    }

    CapScratch * sc = nullptr;
    if (!ensure_cap_scratch_locked(ctx.device, ctx.stream(), (int64_t) n_kv, capturing, sc)) {
        return false;
    }

    // Assemble candidate cap_dst FIRST and verify fattn kernel support BEFORE launching any kernel!
    std::memset(&cap_kv_rows, 0, sizeof(cap_kv_rows));
    cap_kv_rows.type  = GGML_TYPE_I32;
    cap_kv_rows.ne[0] = K_padded;
    cap_kv_rows.ne[1] = 1;
    cap_kv_rows.ne[2] = 1;
    cap_kv_rows.ne[3] = 1;
    cap_kv_rows.nb[0] = sizeof(int32_t);
    cap_kv_rows.nb[1] = (size_t) K_padded * sizeof(int32_t);
    cap_kv_rows.nb[2] = cap_kv_rows.nb[1];
    cap_kv_rows.nb[3] = cap_kv_rows.nb[1];
    cap_kv_rows.data  = sc->d_kv_rows;

    std::memset(&cap_mask, 0, sizeof(cap_mask));
    cap_mask.type  = GGML_TYPE_F16;
    cap_mask.ne[0] = K_padded;
    cap_mask.ne[1] = 1;
    cap_mask.ne[2] = 1;
    cap_mask.ne[3] = 1;
    cap_mask.nb[0] = sizeof(half);
    cap_mask.nb[1] = (size_t) K_padded * sizeof(half);
    cap_mask.nb[2] = cap_mask.nb[1];
    cap_mask.nb[3] = cap_mask.nb[1];
    cap_mask.data  = sc->d_cap_mask;

    cap_dst        = *dst;
    cap_dst.src[3] = &cap_mask;
    cap_dst.src[5] = &cap_kv_rows;

    if (!ggml_cuda_flash_attn_ext_supported(ctx.device, &cap_dst)) {
        return false; // zero kernels launched, zero misleading ACTIVE log!
    }

    const int nsm = std::max(1, ggml_cuda_info().devices[ctx.device].nsm);
    const int grid_mb = std::max(1, std::min({ CAP_MAX_BLOCKS, nsm, (n_kv + 511) / 512 }));
    const int q_s02 = (int) (Q->nb[2] / sizeof(float));
    cudaStream_t st = ctx.stream();

    k_cap_prep_meta<<<1, 256, 0, st>>>(
            (const float *) Q->data, (const half *) mask->data, sc->d_meta,
            n_kv, (int) entry->cap_tokens, (int) Q->ne[2], entry->hd, q_s02, cfg.local_window, entry->split_half, grid_mb);
    CUDA_CHECK(cudaGetLastError());

    k_cap_score_mb<<<grid_mb, 256, 0, st>>>(
            (const half *) mask->data, entry->d_cards, sc->d_meta, sc->d_scores,
            (int) Q->ne[2], entry->nh_k, entry->hd, K_padded);
    CUDA_CHECK(cudaGetLastError());

    k_cap_plan_det<<<1, 32, 0, st>>>(sc->d_meta, K_padded);
    CUDA_CHECK(cudaGetLastError());

    k_cap_compact_det_mb<<<grid_mb, 256, 0, st>>>(
            (const half *) mask->data, sc->d_scores, sc->d_meta, sc->d_kv_rows, sc->d_cap_mask,
            K_padded, K_padded);
    CUDA_CHECK(cudaGetLastError());

    k_cap_pad_tail<<<1, 256, 0, st>>>(sc->d_meta, sc->d_kv_rows, sc->d_cap_mask, K_padded);
    CUDA_CHECK(cudaGetLastError());

    if (cfg.verbose && !g_cap_logged_active.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                "[kv-captchalogue] ACTIVE (det multi-SM=%d): %d-bit %s cards, n_pop=%d/n_kv=%d -> K_kept=%d (%.1f%% skipped, local=%d)\n",
                grid_mb, (entry->hd == 64 ? 32 : 64),
                entry->hadamard_rotated ? "Hadamard SimHash"
                    : (entry->split_half ? "Low-Freq NeoX RoPE" : "Low-Freq Norm/NoPE RoPE"),
                n_pop, n_kv, K_padded, 100.0 * (1.0 - (double) K_padded / std::max(1, n_pop)), cfg.local_window);
    }

    return true;
}

void ggml_cuda_kv_captchalogue_evict_range(int device, const void * base, size_t size) {
    if (!g_cap_has_entries.load(std::memory_order_acquire) || !base || size == 0) {
        return;
    }
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;

    // Extract entries/scratches to free under lock, then UNLOCK before cudaDeviceSynchronize + cudaFree!
    std::vector<std::unique_ptr<CapEntry>>   entries_to_free;
    std::vector<std::unique_ptr<CapScratch>> scratches_to_free;

    {
        std::lock_guard<std::mutex> lock(g_cap_mtx);
        bool dev_has_remaining = false;
        for (auto it = g_cap_map.begin(); it != g_cap_map.end(); ) {
            const uintptr_t p = (uintptr_t) it->first.k_buf;
            if (it->first.device == device && p >= lo && p < hi) {
                entries_to_free.push_back(std::move(it->second));
                it = g_cap_map.erase(it);
            } else {
                if (it->first.device == device) dev_has_remaining = true;
                ++it;
            }
        }
        if (entries_to_free.empty()) {
            return;
        }
        // Only free active + retired scratches for this device once no live CapEntry remains on it!
        if (!dev_has_remaining) {
            for (auto it = g_cap_scratches.begin(); it != g_cap_scratches.end(); ) {
                if (it->first.device == device) {
                    scratches_to_free.push_back(std::move(it->second));
                    it = g_cap_scratches.erase(it);
                } else {
                    ++it;
                }
            }
            for (auto it = g_cap_retired_scratches.begin(); it != g_cap_retired_scratches.end(); ) {
                if ((*it) && (*it)->device == device) {
                    scratches_to_free.push_back(std::move(*it));
                    it = g_cap_retired_scratches.erase(it);
                } else {
                    ++it;
                }
            }
        }
        if (g_cap_map.empty()) {
            g_cap_has_entries.store(false, std::memory_order_release);
            g_cap_logged_active.store(false, std::memory_order_relaxed);
        }
    }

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
