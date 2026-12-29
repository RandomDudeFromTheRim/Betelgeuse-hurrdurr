#include "kv-captchalogue.cuh"
#include "fattn-common.cuh"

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

namespace {

constexpr int CAP_N_SINKS = 4;

struct CapConfig {
    bool  enabled      = false;
    bool  verbose      = false;
    float keep_frac    = 0.25f;  // fraction of middle KV kept (0.25 = drop 75%)
    int   min_kv       = 1024;   // only activate when n_kv >= min_kv
    int   local_window = 64;     // always preserve latest W_local valid tokens
    int   min_keep     = 256;    // floor on kept rows (multiple of FATTN_KQ_STRIDE=128)
    int   rope_force   = -1;     // -1 = auto, 0 = normal interleaved, 1 = split-half NeoX
};

static float cap_parse_f32_c(const char * s, float def) {
    if (!s || !*s) return def;
    double val = 0.0, frac = 0.1;
    bool in_frac = false, any = false;
    while (*s == ' ' || *s == '\t') ++s;
    for (; *s; ++s) {
        if (*s >= '0' && *s <= '9') {
            any = true;
            if (!in_frac) val = val * 10.0 + (*s - '0');
            else { val += (*s - '0') * frac; frac *= 0.1; }
        } else if ((*s == '.' || *s == ',') && !in_frac) {
            in_frac = true;
        } else {
            break;
        }
    }
    return any ? (float) val : def;
}

static const CapConfig & get_cap_config() {
    static const CapConfig cfg = []() {
        CapConfig c;
        if (const char * s = std::getenv("BEL_KV_CAPTCHALOGUE"))         c.enabled = std::atoi(s) != 0;
        if (const char * s = std::getenv("BEL_KV_CAPTCHALOGUE_VERBOSE")) c.verbose = std::atoi(s) != 0;
        if (const char * s = std::getenv("BEL_KV_CAPTCHALOGUE_KEEP")) {
            float f = cap_parse_f32_c(s, c.keep_frac);
            if (f > 0.02f && f < 0.99f) c.keep_frac = f;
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

// Device-side scratch metadata (all in L2 cache, zero host syncs!)
struct CapMeta {
    uint64_t qcard[64];
    int      hist[65];
    int      last_valid;
    int      n_valid;
    int      n_pinned;
    int      local_start;
    int      thr;
    int      eq_quota;
    int      out_pos;
    int      eq_pos;
};

__device__ __forceinline__ int cap_dim_index(int b, int hd, bool split_half) {
    if (hd == 64) {
        return b;
    }
    if (split_half && hd == 128) {
        return (b < 32) ? (32 + b) : (96 + (b - 32));
    }
    if (split_half && hd == 256) {
        return (b < 32) ? (96 + b) : (224 + (b - 32));
    }
    return (hd - 64) + b;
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

    uint64_t card = 0ULL;
#pragma unroll
    for (int b = 0; b < 64; ++b) {
        const int d = cap_dim_index(b, hd, split_half);
        const float v = kt[d] - (kb ? kb[d] : 0.0f);
        if (v >= 0.0f) {
            card |= (1ULL << b);
        }
    }
    cards[slot * (int64_t) nh_k + kh] = card;
}

// Kernel 0: Punch Q_card[0..nh_q-1] + reset CapMeta + find last_valid from tail of mask (1 block, < 1 us!)
static __global__ void __launch_bounds__(256, 1) k_cap_prep_meta(
        const float * __restrict__ Q,
        const half  * __restrict__ mask,
        CapMeta     * __restrict__ meta,
        int n_kv, int cap_tokens, int nh_q, int hd, int q_s02, int local_window, bool split_half) {
    const int tid = threadIdx.x;
    if (tid < nh_q) {
        const float * qh = Q + (int64_t) tid * q_s02;
        uint64_t qc = 0ULL;
#pragma unroll
        for (int b = 0; b < 64; ++b) {
            const int d = cap_dim_index(b, hd, split_half);
            if (qh[d] >= 0.0f) qc |= (1ULL << b);
        }
        meta->qcard[tid] = qc;
    }
    if (tid < 65) {
        meta->hist[tid] = 0;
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
        meta->last_valid  = s_last;
        meta->n_valid     = s_valid;
        meta->n_pinned    = 0;
        meta->local_start = max(CAP_N_SINKS, s_last - local_window + 1);
        meta->thr         = 65;
        meta->eq_quota    = 0;
        meta->out_pos     = 0;
        meta->eq_pos      = 0;
    }
}

// Kernel 1 (Multi-SM, full 360 GB/s GDDR6!): Score all middle KV tokens with __popcll(~(Q ^ K)) + local SMEM histogram
static __global__ void __launch_bounds__(256, 2) k_cap_score_mb(
        const half     * __restrict__ mask,
        const uint64_t * __restrict__ K_cards,
        CapMeta        * __restrict__ meta,
        uint8_t        * __restrict__ d_scores,
        int nh_q, int nh_k, int K_budget) {
    const int last_valid = meta->last_valid;
    if (last_valid < 0 || meta->n_valid <= K_budget) return;

    __shared__ uint64_t s_qcard[64];
    __shared__ int      s_hist[65];
    __shared__ int      s_pinned;

    const int tid = threadIdx.x;
    if (tid < nh_q) s_qcard[tid] = meta->qcard[tid];
    if (tid < 65)   s_hist[tid]  = 0;
    if (tid == 0)   s_pinned     = 0;
    __syncthreads();

    const int local_start = meta->local_start;
    const int grp = max(1, nh_q / nh_k);
    const int stride = gridDim.x * 256;
    int pinned_local = 0;

    for (int t = blockIdx.x * 256 + tid; t <= last_valid; t += stride) {
        const half mv = mask[t];
        if (!isfinite(__half2float(mv))) {
            d_scores[t] = 255;
            continue;
        }
        if (t < CAP_N_SINKS || t >= local_start) {
            d_scores[t] = 254;
            pinned_local++;
            continue;
        }
        int best = 0;
        const uint64_t * kc_row = K_cards + (int64_t) t * nh_k;
        for (int kh = 0; kh < nh_k; ++kh) {
            const uint64_t kc = kc_row[kh];
            const int q0 = kh * grp;
            for (int g = 0; g < grp; ++g) {
                const int sc = __popcll(~(s_qcard[q0 + g] ^ kc));
                if (sc > best) best = sc;
            }
        }
        d_scores[t] = (uint8_t) best;
        atomicAdd(&s_hist[best], 1);
    }
    if (pinned_local > 0) atomicAdd(&s_pinned, pinned_local);
    __syncthreads();

    if (tid < 65 && s_hist[tid] > 0) {
        atomicAdd(&meta->hist[tid], s_hist[tid]);
    }
    if (tid == 0 && s_pinned > 0) {
        atomicAdd(&meta->n_pinned, s_pinned);
    }
}

// Kernel 2: 1-thread exact integer threshold from 65-bin histogram (~0.3 us!)
static __global__ void k_cap_find_thr(CapMeta * __restrict__ meta, int K_budget) {
    if (threadIdx.x != 0) return;
    if (meta->n_valid <= K_budget) {
        meta->thr = -1;
        meta->eq_quota = 0;
        return;
    }
    const int K_mid = max(0, K_budget - meta->n_pinned);
    int acc = 0;
    int thr = 65;
    int gt_cnt = 0;
    for (int b = 64; b >= 0; --b) {
        const int h = meta->hist[b];
        if (acc + h >= K_mid) {
            thr = b;
            gt_cnt = acc;
            break;
        }
        acc += h;
    }
    meta->thr      = thr;
    meta->eq_quota = max(0, K_mid - gt_cnt);
}

// Helper: warp-aggregated atomicAdd (1 atomic per warp instead of 32!)
__device__ __forceinline__ int warp_alloc_slot(bool take, int * global_counter) {
    const unsigned mask = __ballot_sync(0xFFFFFFFFu, take);
    const int count = __popc(mask);
    if (count == 0) return -1;
    const int lane = threadIdx.x & 31;
    const int leader = __ffs(mask) - 1;
    int base = 0;
    if (lane == leader) {
        base = atomicAdd(global_counter, count);
    }
    base = __shfl_sync(0xFFFFFFFFu, base, leader);
    const int rank = __popc(mask & ((1u << lane) - 1u));
    return take ? (base + rank) : -1;
}

// Kernel 3 (Multi-SM, warp-aggregated!): Compact pinned + (score > thr) + bounded (score == thr) into d_kv_rows/d_cap_mask
static __global__ void __launch_bounds__(256, 2) k_cap_compact_mb(
        const half    * __restrict__ mask,
        const uint8_t * __restrict__ d_scores,
        CapMeta       * __restrict__ meta,
        int32_t       * __restrict__ d_kv_rows,
        half          * __restrict__ d_cap_mask,
        int K_budget, int K_padded) {
    const int last_valid = meta->last_valid;
    const int n_valid    = meta->n_valid;
    if (last_valid < 0) return;
    const int stride     = gridDim.x * 256;
    const int gid        = blockIdx.x * 256 + threadIdx.x;
    // Pad loop bound to warp multiple (32) so __ballot_sync(0xFFFFFFFFu, ...) is 100% warp-convergent!
    const int loop_lim   = ((last_valid + 1 + 31) & ~31);

    // Fast lossless path when everything fits
    if (n_valid <= K_budget) {
        for (int t = gid; t < loop_lim; t += stride) {
            const bool in_b = (t <= last_valid);
            const half mv   = in_b ? mask[t] : __float2half(-INFINITY);
            const bool take = in_b && isfinite(__half2float(mv));
            const int pos = warp_alloc_slot(take, &meta->out_pos);
            if (take && pos >= 0 && pos < K_padded) {
                d_kv_rows[pos]  = t;
                d_cap_mask[pos] = mv;
            }
        }
        return;
    }

    const int thr      = meta->thr;
    const int eq_quota = meta->eq_quota;
    // Scan in reverse (newest -> oldest) so `score == thr` tie-breaking naturally favors recent context!
    for (int idx = gid; idx < loop_lim; idx += stride) {
        const bool in_b  = (idx <= last_valid);
        const int  t     = in_b ? (last_valid - idx) : 0;
        const uint8_t sc = in_b ? d_scores[t] : 255;
        bool take  = in_b && ((sc == 254) || (sc <= 64 && (int) sc > thr));
        bool is_eq = in_b && (!take && sc <= 64 && (int) sc == thr);
        const int eq_slot = warp_alloc_slot(is_eq, &meta->eq_pos);
        if (is_eq && eq_slot >= 0 && eq_slot < eq_quota) {
            take = true;
        }
        const int pos = warp_alloc_slot(take, &meta->out_pos);
        if (take && pos >= 0 && pos < K_budget) {
            d_kv_rows[pos]  = t;
            d_cap_mask[pos] = mask[t];
        }
    }
}

// Kernel 4: Pad trailing [filled .. K_padded - 1] with safe row 0 + -INF mask (1 tiny block)
static __global__ void k_cap_pad_tail(
        const CapMeta * __restrict__ meta,
        int32_t       * __restrict__ d_kv_rows,
        half          * __restrict__ d_cap_mask,
        int K_budget, int K_padded) {
    const int filled = min(meta->out_pos, K_budget);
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
    int        device     = -1;
    int        nh_k       = 0;
    int        hd         = 0;
    int64_t    cap_tokens = 0;
    bool       split_half = true;
    bool       kbar_ready = false;
    float    * d_kbar     = nullptr; // [nh_k * hd]
    uint64_t * d_cards    = nullptr; // [cap_tokens * nh_k]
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
static std::atomic<bool> g_cap_logged_active{false};

static const ggml_tensor * find_rope_ancestor(const ggml_tensor * t) {
    const ggml_tensor * cur = t;
    for (int depth = 0; depth < 5 && cur != nullptr; ++depth) {
        if (cur->op == GGML_OP_ROPE) return cur;
        if (cur->view_src) cur = cur->view_src;
        else if (cur->src[0]) cur = cur->src[0];
        else break;
    }
    return nullptr;
}

static bool ensure_cap_scratch_locked(
        int device, cudaStream_t stream, int64_t need_kv, bool capturing, CapScratch *& out) {
    const CapStreamKey sk{ device, stream };
    auto & ptr = g_cap_scratches[sk];
    if (!ptr) {
        ptr = std::make_unique<CapScratch>();
        ptr->device = device;
    }
    if (ptr->cap_kv >= need_kv && ptr->d_meta != nullptr) {
        out = ptr.get();
        return true;
    }
    if (capturing) {
        return false;
    }
    if (ptr->d_scores || ptr->d_kv_rows || ptr->d_cap_mask || ptr->d_meta) {
        cudaStreamSynchronize(stream);
        if (ptr->d_scores)   cudaFree(ptr->d_scores);
        if (ptr->d_kv_rows)  cudaFree(ptr->d_kv_rows);
        if (ptr->d_cap_mask) cudaFree(ptr->d_cap_mask);
        if (ptr->d_meta)     cudaFree(ptr->d_meta);
        ptr->d_scores = nullptr; ptr->d_kv_rows = nullptr; ptr->d_cap_mask = nullptr; ptr->d_meta = nullptr;
        ptr->cap_kv = 0;
    }
    const int64_t alloc_kv = std::max<int64_t>(need_kv, 4096);
    if (cudaMalloc(&ptr->d_scores,   (size_t) alloc_kv * sizeof(uint8_t)) != cudaSuccess ||
        cudaMalloc(&ptr->d_kv_rows,  (size_t) alloc_kv * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&ptr->d_cap_mask, (size_t) alloc_kv * sizeof(half))    != cudaSuccess ||
        cudaMalloc(&ptr->d_meta,     sizeof(CapMeta))                     != cudaSuccess) {
        if (ptr->d_scores)   cudaFree(ptr->d_scores);
        if (ptr->d_kv_rows)  cudaFree(ptr->d_kv_rows);
        if (ptr->d_cap_mask) cudaFree(ptr->d_cap_mask);
        if (ptr->d_meta)     cudaFree(ptr->d_meta);
        ptr->d_scores = nullptr; ptr->d_kv_rows = nullptr; ptr->d_cap_mask = nullptr; ptr->d_meta = nullptr;
        ptr->cap_kv = 0;
        return false;
    }
    ptr->cap_kv = alloc_kv;
    out = ptr.get();
    return true;
}

} // namespace

void ggml_cuda_kv_captchalogue_on_set_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst) {
    const auto & cfg = get_cap_config();
    if (!cfg.enabled) return;
    if (!src0 || !src1 || !dst || !dst->data) return;
    if (src0->type != GGML_TYPE_F32) return;
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return;
    if (src1->type != GGML_TYPE_I64 && src1->type != GGML_TYPE_I32) return;

    const bool is_k = (std::strstr(src1->name, "k_idxs") != nullptr) ||
                      (std::strstr(dst->name,  "k_l")    != nullptr);
    if (!is_k) return;

    const int64_t D  = src0->ne[0];
    const int64_t nt = src0->ne[1];
    const int64_t cap_tokens = dst->ne[1];
    if (D < 64 || nt <= 0 || cap_tokens < cfg.min_kv) return;

    int hd = 128;
    bool split_half = true;
    if (const ggml_tensor * rope = find_rope_ancestor(src0)) {
        const int r_hd = (int) rope->ne[0];
        if (r_hd == 64 || r_hd == 128 || r_hd == 256) {
            hd = r_hd;
            const int n_dims = ((const int32_t *) rope->op_params)[1];
            const int mode   = ((const int32_t *) rope->op_params)[2];
            split_half = (mode != GGML_ROPE_TYPE_NORMAL) && (n_dims == hd);
        }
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
        auto ne = std::make_unique<CapEntry>();
        ne->device     = ctx.device;
        ne->nh_k       = nh_k;
        ne->hd         = hd;
        ne->cap_tokens = cap_tokens;
        ne->split_half = split_half;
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
    if (!entry->kbar_ready && nt >= 16) {
        k_cap_compute_kbar<<<(int) ((D + 255) / 256), 256, 0, ctx.stream()>>>(
                (const float *) src0->data, entry->d_kbar, D, nt, s01);
        entry->kbar_ready = true;
    }

    const int64_t total = nt * (int64_t) nh_k;
    const int blocks = (int) ((total + 255) / 256);
    if (src1->type == GGML_TYPE_I64) {
        k_cap_punch_cards<int64_t><<<blocks, 256, 0, ctx.stream()>>>(
                (const float *) src0->data, (const int64_t *) src1->data,
                entry->kbar_ready ? entry->d_kbar : nullptr,
                entry->d_cards, nt, s01, entry->cap_tokens, nh_k, hd, entry->split_half);
    } else {
        k_cap_punch_cards<int32_t><<<blocks, 256, 0, ctx.stream()>>>(
                (const float *) src0->data, (const int32_t *) src1->data,
                entry->kbar_ready ? entry->d_kbar : nullptr,
                entry->d_cards, nt, s01, entry->cap_tokens, nh_k, hd, entry->split_half);
    }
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
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!Q || !K || !V || !mask || dst->src[5] != nullptr) return false;

    if (Q->type != GGML_TYPE_F32 || Q->ne[1] != 1 || Q->ne[3] != 1) return false;
    if (K->ne[0] != V->ne[0] || K->ne[1] < cfg.min_kv) return false;
    if (Q->ne[2] > 64 || K->ne[2] > 64 || K->ne[2] <= 0 || (Q->ne[2] % K->ne[2]) != 0) return false;
    if (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[0] != K->ne[1]) return false;
    if (ggml_flash_attn_ext_bias_is_indexed(dst)) return false;

    float logit_softcap = 0.0f;
    std::memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (logit_softcap != 0.0f) return false;

    const int n_kv = (int) K->ne[1];
    const int K_raw = std::max(cfg.min_keep, (int) std::lround((double) n_kv * cfg.keep_frac) + CAP_N_SINKS + cfg.local_window);
    const int K_padded = ((K_raw + FATTN_KQ_STRIDE - 1) / FATTN_KQ_STRIDE) * FATTN_KQ_STRIDE;
    if (K_padded >= n_kv) return false;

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

    CapScratch * sc = nullptr;
    if (!ensure_cap_scratch_locked(ctx.device, ctx.stream(), (int64_t) n_kv, capturing, sc)) {
        return false;
    }

    const int q_s02 = (int) (Q->nb[2] / sizeof(float));
    const int grid_mb = std::max(1, std::min(28, (n_kv + 511) / 512));
    cudaStream_t st = ctx.stream();

    k_cap_prep_meta<<<1, 256, 0, st>>>(
            (const float *) Q->data, (const half *) mask->data, sc->d_meta,
            n_kv, (int) entry->cap_tokens, (int) Q->ne[2], entry->hd, q_s02, cfg.local_window, entry->split_half);
    k_cap_score_mb<<<grid_mb, 256, 0, st>>>(
            (const half *) mask->data, entry->d_cards, sc->d_meta, sc->d_scores,
            (int) Q->ne[2], entry->nh_k, K_padded);
    k_cap_find_thr<<<1, 32, 0, st>>>(sc->d_meta, K_padded);
    k_cap_compact_mb<<<grid_mb, 256, 0, st>>>(
            (const half *) mask->data, sc->d_scores, sc->d_meta, sc->d_kv_rows, sc->d_cap_mask,
            K_padded, K_padded);
    k_cap_pad_tail<<<1, 256, 0, st>>>(sc->d_meta, sc->d_kv_rows, sc->d_cap_mask, K_padded, K_padded);

    if (cfg.verbose && !g_cap_logged_active.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                "[kv-captchalogue] ACTIVE (multi-SM): 64-bit %s RoPE cards (8 B/tok), n_kv=%d -> K_kept=%d (%.1f%% skipped, local=%d)\n",
                entry->split_half ? "Low-Freq NeoX" : "Low-Freq Norm/NoPE",
                n_kv, K_padded, 100.0 * (1.0 - (double) K_padded / n_kv), cfg.local_window);
    }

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
    return true;
}

void ggml_cuda_kv_captchalogue_evict_range(int device, const void * base, size_t size) {
    if (!g_cap_has_entries.load(std::memory_order_acquire) || !base || size == 0) {
        return;
    }
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;
    std::lock_guard<std::mutex> lock(g_cap_mtx);
    bool will_remove = false;
    for (const auto & kv : g_cap_map) {
        const uintptr_t p = (uintptr_t) kv.first.k_buf;
        if (kv.first.device == device && p >= lo && p < hi) { will_remove = true; break; }
    }
    if (!will_remove) return;
    cudaSetDevice(device);
    cudaDeviceSynchronize();
    for (auto it = g_cap_map.begin(); it != g_cap_map.end(); ) {
        const uintptr_t p = (uintptr_t) it->first.k_buf;
        if (it->first.device == device && p >= lo && p < hi) {
            if (it->second) {
                if (it->second->d_kbar)  cudaFree(it->second->d_kbar);
                if (it->second->d_cards) cudaFree(it->second->d_cards);
            }
            it = g_cap_map.erase(it);
        } else {
            ++it;
        }
    }
    if (g_cap_map.empty()) {
        g_cap_has_entries.store(false, std::memory_order_release);
        g_cap_logged_active.store(false, std::memory_order_relaxed);
    }
}
