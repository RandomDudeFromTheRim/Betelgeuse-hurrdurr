#include "lmhead-sieve.h"

#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

struct SieveConfig {
    bool    enabled   = false;
    bool    use_norm  = true;
    bool    verbose   = false;
    int64_t top_k     = 2048;
    int64_t min_vocab = 32768;
};

static int64_t parse_env_i64(const char * name, int64_t def_val) {
    const char * s = std::getenv(name);
    if (!s || !*s) {
        return def_val;
    }
    char * end = nullptr;
    long long v = std::strtoll(s, &end, 10);
    if (end == s) {
        return def_val;
    }
    return (int64_t) v;
}

static SieveConfig parse_sieve_config() {
    SieveConfig cfg;
    cfg.enabled   = parse_env_i64("BEL_LMHEAD_SIEVE", 0) != 0;
    cfg.use_norm  = parse_env_i64("BEL_LMHEAD_SIEVE_USE_NORM", 1) != 0;
    cfg.verbose   = parse_env_i64("BEL_LMHEAD_SIEVE_VERBOSE", 0) != 0;
    cfg.top_k     = std::max<int64_t>(64, parse_env_i64("BEL_LMHEAD_SIEVE_K", 2048));
    cfg.min_vocab = std::max<int64_t>(1024, parse_env_i64("BEL_LMHEAD_SIEVE_MIN_VOCAB", 32768));
    return cfg;
}

static const SieveConfig & get_sieve_config() {
    static const SieveConfig cfg = parse_sieve_config();
    return cfg;
}

struct ScoreIdx {
    float   score;
    int32_t idx;
};

struct MinHeapCmp {
    bool operator()(const ScoreIdx & a, const ScoreIdx & b) const noexcept {
        return a.score > b.score; // smallest score at top (heap[0])
    }
};

struct SieveKey {
    const void *   data;
    int64_t        D;
    int64_t        V;
    enum ggml_type type;

    bool operator==(const SieveKey & o) const noexcept {
        return data == o.data && D == o.D && V == o.V && type == o.type;
    }
};

struct SieveEntry {
    SieveKey key;
    int64_t  n_blocks      = 0; // (V + 31) / 32
    int64_t  n_groups      = 0; // D / 4
    int64_t  n_byte_groups = 0; // D / 8
    bool     built         = false;

    // 1-bit sign matrix packed for AVX2 vpshufb:
    // layout: [n_blocks][n_byte_groups][32] bytes
    // byte (vb, bg, lv) packs 8 consecutive sign bits for row v = vb*32 + lv:
    //   lo nibble = channels [8*bg + 0 .. 8*bg + 3]
    //   hi nibble = channels [8*bg + 4 .. 8*bg + 7]
    std::vector<uint8_t> w_lut_packed;

    // Per-row L2 norm ||w_v||_2 (padded to n_blocks * 32)
    std::vector<float> w_norm;

    // Per-op scratch buffers (coordinated via ggml_barrier across params->threadpool)
    std::vector<int8_t>                lut_i8;     // [n_groups * 16]
    std::vector<uint8_t>               h_quant;    // quantized src1 for exact vec_dot
    std::vector<std::vector<ScoreIdx>> local_top;  // [nth]
    std::vector<ScoreIdx>              merged_top;
    std::vector<int32_t>               cand_idx;
};

static std::mutex                              g_cache_mtx;
static std::vector<std::unique_ptr<SieveEntry>> g_cache;
static SieveEntry *                            g_active_entry = nullptr;

static inline void sieve_barrier(const struct ggml_compute_params * params) {
    if (params->nth > 1 && params->threadpool != nullptr) {
        ggml_barrier(params->threadpool);
    }
}

static SieveEntry * get_or_create_entry(const struct ggml_tensor * src0, enum ggml_type vec_dot_type, int nth) {
    const SieveKey key{ src0->data, src0->ne[0], src0->ne[1], src0->type };
    std::lock_guard<std::mutex> lock(g_cache_mtx);

    for (auto & ptr : g_cache) {
        if (ptr->key == key) {
            if ((int) ptr->local_top.size() < nth) {
                ptr->local_top.resize(nth);
            }
            return ptr.get();
        }
    }

    // Cap cache size to avoid unbounded growth across model reloads
    if (g_cache.size() >= 4) {
        g_cache.erase(g_cache.begin());
    }

    auto entry = std::make_unique<SieveEntry>();
    entry->key           = key;
    entry->n_blocks      = (key.V + 31) / 32;
    entry->n_groups      = key.D / 4;
    entry->n_byte_groups = key.D / 8;
    entry->built         = false;

    entry->w_lut_packed.assign((size_t) entry->n_blocks * (size_t) entry->n_byte_groups * 32u, 0u);
    entry->w_norm.assign((size_t) entry->n_blocks * 32u, 0.0f);
    entry->lut_i8.resize((size_t) entry->n_groups * 16u);
    if (vec_dot_type != GGML_TYPE_F32) {
        entry->h_quant.resize(ggml_row_size(vec_dot_type, key.D));
    }
    entry->local_top.resize(std::max(1, nth));

    SieveEntry * raw = entry.get();
    g_cache.push_back(std::move(entry));
    return raw;
}

static void build_entry_slice(SieveEntry * entry,
                              const struct ggml_tensor * src0,
                              int ith,
                              int nth) {
    const int64_t D             = entry->key.D;
    const int64_t V             = entry->key.V;
    const int64_t n_blocks      = entry->n_blocks;
    const int64_t n_byte_groups = entry->n_byte_groups;
    const size_t  nb01          = src0->nb[1];
    const auto    to_float      = ggml_get_type_traits(src0->type)->to_float;
    const bool    is_f32        = (src0->type == GGML_TYPE_F32);

    const int64_t vb0 = (n_blocks * ith) / nth;
    const int64_t vb1 = (n_blocks * (ith + 1)) / nth;

    std::vector<float> row_buf((size_t) D);

    for (int64_t vb = vb0; vb < vb1; ++vb) {
        uint8_t * blk_dst = entry->w_lut_packed.data() + ((size_t) vb * (size_t) n_byte_groups) * 32u;
        for (int lv = 0; lv < 32; ++lv) {
            const int64_t v = vb * 32 + lv;
            if (v >= V) {
                entry->w_norm[vb * 32 + lv] = 0.0f;
                continue;
            }
            const char * row_src = (const char *) src0->data + (size_t) v * nb01;
            const float * row    = nullptr;
            if (is_f32) {
                row = (const float *) row_src;
            } else {
                to_float(row_src, row_buf.data(), D);
                row = row_buf.data();
            }

            double norm2 = 0.0;
            for (int64_t bg = 0; bg < n_byte_groups; ++bg) {
                const float * r = row + bg * 8;
                uint8_t b = 0;
                for (int k = 0; k < 8; ++k) {
                    const float w = r[k];
                    norm2 += (double) w * (double) w;
                    if (w >= 0.0f) {
                        b |= (uint8_t) (1u << k);
                    }
                }
                blk_dst[(size_t) bg * 32u + (size_t) lv] = b;
            }
            entry->w_norm[vb * 32 + lv] = std::sqrt((float) norm2);
        }
    }
}

static void build_activation_lut(const float * h, int64_t D, int8_t * lut_i8) {
    const int64_t n_groups = D / 4;
    float max_g = 1e-12f;
    for (int64_t g = 0; g < n_groups; ++g) {
        const float * hg = h + g * 4;
        const float s = std::fabs(hg[0]) + std::fabs(hg[1]) + std::fabs(hg[2]) + std::fabs(hg[3]);
        if (s > max_g) {
            max_g = s;
        }
    }
    const float scale = 127.0f / max_g;
    for (int64_t g = 0; g < n_groups; ++g) {
        const float h0 = h[g * 4 + 0];
        const float h1 = h[g * 4 + 1];
        const float h2 = h[g * 4 + 2];
        const float h3 = h[g * 4 + 3];
        int8_t * dst   = lut_i8 + g * 16;
        for (int m = 0; m < 16; ++m) {
            const float v = ((m & 1) ? h0 : -h0)
                          + ((m & 2) ? h1 : -h1)
                          + ((m & 4) ? h2 : -h2)
                          + ((m & 8) ? h3 : -h3);
            long q = std::lrintf(v * scale);
            if (q > 127)  q = 127;
            if (q < -127) q = -127;
            dst[m] = (int8_t) q;
        }
    }
}

static void score_block_32(const uint8_t * blk,
                           const int8_t * lut_i8,
                           const float * norm_ptr,
                           int64_t n_byte_groups,
                           bool use_norm,
                           float out_scores[32]) {
#if defined(__AVX2__)
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    __m256i tot0 = _mm256_setzero_si256();
    __m256i tot1 = _mm256_setzero_si256();
    __m256i tot2 = _mm256_setzero_si256();
    __m256i tot3 = _mm256_setzero_si256();

    // Chunk up to 64 byte-groups (128 nibbles, max 64 * 2 * 127 = 16,256 < 32,767)
    // before widening int16 -> int32 so int16 never overflows for any hidden dim D.
    for (int64_t bg0 = 0; bg0 < n_byte_groups; bg0 += 64) {
        const int64_t bg_end = std::min<int64_t>(bg0 + 64, n_byte_groups);
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();

        for (int64_t bg = bg0; bg < bg_end; ++bg) {
            const int8_t * lp     = lut_i8 + (size_t) bg * 32u;
            const __m256i v_lut_l = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (lp + 0)));
            const __m256i v_lut_h = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (lp + 16)));

            const __m256i raw   = _mm256_loadu_si256((const __m256i *) (blk + (size_t) bg * 32u));
            const __m256i idx_l = _mm256_and_si256(raw, mask_0f);
            const __m256i idx_h = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);

            const __m256i val_l = _mm256_shuffle_epi8(v_lut_l, idx_l);
            const __m256i val_h = _mm256_shuffle_epi8(v_lut_h, idx_h);

            acc0 = _mm256_add_epi16(acc0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(val_l)));
            acc0 = _mm256_add_epi16(acc0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(val_h)));
            acc1 = _mm256_add_epi16(acc1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(val_l, 1)));
            acc1 = _mm256_add_epi16(acc1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(val_h, 1)));
        }

        tot0 = _mm256_add_epi32(tot0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc0)));
        tot1 = _mm256_add_epi32(tot1, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc0, 1)));
        tot2 = _mm256_add_epi32(tot2, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc1)));
        tot3 = _mm256_add_epi32(tot3, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc1, 1)));
    }

    __m256 f0 = _mm256_cvtepi32_ps(tot0);
    __m256 f1 = _mm256_cvtepi32_ps(tot1);
    __m256 f2 = _mm256_cvtepi32_ps(tot2);
    __m256 f3 = _mm256_cvtepi32_ps(tot3);

    if (use_norm) {
        f0 = _mm256_mul_ps(f0, _mm256_loadu_ps(norm_ptr + 0));
        f1 = _mm256_mul_ps(f1, _mm256_loadu_ps(norm_ptr + 8));
        f2 = _mm256_mul_ps(f2, _mm256_loadu_ps(norm_ptr + 16));
        f3 = _mm256_mul_ps(f3, _mm256_loadu_ps(norm_ptr + 24));
    }

    _mm256_storeu_ps(out_scores + 0,  f0);
    _mm256_storeu_ps(out_scores + 8,  f1);
    _mm256_storeu_ps(out_scores + 16, f2);
    _mm256_storeu_ps(out_scores + 24, f3);
#else
    int32_t acc[32] = { 0 };
    for (int64_t bg = 0; bg < n_byte_groups; ++bg) {
        const int8_t *  lut_l = lut_i8 + (size_t) bg * 32u;
        const int8_t *  lut_h = lut_l + 16;
        const uint8_t * p     = blk + (size_t) bg * 32u;
        for (int lv = 0; lv < 32; ++lv) {
            const uint8_t b = p[lv];
            acc[lv] += (int32_t) lut_l[b & 0x0F] + (int32_t) lut_h[(b >> 4) & 0x0F];
        }
    }
    for (int lv = 0; lv < 32; ++lv) {
        float s = (float) acc[lv];
        if (use_norm) {
            s *= norm_ptr[lv];
        }
        out_scores[lv] = s;
    }
#endif
}

} // namespace

extern "C" bool ggml_cpu_lmhead_sieve_mul_mat(const struct ggml_compute_params * params,
                                              struct ggml_tensor * dst) {
    const SieveConfig & cfg = get_sieve_config();
    if (!cfg.enabled) {
        return false;
    }

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    // Eligibility: single-token decode (B=1) on large-vocab contiguous non-repacked projection
    if (src0 == nullptr || src1 == nullptr || src0->extra != nullptr) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[1] < cfg.min_vocab || src0->ne[0] < 32 || (src0->ne[0] % 32) != 0) {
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
    if (src0->nb[0] != ggml_type_size(src0->type)) {
        return false;
    }

    const struct ggml_type_traits_cpu * traits_cpu = ggml_get_type_traits_cpu(src0->type);
    if (traits_cpu == nullptr || traits_cpu->vec_dot == nullptr) {
        return false;
    }
    const enum ggml_type vec_dot_type = traits_cpu->vec_dot_type;
    const ggml_from_float_t from_float = ggml_get_type_traits_cpu(vec_dot_type)->from_float;
    if (vec_dot_type != GGML_TYPE_F32 && from_float == nullptr) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 && ggml_get_type_traits(src0->type)->to_float == nullptr) {
        return false;
    }
    if ((src0->ne[0] % ggml_blck_size(src0->type)) != 0 ||
        (src0->ne[0] % ggml_blck_size(vec_dot_type)) != 0) {
        return false;
    }

    const int     ith = params->ith;
    const int     nth = std::max(1, params->nth);
    const int64_t D   = src0->ne[0];
    const int64_t V   = src0->ne[1];
    const int64_t K   = std::min<int64_t>(cfg.top_k, V);

    // Phase 0: Thread 0 looks up (or allocates) the cached 1-bit sign matrix,
    // builds the L1 activation LUT, and quantizes src1 once for exact refinement.
    if (ith == 0) {
        SieveEntry * entry = get_or_create_entry(src0, vec_dot_type, nth);
        g_active_entry = entry;

        const float * h = (const float *) src1->data;
        build_activation_lut(h, D, entry->lut_i8.data());
        if (vec_dot_type != GGML_TYPE_F32) {
            from_float(h, entry->h_quant.data(), D);
        }
    }
    sieve_barrier(params);

    SieveEntry * entry = g_active_entry;

    // One-time parallel build of 1-bit packed weights + L2 row norms
    if (!entry->built) {
        build_entry_slice(entry, src0, ith, nth);
        sieve_barrier(params);
        if (ith == 0) {
            entry->built = true;
            if (cfg.verbose) {
                const double mb = (double) entry->w_lut_packed.size() / (1024.0 * 1024.0);
                std::fprintf(stderr,
                             "[lmhead-sieve] built 1-bit LUT index: V=%lld D=%lld type=%s (%.2f MiB, K=%lld, norm=%d)\n",
                             (long long) V, (long long) D, ggml_type_name(src0->type),
                             mb, (long long) K, (int) cfg.use_norm);
            }
        }
        sieve_barrier(params);
    }

    // Phase 1: Parallel 1-bit vpshufb scan + per-thread exact top-K min-heap + parallel dst floor init
    const int64_t n_blocks      = entry->n_blocks;
    const int64_t n_byte_groups = entry->n_byte_groups;
    const int64_t vb0           = (n_blocks * ith) / nth;
    const int64_t vb1           = (n_blocks * (ith + 1)) / nth;

    float * dst_f32 = (float *) dst->data;
    auto &  heap    = entry->local_top[ith];
    heap.clear();
    heap.reserve((size_t) K + 1u);

    const MinHeapCmp cmp{};
    float            s32[32];
    const float      floor_val = -1e6f;

    for (int64_t vb = vb0; vb < vb1; ++vb) {
        const uint8_t * blk = entry->w_lut_packed.data() + ((size_t) vb * (size_t) n_byte_groups) * 32u;
        const float *   np  = entry->w_norm.data() + (size_t) vb * 32u;
        score_block_32(blk, entry->lut_i8.data(), np, n_byte_groups, cfg.use_norm, s32);

        const int64_t v_base  = vb * 32;
        const int64_t v_count = std::min<int64_t>(32, V - v_base);

        // Initialize this thread's disjoint slice of dst to finite floor
        for (int64_t lv = 0; lv < v_count; ++lv) {
            dst_f32[v_base + lv] = floor_val;
        }

        // Maintain exact per-thread top-K via min-heap
        for (int64_t lv = 0; lv < v_count; ++lv) {
            const float sc = s32[lv];
            if ((int64_t) heap.size() < K) {
                heap.push_back({ sc, (int32_t) (v_base + lv) });
                if ((int64_t) heap.size() == K) {
                    std::make_heap(heap.begin(), heap.end(), cmp);
                }
            } else if (sc > heap[0].score) {
                std::pop_heap(heap.begin(), heap.end(), cmp);
                heap.back() = { sc, (int32_t) (v_base + lv) };
                std::push_heap(heap.begin(), heap.end(), cmp);
            }
        }
    }
    sieve_barrier(params);

    // Phase 2: Thread 0 merges per-thread top-K into exact global top-K candidates
    if (ith == 0) {
        auto & merged = entry->merged_top;
        merged.clear();
        size_t total = 0;
        for (int t = 0; t < nth; ++t) {
            total += entry->local_top[t].size();
        }
        merged.reserve(total);
        for (int t = 0; t < nth; ++t) {
            const auto & lt = entry->local_top[t];
            merged.insert(merged.end(), lt.begin(), lt.end());
        }

        const size_t k_use = std::min<size_t>((size_t) K, merged.size());
        if (merged.size() > k_use) {
            std::nth_element(merged.begin(), merged.begin() + (ptrdiff_t) k_use, merged.end(),
                             [](const ScoreIdx & a, const ScoreIdx & b) {
                                 return a.score > b.score;
                             });
        }

        entry->cand_idx.resize(k_use);
        for (size_t i = 0; i < k_use; ++i) {
            entry->cand_idx[i] = merged[i].idx;
        }
        // Sort candidate row indices so Phase 3 reads src0 in monotonic memory order (better HW prefetch!)
        std::sort(entry->cand_idx.begin(), entry->cand_idx.end());
    }
    sieve_barrier(params);

    // Phase 3: Parallel exact vec_dot refinement on ONLY the top-K candidates
    const int64_t       n_cand  = (int64_t) entry->cand_idx.size();
    const int64_t       c0      = (n_cand * ith) / nth;
    const int64_t       c1      = (n_cand * (ith + 1)) / nth;
    const size_t        nb01    = src0->nb[1];
    const void *        h_vec   = (vec_dot_type == GGML_TYPE_F32) ? src1->data : (const void *) entry->h_quant.data();
    const ggml_vec_dot_t vec_dot = traits_cpu->vec_dot;

    for (int64_t i = c0; i < c1; ++i) {
        const int32_t v = entry->cand_idx[i];
        const void * row_ptr = (const char *) src0->data + (size_t) v * nb01;
        vec_dot((int) D, &dst_f32[v], 0, row_ptr, 0, h_vec, 0, 1);
    }
    sieve_barrier(params);

    return true;
}
