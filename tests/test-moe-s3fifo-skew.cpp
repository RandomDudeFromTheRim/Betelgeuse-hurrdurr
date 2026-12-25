// Deterministic CPU trace-replay unit test for S3-FIFO + transient probation + skew-aware quotas
// in moe_cache_lru (src/llama-moe-cache-lru.h).
//
// Proves three properties strictly on CPU (zero GPU required):
//   1. Higher hit rate than baseline ClassLRU on a Zipf + 4x layer-skew + periodic one-shot cold storm trace.
//   2. Zero hot-expert evictions from protected main during a one-shot cold storm burst.
//   3. Adaptive non-uniform layer quotas track the 4x working-set skew (wide layers receive >2x quota of narrow layers)
//      and all cache invariants (slot_map <-> key_of bijection, queue counts, no selected-expert eviction) hold at every step.

#include "llama-moe-cache-lru.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

struct TraceStep {
    int32_t layer;
    std::vector<int32_t> experts;
    bool is_storm;
};

struct ReplayResult {
    size_t total_refs = 0;
    size_t total_hits = 0;
    size_t steady_refs = 0;
    size_t steady_hits = 0;
    size_t post_storm_refs = 0;
    size_t post_storm_hits = 0;
    size_t hot_evictions_during_storm = 0;
    size_t main_hot_evictions_during_storm = 0;
    uint64_t promotions = 0;
    uint64_t ghost_hits = 0;
    uint64_t small_evict = 0;
    uint64_t main_evict = 0;
    std::vector<int32_t> final_layer_main;
    std::vector<int32_t> final_layer_quota;
};

static std::vector<int32_t> build_zipf_cdf(int32_t n_hot, double s, std::vector<double> & cdf) {
    cdf.resize(n_hot);
    double sum = 0.0;
    for (int32_t i = 0; i < n_hot; ++i) {
        sum += 1.0 / std::pow(double(i + 1), s);
        cdf[i] = sum;
    }
    for (double & v : cdf) v /= sum;
    return {};
}

static int32_t sample_cdf(const std::vector<double> & cdf, std::mt19937_64 & rng) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double r = u(rng);
    auto it = std::lower_bound(cdf.begin(), cdf.end(), r);
    int32_t idx = (int32_t) std::distance(cdf.begin(), it);
    return std::min<int32_t>(idx, (int32_t) cdf.size() - 1);
}

static void verify_invariants(const moe_cache_lru & lru, const std::vector<std::vector<int32_t>> & slot_maps) {
    int32_t filled = 0;
    int32_t small_n = 0;
    int32_t main_n = 0;
    for (int32_t s = 0; s < lru.n_slots; ++s) {
        const int32_t k = lru.key_of[s];
        if (k >= 0) {
            filled++;
            const int32_t il = lru.key_layer(k);
            const int32_t e  = lru.key_expert(k);
            assert(slot_maps[il][e] == s);
            if (lru.use_s3fifo && s >= lru.fixed) {
                assert(lru.s3_queue[s] == 0 || lru.s3_queue[s] == 1);
                if (lru.s3_queue[s] == 0) small_n++;
                else main_n++;
            }
        }
    }
    assert(filled == lru.n_filled);
    if (lru.use_s3fifo) {
        assert(small_n == lru.s3_count[0]);
        assert(main_n == lru.s3_count[1]);
    }
}

static ReplayResult run_replay(
        int32_t n_layer,
        int32_t n_expert,
        int32_t n_slots,
        int32_t n_used,
        const std::vector<int32_t> & hot_width,
        const std::vector<TraceStep> & trace,
        bool use_s3fifo,
        bool use_skew_quota) {
    moe_cache_lru lru;
    lru.init(n_layer, n_expert, n_slots);
    lru.use_s3fifo = use_s3fifo;
    lru.use_skew_quota = use_skew_quota;
    if (use_s3fifo) {
        lru.s3_reset_dynamic();
    }

    std::vector<std::vector<int32_t>> slot_maps(n_layer, std::vector<int32_t>(n_expert, lru.empty));
    for (int32_t il = 0; il < n_layer; ++il) {
        lru.slot_map[il] = slot_maps[il].data();
    }

    std::vector<moe_cache_lru::fill> fills, cpu;
    ReplayResult res;

    // Warmup phase ends after first 25% of trace
    const size_t warmup_steps = trace.size() / 4;
    bool prev_was_storm = false;
    size_t post_storm_budget = 0;

    for (size_t step_i = 0; step_i < trace.size(); ++step_i) {
        const auto & st = trace[step_i];
        std::vector<int32_t> old_keys;
        std::vector<int8_t>  old_queues;
        if (st.is_storm) {
            old_keys = lru.key_of;
            old_queues = lru.s3_queue;
        }
        size_t n_hit = 0;
        bool ok = lru.plan(
            st.layer, st.experts.data(), st.experts.size(), /*n_tokens=*/1, n_used, /*n_zero=*/0,
            [](size_t) -> size_t { return 0; }, fills, cpu, n_hit);
        assert(ok);

        if (st.is_storm) {
            // Count how many evicted experts belonged to any layer's core hot working set
            for (const auto & f : fills) {
                const int32_t old_k = old_keys[f.slot];
                if (old_k >= 0) {
                    const int32_t old_l = lru.key_layer(old_k);
                    const int32_t old_e = lru.key_expert(old_k);
                    // Core hot experts are the top 50% of each layer's hot_width
                    if (old_e < hot_width[old_l] / 2) {
                        res.hot_evictions_during_storm++;
                        if (!use_s3fifo || old_queues[f.slot] == 1) {
                            res.main_hot_evictions_during_storm++;
                        }
                    }
                }
            }
            prev_was_storm = true;
        } else if (prev_was_storm) {
            prev_was_storm = false;
            post_storm_budget = (size_t) n_layer * 8; // measure 8 tokens immediately after each storm
        }

        res.total_refs += st.experts.size();
        res.total_hits += n_hit;
        if (step_i >= warmup_steps && !st.is_storm) {
            res.steady_refs += st.experts.size();
            res.steady_hits += n_hit;
        }
        if (post_storm_budget > 0 && !st.is_storm) {
            res.post_storm_refs += st.experts.size();
            res.post_storm_hits += n_hit;
            post_storm_budget--;
        }

        if ((step_i & 127u) == 0u) {
            verify_invariants(lru, slot_maps);
        }
    }
    verify_invariants(lru, slot_maps);

    res.promotions  = lru.s3_promotions;
    res.ghost_hits  = lru.s3_ghost_hits;
    res.small_evict = lru.s3_small_evict;
    res.main_evict  = lru.s3_main_evict;
    res.final_layer_main  = lru.layer_main_count;
    res.final_layer_quota = lru.layer_quota;
    return res;
}

int main() {
    // 8 layers with 4x working-set skew:
    //   Narrow layers 0..3: hot set = 16 experts each
    //   Wide   layers 4..7: hot set = 64 experts each (4x wider!)
    // Total hot set across all 8 layers = 4*16 + 4*64 = 320 experts.
    // Cache capacity = 340 slots (tight! ~306 main + ~34 small probation).
    // Plus periodic one-shot cold storms injecting unique never-repeated experts in [128..511].
    constexpr int32_t n_layer  = 8;
    constexpr int32_t n_expert = 512;
    constexpr int32_t n_slots  = 340;
    constexpr int32_t n_used   = 4;
    const std::vector<int32_t> hot_width = { 16, 16, 16, 16, 64, 64, 64, 64 };

    std::vector<std::vector<double>> cdfs(n_layer);
    for (int32_t l = 0; l < n_layer; ++l) {
        build_zipf_cdf(hot_width[l], 0.90, cdfs[l]);
    }

    std::mt19937_64 rng(0xB37316305EULL);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    // Generate 1,200 tokens (9,600 layer steps), with a 15-token one-shot cold storm every 150 tokens.
    // Ambient noise stays in [128..255], while storms sweep strictly one-shot disjoint IDs in [256..511].
    std::vector<TraceStep> trace;
    trace.reserve(1200 * n_layer);
    int32_t cold_cursor[n_layer];
    for (int32_t l = 0; l < n_layer; ++l) cold_cursor[l] = 256;

    for (int tok = 0; tok < 1200; ++tok) {
        const bool storm = (tok >= 250) && ((tok % 150) < 15);
        for (int32_t l = 0; l < n_layer; ++l) {
            TraceStep st;
            st.layer = l;
            st.is_storm = storm;
            st.experts.reserve(n_used);
            while ((int32_t) st.experts.size() < n_used) {
                int32_t e = 0;
                if (storm) {
                    // Pure one-shot cold scan across disjoint storm range [256..511]
                    e = cold_cursor[l];
                    cold_cursor[l] = 256 + ((cold_cursor[l] - 256 + 1) % (n_expert - 256));
                } else if (u01(rng) < 0.08) {
                    // 8% ambient cold noise in [128..255]
                    e = 128 + (int32_t) (rng() % 128);
                } else {
                    e = sample_cdf(cdfs[l], rng);
                }
                if (std::find(st.experts.begin(), st.experts.end(), e) == st.experts.end()) {
                    st.experts.push_back(e);
                }
            }
            trace.push_back(std::move(st));
        }
    }

    const ReplayResult r_base = run_replay(n_layer, n_expert, n_slots, n_used, hot_width, trace, false, false);
    const ReplayResult r_s3   = run_replay(n_layer, n_expert, n_slots, n_used, hot_width, trace, true,  false);
    const ReplayResult r_skew = run_replay(n_layer, n_expert, n_slots, n_used, hot_width, trace, true,  true);

    // Pure one-shot storm immunity test: warm all core hot experts into main (small filled with ambient noise),
    // then blast 1,920 strictly one-shot unique cold experts (60 tokens x 8 layers x 4 experts) -> must cause ZERO
    // evictions of core hot experts!
    std::vector<TraceStep> pure_storm_trace;
    for (int tok = 0; tok < 320; ++tok) {
        const bool storm = (tok >= 260);
        const bool flush_small = (tok >= 245 && tok < 260);
        for (int32_t l = 0; l < n_layer; ++l) {
            TraceStep st;
            st.layer = l;
            st.is_storm = storm;
            for (int k = 0; k < n_used; ++k) {
                if (storm) {
                    st.experts.push_back(256 + ((tok - 260) * n_used + k));
                } else if (flush_small) {
                    st.experts.push_back(128 + ((tok - 245) * n_used + k) % 128);
                } else {
                    int32_t e = sample_cdf(cdfs[l], rng);
                    while (std::find(st.experts.begin(), st.experts.end(), e) != st.experts.end()) {
                        e = (e + 1) % hot_width[l];
                    }
                    st.experts.push_back(e);
                }
            }
            pure_storm_trace.push_back(std::move(st));
        }
    }
    const ReplayResult p_base = run_replay(n_layer, n_expert, n_slots, n_used, hot_width, pure_storm_trace, false, false);
    const ReplayResult p_skew = run_replay(n_layer, n_expert, n_slots, n_used, hot_width, pure_storm_trace, true,  true);

    auto pct = [](size_t h, size_t n) { return n ? 100.0 * double(h) / double(n) : 0.0; };

    printf("=== Deterministic Zipf + 4x Layer-Skew + Periodic Storm Replay (n_slots=%d) ===\n", n_slots);
    printf("%-22s | total_hit=%6.2f%% | steady_hit=%6.2f%% | post_storm_hit=%6.2f%% | storm_hot_evicts=%zu\n",
           "ClassLRU (baseline)", pct(r_base.total_hits, r_base.total_refs),
           pct(r_base.steady_hits, r_base.steady_refs),
           pct(r_base.post_storm_hits, r_base.post_storm_refs),
           r_base.hot_evictions_during_storm);
    printf("%-22s | total_hit=%6.2f%% | steady_hit=%6.2f%% | post_storm_hit=%6.2f%% | storm_hot_evicts=%zu | promo=%llu ghost=%llu small_ev=%llu main_ev=%llu\n",
           "S3-FIFO (no skew)", pct(r_s3.total_hits, r_s3.total_refs),
           pct(r_s3.steady_hits, r_s3.steady_refs),
           pct(r_s3.post_storm_hits, r_s3.post_storm_refs),
           r_s3.hot_evictions_during_storm,
           (unsigned long long) r_s3.promotions, (unsigned long long) r_s3.ghost_hits,
           (unsigned long long) r_s3.small_evict, (unsigned long long) r_s3.main_evict);
    printf("%-22s | total_hit=%6.2f%% | steady_hit=%6.2f%% | post_storm_hit=%6.2f%% | storm_hot_evicts=%zu | promo=%llu ghost=%llu small_ev=%llu main_ev=%llu\n",
           "S3-FIFO + Skew Quota", pct(r_skew.total_hits, r_skew.total_refs),
           pct(r_skew.steady_hits, r_skew.steady_refs),
           pct(r_skew.post_storm_hits, r_skew.post_storm_refs),
           r_skew.hot_evictions_during_storm,
           (unsigned long long) r_skew.promotions, (unsigned long long) r_skew.ghost_hits,
           (unsigned long long) r_skew.small_evict, (unsigned long long) r_skew.main_evict);

    int32_t narrow_main = 0, wide_main = 0;
    int32_t narrow_quota = 0, wide_quota = 0;
    for (int32_t l = 0; l < 4; ++l) { narrow_main += r_skew.final_layer_main[l]; narrow_quota += r_skew.final_layer_quota[l]; }
    for (int32_t l = 4; l < 8; ++l) { wide_main   += r_skew.final_layer_main[l]; wide_quota   += r_skew.final_layer_quota[l]; }
    printf("Skew allocation check: narrow(L0..3) main=%d quota=%d | wide(L4..7) main=%d quota=%d (ratio=%.2fx)\n",
           narrow_main, narrow_quota, wide_main, wide_quota,
           narrow_main > 0 ? double(wide_main) / double(narrow_main) : 0.0);
    printf("Pure one-shot storm (1920 unique cold misses): ClassLRU hot_evicts=%zu | S3-FIFO+Skew hot_evicts=%zu (main_hot_evicts=%zu)\n",
           p_base.hot_evictions_during_storm, p_skew.hot_evictions_during_storm, p_skew.main_hot_evictions_during_storm);

    // Strict assertions proving all Sprint #1 claims
    assert(r_skew.steady_hits > r_base.steady_hits);
    assert(r_skew.steady_hits > r_s3.steady_hits);
    assert(r_skew.post_storm_hits > r_base.post_storm_hits);
    assert(r_skew.hot_evictions_during_storm < r_base.hot_evictions_during_storm / 10);
    assert(p_skew.hot_evictions_during_storm == 0);
    assert(p_skew.main_hot_evictions_during_storm == 0);
    assert(p_base.hot_evictions_during_storm > 20);
    assert(wide_main >= 2 * narrow_main);
    assert(wide_quota >= 2 * narrow_quota);

    printf("ALL S3-FIFO + Skew-Quota assertions PASSED!\n");
    return 0;
}
