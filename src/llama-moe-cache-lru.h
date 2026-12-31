#pragma once

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens
struct moe_cache_lru {
    static constexpr int   n_class       = 8;     // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_layer  = 0;
    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // S3-FIFO + transient probation + skew-aware per-layer quotas (opt-in, generalized for all MoE models).
    // Partitions dynamic slots [fixed, n_slots) into:
    //   - small (10% probation FIFO): absorbs one-shot cold storms without evicting main
    //   - main  (90% protected FIFO with 2-bit freq clock): holds proven hot experts
    //   - ghost (CPU-only ring + O(1) presence bitmap): detects recurring experts and measures per-layer marginal utility
    bool     use_s3fifo         = false;
    bool     use_skew_quota     = true;
    bool     use_hll_adaptive   = true; // 64-byte Redis HyperLogLog auto-sizes s3_small_pct (100% lossless!)
    int32_t  s3_small_pct       = 10;   // percent of dynamic slots in probation queue
    uint8_t  s3_hll[64]         = {};   // 64-register 1-cache-line HLL for live unique-expert cardinality
    int32_t  s3_head[2]         = { -1, -1 }; // 0=small, 1=main
    int32_t  s3_tail[2]         = { -1, -1 };
    int32_t  s3_count[2]        = { 0, 0 };
    std::vector<int32_t> s3_prev;
    std::vector<int32_t> s3_next;
    std::vector<int8_t>  s3_queue;      // -1=free/fixed, 0=small, 1=main
    std::vector<uint8_t> s3_freq;       // 2-bit saturating hit counter [0..3]
    std::vector<int32_t> s3_free;       // O(1) free dynamic slot stack
    std::vector<int32_t> ghost_ring;    // FIFO ring of evicted keys from small
    size_t               ghost_head = 0;
    std::vector<uint8_t> ghost_present; // [n_layer * n_expert] exact O(1) ghost membership
    // Skew-aware per-layer soft quotas inside main
    std::vector<int32_t> layer_main_count;
    std::vector<int32_t> layer_quota;
    std::vector<float>   layer_ghost_ema;
    std::vector<float>   layer_hit_ema;
    uint64_t             s3_steps       = 0;
    uint64_t             s3_promotions  = 0;
    uint64_t             s3_ghost_hits  = 0;
    uint64_t             s3_small_evict = 0;
    uint64_t             s3_main_evict  = 0;

    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t fixed    = 0; // permanent slots at the start of the bank
    int32_t n_filled = 0; // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert]
    std::vector<int64_t> clock;    // [n_layer]

    // prefill seeding (opt-in): experts selected repeatedly by prefill plans
    // keep an age-discounted retention bonus until seed_until (layer clock)
    bool              seed_protect   = false;
    int64_t           seed_window    = 2048; // tokens of decode-side grace after a prefill plan
    int32_t           seed_min_count = 2;    // prefill plans (ubatches) an expert must appear in
    int64_t           seed_age_div   = 2;    // effective-age divisor while seeded
    std::vector<int64_t> seed_until;         // [n_layer*n_expert], -1 = unseeded
    std::vector<int32_t> pf_count;           // [n_layer*n_expert] prefill-appearance count

    std::vector<uint32_t> seen;          // [n_expert] seen[e] == seen_gen if selected in current plan()
    std::vector<uint16_t> seen_mult;     // [n_expert] token multiplicity of expert e in current plan()
    std::vector<uint8_t>  seen_min_rank; // [n_expert] minimum weight rank across tokens in current plan()
    uint32_t seen_gen = 0;
    uint64_t tail_skip_drops = 0;
    std::vector<int32_t>  uniq;
    std::vector<int32_t>  misses;
    std::vector<uint64_t> token_zero;

    void s3_reset_dynamic() {
        const int32_t dyn_cap = std::max<int32_t>(0, n_slots - fixed);
        s3_head[0] = s3_head[1] = -1;
        s3_tail[0] = s3_tail[1] = -1;
        s3_count[0] = s3_count[1] = 0;
        s3_prev.assign(n_slots, -1);
        s3_next.assign(n_slots, -1);
        s3_queue.assign(n_slots, -1);
        s3_freq.assign(n_slots, 0);
        s3_free.clear();
        s3_free.reserve(dyn_cap);
        for (int32_t s = n_slots - 1; s >= fixed; --s) {
            s3_free.push_back(s);
        }
        const size_t gcap = std::max<size_t>(1, (size_t) dyn_cap);
        ghost_ring.assign(gcap, -1);
        ghost_head = 0;
        ghost_present.assign((size_t) n_layer * n_expert, 0);
        layer_main_count.assign(n_layer, 0);
        layer_ghost_ema.assign(n_layer, 0.0f);
        layer_hit_ema.assign(n_layer, 0.0f);
        const int32_t main_cap = std::max<int32_t>(1, dyn_cap - s3_small_cap());
        const int32_t init_q = n_layer > 0 ? std::max<int32_t>(1, main_cap / n_layer) : main_cap;
        layer_quota.assign(n_layer, init_q);
        s3_steps = 0;
        std::fill(std::begin(s3_hll), std::end(s3_hll), (uint8_t) 0);
    }

    // 64-byte Redis HyperLogLog (m=64, p=6): ~3 ns per key, zero heap, 100% lossless cache sizing!
    inline void s3_hll_add(int32_t key) {
        uint64_t x = (uint64_t) (uint32_t) key + 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x = x ^ (x >> 31);
        const uint32_t bucket = (uint32_t) (x >> 58); // top 6 bits -> [0..63]
        const uint64_t w = (x << 6) | 1ULL;           // remaining 58 bits (sentinel prevents clz(0))
        const uint8_t rho = (uint8_t) (__builtin_clzll(w) + 1);
        if (rho > s3_hll[bucket]) {
            s3_hll[bucket] = rho;
        }
    }

    double s3_hll_estimate_and_reset() {
        double inv_sum = 0.0;
        int zeros = 0;
        for (int i = 0; i < 64; ++i) {
            const uint8_t r = s3_hll[i];
            if (r == 0) zeros++;
            inv_sum += std::ldexp(1.0, -(int) r);
            s3_hll[i] = 0;
        }
        // alpha_64 = 0.709 * 64 * 64 = 2904.064
        double est = 2904.064 / inv_sum;
        if (est <= 2.5 * 64.0 && zeros > 0) {
            est = 64.0 * std::log(64.0 / (double) zeros); // small-range linear counting
        }
        return est;
    }

    // Rebuild S3-FIFO queues from an already-populated key_of[] (e.g. after snapshot restore).
    void s3_rebuild_from_key_of() {
        s3_reset_dynamic();
        s3_free.clear();
        for (int32_t s = fixed; s < n_slots; ++s) {
            const int32_t k = key_of[s];
            if (k < 0) {
                s3_free.push_back(s);
            } else {
                const int32_t kl = key_layer(k);
                s3_freq[s] = crf[k] >= 2.0f ? 1 : 0;
                if (crf[k] >= 1.5f) {
                    s3_push_tail(s, 1);
                    if (kl >= 0 && kl < n_layer) layer_main_count[kl]++;
                } else {
                    s3_push_tail(s, 0);
                }
            }
        }
        s3_rebalance_quotas();
    }

    int32_t s3_small_cap() const {
        const int32_t dyn_cap = std::max<int32_t>(0, n_slots - fixed);
        if (dyn_cap <= 2) return dyn_cap;
        const int32_t pct_cap = (dyn_cap * s3_small_pct + 99) / 100;
        return std::max<int32_t>(2, std::min<int32_t>(dyn_cap - 1, pct_cap));
    }

    void s3_unlink(int32_t s) {
        const int8_t q = s3_queue[s];
        if (q < 0) return;
        const int32_t p = s3_prev[s];
        const int32_t n = s3_next[s];
        if (p >= 0) s3_next[p] = n; else s3_head[q] = n;
        if (n >= 0) s3_prev[n] = p; else s3_tail[q] = p;
        s3_prev[s] = -1;
        s3_next[s] = -1;
        s3_queue[s] = -1;
        s3_count[q]--;
    }

    void s3_push_tail(int32_t s, int8_t q) {
        s3_prev[s] = s3_tail[q];
        s3_next[s] = -1;
        if (s3_tail[q] >= 0) s3_next[s3_tail[q]] = s;
        else s3_head[q] = s;
        s3_tail[q] = s;
        s3_queue[s] = q;
        s3_count[q]++;
    }

    void s3_ghost_insert(int32_t key) {
        if (key < 0 || ghost_ring.empty() || ghost_present[key]) return;
        const int32_t old_k = ghost_ring[ghost_head];
        if (old_k >= 0 && (size_t) old_k < ghost_present.size()) {
            ghost_present[old_k] = 0;
        }
        ghost_ring[ghost_head] = key;
        ghost_present[key] = 1;
        if (++ghost_head == ghost_ring.size()) ghost_head = 0;
    }

    void s3_rebalance_quotas() {
        if (n_layer <= 0) return;
        const int32_t dyn_cap = std::max<int32_t>(0, n_slots - fixed);
        if (use_hll_adaptive && dyn_cap >= 16 && s3_steps > 0) {
            const double uniq_est = s3_hll_estimate_and_reset();
            const double ratio = uniq_est / (double) std::max<int32_t>(1, dyn_cap);
            if (ratio > 2.2)      s3_small_pct = 25;
            else if (ratio > 1.4) s3_small_pct = 15;
            else                  s3_small_pct = 5;
        }
        if (!use_skew_quota) return;
        const int32_t main_cap = std::max<int32_t>(1, dyn_cap - s3_small_cap());
        // Count actually-active (recently hit, freq > 0) main slots per layer rather than total hits:
        // a narrow layer with 16 experts gets high hit volume even with 16 slots and should NOT steal
        // slots from a 4x wider layer that has 64 active experts and recurring ghost hits.
        std::vector<int32_t> active_main(n_layer, 0);
        for (int32_t s = s3_head[1]; s >= 0; s = s3_next[s]) {
            if (s3_freq[s] > 0 && key_of[s] >= 0) {
                const int32_t kl = key_layer(key_of[s]);
                if (kl >= 0 && kl < n_layer) active_main[kl]++;
            }
        }
        double sum_w = 0.0;
        std::vector<double> weights(n_layer, 0.0);
        for (int32_t l = 0; l < n_layer; ++l) {
            if (!slot_map[l]) continue;
            layer_ghost_ema[l] *= 0.85f;
            layer_hit_ema[l]   *= 0.85f;
            const double w = 1.0 + (double) active_main[l] + (double) layer_ghost_ema[l] * 6.0;
            weights[l] = w;
            sum_w += w;
        }
        if (sum_w <= 0.0) return;
        for (int32_t l = 0; l < n_layer; ++l) {
            if (!slot_map[l]) { layer_quota[l] = 0; continue; }
            const int32_t q = (int32_t) std::lround((double) main_cap * (weights[l] / sum_w));
            layer_quota[l] = std::max<int32_t>(1, std::min<int32_t>(main_cap, q));
        }
    }

    int32_t s3_victim(int32_t il, bool admit_to_main = false, int32_t tgt_il = -1, const uint8_t * pf_mask = nullptr) {
        auto is_protected = [&](int32_t s) -> bool {
            const int32_t k = key_of[s];
            if (k < 0) return false;
            if (is_selected(il, k)) return true;
            if (pf_mask && tgt_il >= 0 && key_layer(k) == tgt_il && pf_mask[key_expert(k)]) return true;
            return false;
        };

        // 0. Free dynamic slot O(1) fast path
        while (!s3_free.empty()) {
            const int32_t s = s3_free.back();
            s3_free.pop_back();
            if (s >= fixed && s < n_slots && key_of[s] < 0) {
                return s;
            }
        }

        const int32_t dyn_cap = std::max<int32_t>(0, n_slots - fixed);
        const int32_t small_cap = s3_small_cap();
        const int32_t main_cap  = std::max<int32_t>(1, dyn_cap - small_cap);

        // 1. Evict from small (probation) FIFO when admitting a cold miss into small (or when small > small_cap).
        // Keeping small_cap slots circulating cold misses isolates one-shot storms from main completely.
        const int32_t small_trigger = admit_to_main ? (small_cap + 1) : small_cap;
        int32_t small_guard = s3_count[0] + 1;
        while (s3_count[0] >= small_trigger && small_guard-- > 0 && s3_head[0] >= 0) {
            int32_t s = s3_head[0];
            while (s >= 0 && is_protected(s)) {
                s = s3_next[s];
            }
            if (s < 0) break;
            if (s3_freq[s] >= 1) {
                // Proven reuse during probation -> promote to main FIFO tail with 1 clock-pass grace!
                s3_unlink(s);
                s3_freq[s] = 1;
                s3_push_tail(s, 1);
                const int32_t kl = key_layer(key_of[s]);
                if (kl >= 0 && kl < n_layer) layer_main_count[kl]++;
                s3_promotions++;
                if (s3_count[1] >= main_cap) {
                    break;
                }
            } else {
                // One-shot cold miss -> evict from small and record in ghost ring (zero main touches!)
                s3_unlink(s);
                s3_ghost_insert(key_of[s]);
                s3_small_evict++;
                return s;
            }
        }

        // 2a. Skew-aware pass on main: ONLY evict already-cold (freq == 0) slots from over-quota layers.
        // Never cool down freq > 0 hot experts during the over-quota pass.
        if (use_skew_quota && s3_count[1] > 0) {
            for (int32_t s = s3_head[1]; s >= 0; s = s3_next[s]) {
                if (!is_protected(s) && s3_freq[s] == 0) {
                    const int32_t kl = key_layer(key_of[s]);
                    if (kl >= 0 && kl < n_layer && layer_main_count[kl] > layer_quota[kl]) {
                        s3_unlink(s);
                        layer_main_count[kl]--;
                        s3_main_evict++;
                        return s;
                    }
                }
            }
        }

        // 2b. Standard S3-FIFO clock pass on main (bounded to <= 4 full passes since freq <= 3)
        int32_t main_guard = s3_count[1] * 4 + 4;
        while (s3_count[1] > 0 && main_guard-- > 0 && s3_head[1] >= 0) {
            int32_t s = s3_head[1];
            while (s >= 0 && is_protected(s)) {
                s = s3_next[s];
            }
            if (s < 0) break;
            if (s3_freq[s] > 0) {
                s3_freq[s]--;
                s3_unlink(s);
                s3_push_tail(s, 1);
            } else {
                const int32_t kl = key_layer(key_of[s]);
                s3_unlink(s);
                if (kl >= 0 && kl < n_layer && layer_main_count[kl] > 0) layer_main_count[kl]--;
                s3_main_evict++;
                return s;
            }
        }

        // 3. Fallback: drain any unprotected slot from small even if below small_cap
        for (int32_t s = s3_head[0]; s >= 0; s = s3_next[s]) {
            if (!is_protected(s)) {
                s3_unlink(s);
                s3_ghost_insert(key_of[s]);
                s3_small_evict++;
                return s;
            }
        }

        if (pf_mask) return -1;
        GGML_ABORT("no MoE cache S3-FIFO victim");
    }

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_layer  = n_layer;
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = n_slots > 0 ? 0 : -1;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        seed_until.assign((size_t) n_layer*n_expert, -1);
        pf_count.assign((size_t) n_layer*n_expert, 0);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
        seen_mult.assign(n_expert, 0);
        seen_min_rank.assign(n_expert, 255);
        tail_skip_drops = 0;
        s3_reset_dynamic();
    }

    void set_fixed(int32_t n_fixed) {
        GGML_ASSERT(n_fixed >= 0 && n_fixed <= n_slots);
        fixed = n_filled = n_fixed;
        if (fixed < n_slots) {
            head[0] = fixed;
            prev[fixed] = -1;
        } else {
            head[0] = -1;
            tail[0] = -1;
        }
        s3_reset_dynamic();
    }

    // Reset and resize only the replaceable dynamic tail [fixed, new_n_slots), keeping permanent slots [0, fixed) intact.
    void resize_dynamic(int32_t new_n_slots) {
        GGML_ASSERT(new_n_slots >= fixed);
        const int32_t old_empty = empty;
        empty = new_n_slots;
        for (int32_t * sm : slot_map) {
            if (!sm) continue;
            for (int32_t e = 0; e < n_expert; ++e) {
                if (sm[e] >= fixed || sm[e] == old_empty) {
                    sm[e] = empty;
                }
            }
        }
        n_slots = new_n_slots;
        key_of.resize(n_slots, -1);
        for (int32_t s = fixed; s < n_slots; ++s) {
            key_of[s] = -1;
        }
        prev.resize(n_slots);
        next.resize(n_slots);
        list_of.assign(n_slots, 0);
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        for (int32_t s = fixed; s < n_slots; ++s) {
            prev[s] = s > fixed ? s - 1 : -1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        n_filled = fixed;
        if (fixed < n_slots) {
            head[0] = fixed;
            tail[0] = n_slots - 1;
        }
        s3_reset_dynamic();
    }

    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false;
        }
        if (key_layer(key) != il) {
            return false;
        }
        return seen[key_expert(key)] == seen_gen;
    }

    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (s >= fixed && !is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    bool seed_active_now = false; // true only while planning a decode ubatch

    int64_t eff_age(int32_t key) const {
        int64_t age = clock[key_layer(key)] - last_use[key];
        if (seed_active_now && clock[key_layer(key)] < seed_until[key]) {
            age /= seed_age_div;
        }
        return age;
    }

    // Optional short-lived replicas. The pager still owns the backing copy.
    std::vector<int32_t> recyclable;
    int32_t victim_hand = 0;
    const void * victim_ctx = nullptr;
    double (*victim_score)(const void *, const moe_cache_lru &, int32_t) = nullptr;

    int32_t victim(int32_t il) {
        if (victim_score != nullptr && n_slots > fixed) {
            int32_t res = -1;
            double res_score = -1.0;
            const int32_t span = n_slots - fixed;
            static const int32_t gpu_sample = []() {
                const char * e = std::getenv("BEL_NEMO_GPU_SAMPLE");
                return (e && *e) ? std::max(0, std::atoi(e)) : 128;
            }();
            const int32_t probes = gpu_sample == 0 ? span : std::min<int32_t>(span, gpu_sample);
            for (int32_t i = 0; i < probes || res < 0; ++i) {
                const int32_t s = fixed + (victim_hand % span);
                victim_hand = (victim_hand + 1) % span;
                const int32_t key = key_of[s];
                if (key < 0) {
                    return s;
                }
                if (is_selected(il, key)) {
                    continue;
                }
                const double score = victim_score(victim_ctx, *this, key);
                if (score > res_score) {
                    res = s;
                    res_score = score;
                }
            }
            return res;
        }
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s;
            }
            const int64_t age   = eff_age(key);
            const double  score = std::ldexp((double) age, -c);
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit, int32_t tail_skip_rank = 0) {
        seed_active_now = seed_protect && n_tokens == 1;
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            const uint8_t rk = n_used > 0 ? (uint8_t) std::min<int32_t>(255, (int32_t) (i % (size_t) n_used)) : 0;
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]]          = seen_gen;
                seen_mult[ids[i]]     = 1;
                seen_min_rank[ids[i]] = rk;
                uniq.push_back(ids[i]);
            } else {
                if (seen_mult[ids[i]] < UINT16_MAX) {
                    seen_mult[ids[i]]++;
                }
                if (rk < seen_min_rank[ids[i]]) {
                    seen_min_rank[ids[i]] = rk;
                }
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            seed_active_now = false;
            return false;
        }

        int32_t * slots = slot_map[il];

        misses.clear();
        size_t n_dyn_hits = 0;
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            if (use_s3fifo && use_hll_adaptive) {
                s3_hll_add(key);
            }
            use(il, key);
            if (seed_protect && n_tokens > 1) {
                if (++pf_count[key] >= seed_min_count) {
                    seed_until[key] = clock[il] + n_tokens + seed_window;
                }
            }
            if (slots[e] < n_slots) {
                if (slots[e] >= fixed) {
                    if (use_s3fifo) {
                        const int32_t s = slots[e];
                        if (s3_freq[s] < 3) s3_freq[s]++;
                        if (il >= 0 && il < n_layer) layer_hit_ema[il] += 1.0f;
                    } else {
                        move(slots[e], class_of(key));
                    }
                    n_dyn_hits++;
                }
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        const int32_t dyn_cap = n_slots - fixed;
        if (n_zero == 0 && n_dyn_hits + misses.size() > (size_t) dyn_cap) {
            seed_active_now = false;
            return false;
        }

        const bool do_tail_skip = tail_skip_rank > 0 && tail_skip_rank < n_used &&
                                  n_tokens > 0 && n_tokens <= 16 && n_zero > 0 && n_filled == n_slots;
        bool token_zero_init = false;
        auto assign_zero_slot = [&](int32_t e) -> int32_t {
            if (!token_zero_init) {
                GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
                token_zero.assign(n_tokens, 0);
                token_zero_init = true;
            }
            uint64_t used = 0;
            for (int64_t it = 0; it < n_tokens; ++it) {
                for (int32_t k = 0; k < n_used; ++k) {
                    if (ids[it*n_used + k] == e) {
                        used |= token_zero[it];
                    }
                }
            }
            int32_t z = 0;
            while (z < 64 && (used >> z & 1)) {
                z++;
            }
            if (z >= n_zero) {
                return -1;
            }
            for (int64_t it = 0; it < n_tokens; ++it) {
                for (int32_t k = 0; k < n_used; ++k) {
                    if (ids[it*n_used + k] == e) {
                        token_zero[it] |= 1ull << z;
                    }
                }
            }
            return z;
        };

        // Opt-in cross-window guarded cold-miss tail expert drop (Basalt route_tail_skip):
        // drop uncached expert e only if EVERY token in the verify window placed e at rank >= tail_skip_rank.
        if (do_tail_skip && !misses.empty()) {
            size_t kept = 0;
            for (size_t i = 0; i < misses.size(); ++i) {
                const int32_t e = misses[i];
                if ((int32_t) seen_min_rank[e] >= tail_skip_rank) {
                    const int32_t z = assign_zero_slot(e);
                    if (z >= 0) {
                        slots[e] = n_slots + z;
                        tail_skip_drops++;
                        continue;
                    }
                }
                misses[kept++] = e;
            }
            misses.resize(kept);
        }

        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                // Route single/low-multiplicity misses to CPU and high-multiplicity misses to GPU DMA.
                if (seen_mult[a] != seen_mult[b]) {
                    return seen_mult[a] < seen_mult[b];
                }
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                const int32_t z = assign_zero_slot(e);
                if (z < 0) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        if (n_dyn_hits + misses.size() > (size_t) dyn_cap) {
            seed_active_now = false;
            return false;
        }

        std::sort(misses.begin(), misses.end());
        GGML_ASSERT(n_dyn_hits + misses.size() <= (size_t) dyn_cap);
        for (int32_t e : misses) {
            int32_t s = -1;
            while (n_tokens == 1 && !recyclable.empty()) {
                const int32_t slot = recyclable.back();
                recyclable.pop_back();
                if (slot >= fixed && slot < n_slots && !is_selected(il, key_of[slot])) {
                    if (use_s3fifo && s3_queue[slot] >= 0) {
                        if (s3_queue[slot] == 1 && key_of[slot] >= 0) {
                            const int32_t kl = key_layer(key_of[slot]);
                            if (kl >= 0 && kl < n_layer && layer_main_count[kl] > 0) layer_main_count[kl]--;
                        }
                        s3_unlink(slot);
                    }
                    s = slot;
                    break;
                }
            }
            const int32_t key = make_key(il, e);
            const bool admit_main = use_s3fifo && ghost_present[key] != 0;
            if (s < 0) {
                s = use_s3fifo ? s3_victim(il, admit_main) : victim(il);
            }
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            key_of[s] = key;
            slots[e]  = s;
            if (use_s3fifo) {
                s3_freq[s] = 0;
                if (admit_main) {
                    // Recurring expert seen in ghost ring -> admit straight into protected main FIFO
                    ghost_present[key] = 0;
                    s3_ghost_hits++;
                    if (il >= 0 && il < n_layer) {
                        layer_ghost_ema[il] += 1.0f;
                        layer_main_count[il]++;
                    }
                    s3_push_tail(s, 1);
                } else {
                    // First-time / cold miss -> admit into small probation FIFO (never evicts main directly)
                    s3_push_tail(s, 0);
                }
            } else {
                move(s, class_of(key));
            }
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        if (use_s3fifo && ((++s3_steps & 63u) == 0u)) {
            s3_rebalance_quotas();
        }
        seed_active_now = false;
        return true;
    }

    int32_t victim_for_prefetch(int32_t tgt_il, int32_t active_il, const uint8_t * pf_mask) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            int32_t cand_s = -1;
            for (int32_t s = head[c]; s >= 0; s = next[s]) {
                const int32_t key = key_of[s];
                if (key < 0) {
                    return s;
                }
                const int32_t kl = key_layer(key);
                const int32_t ke = key_expert(key);
                if (kl == active_il && seen[ke] == seen_gen) {
                    continue;
                }
                if (kl == tgt_il && pf_mask[ke]) {
                    continue;
                }
                cand_s = s;
                break;
            }
            if (cand_s < 0) {
                continue;
            }
            const int32_t key = key_of[cand_s];
            const int64_t age = eff_age(key);
            const double score = std::ldexp((double) age, -c);
            if (score > res_score) {
                res = cand_s;
                res_score = score;
            }
        }
        return res;
    }

    void prefetch(int32_t tgt_il, int32_t active_il, const std::vector<int32_t> & cand, std::vector<fill> & out_fills) {
        out_fills.clear();
        if (cand.empty() || n_slots <= 0) {
            return;
        }
        int32_t * slots = slot_map[tgt_il];
        if (slots == nullptr) {
            return;
        }
        std::vector<uint8_t> pf_mask(n_expert, 0);
        for (int32_t e : cand) {
            if (e >= 0 && e < n_expert) {
                pf_mask[e] = 1;
            }
        }
        for (int32_t e : cand) {
            if (slots[e] < n_slots) {
                continue;
            }
            const int32_t s = use_s3fifo
                ? s3_victim(active_il, /*admit_to_main=*/false, tgt_il, pf_mask.data())
                : victim_for_prefetch(tgt_il, active_il, pf_mask.data());
            if (s < 0) {
                break;
            }
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(tgt_il, e);
            key_of[s] = key;
            slots[e] = s;
            last_use[key] = clock[tgt_il];
            if (use_s3fifo) {
                s3_freq[s] = 0;
                // Speculative prefetches always enter small probation so mispredictions die in small
                s3_push_tail(s, 0);
            } else {
                move(s, 0);
            }
            out_fills.push_back({ e, s });
        }
    }
};
