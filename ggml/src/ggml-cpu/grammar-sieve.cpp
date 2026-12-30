#include "grammar-sieve.h"

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

namespace {

static bool grammar_sieve_env_enabled() {
    static const bool enabled = []() {
        const char * s = std::getenv("BEL_GRAMMAR_SIEVE");
        return s != nullptr && std::atoi(s) != 0;
    }();
    return enabled;
}

struct OpState {
    struct ggml_threadpool * pool      = nullptr;
    bool                     active    = false;
    int64_t                  n_allowed = 0;
    std::vector<int32_t>     ids;
};

static std::mutex                            g_op_states_mtx;
static std::vector<std::unique_ptr<OpState>> g_op_states;

static OpState * get_op_state(struct ggml_threadpool * pool, int nth) {
    if (nth <= 1) {
        thread_local OpState tl_state;
        return &tl_state;
    }
    std::lock_guard<std::mutex> lock(g_op_states_mtx);
    for (const auto & entry : g_op_states) {
        if (entry->pool == pool) {
            return entry.get();
        }
    }
    auto state = std::make_unique<OpState>();
    state->pool = pool;
    OpState * ptr = state.get();
    g_op_states.push_back(std::move(state));
    return ptr;
}

static inline void grammar_sieve_barrier(const struct ggml_compute_params * params) {
    if (params->nth > 1) {
        ggml_barrier(params->threadpool);
    }
}

static bool load_allow_snapshot(OpState * state, int64_t vocab_size) {
    state->active    = false;
    state->n_allowed = 0;

    int64_t  allow_vocab = 0;
    uint64_t allow_gen   = 0;

    // Retry briefly if the publisher updates n_allowed between size probe and copy.
    for (int attempt = 0; attempt < 2; ++attempt) {
        const int64_t got = ggml_lmhead_copy_grammar_allow(
                state->ids.data(), (int64_t) state->ids.size(), &allow_vocab, &allow_gen);
        if (got == 0 || allow_vocab != vocab_size) {
            return false;
        }
        if (got > 0) {
            if (got > vocab_size) {
                return false;
            }
            int32_t prev = -1;
            for (int64_t i = 0; i < got; ++i) {
                const int32_t id = state->ids[(size_t) i];
                if (id < 0 || id >= vocab_size || id <= prev) {
                    return false;
                }
                prev = id;
            }
            state->n_allowed = got;
            state->active    = true;
            return true;
        }
        const int64_t need = -got;
        if (need <= 0 || need > vocab_size) {
            return false;
        }
        state->ids.resize((size_t) need);
    }
    return false;
}

} // namespace

extern "C" bool ggml_cpu_grammar_sieve_mul_mat(
        const struct ggml_compute_params * params,
              struct ggml_tensor         * dst) {
    // Gate on the immutable env flag so default runs pay no lock or barrier.
    if (params == nullptr || dst == nullptr || params->use_ref || !grammar_sieve_env_enabled()) {
        return false;
    }

    // Single-token decode only; speculative and batch verification (ne[1] > 1) must run full matmul.
    if (dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    if (src0 == nullptr || src1 == nullptr || dst->src[2] != nullptr || src0->extra != nullptr) {
        return false;
    }
    if (src0->data == nullptr || src1->data == nullptr || dst->data == nullptr) {
        return false;
    }
    if (src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        src0->ne[2] != 1 || src0->ne[3] != 1 ||
        src0->ne[0] != src1->ne[0] || dst->ne[0] != src0->ne[1]) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[0] < 32 || (src0->ne[0] % 32) != 0 || src0->ne[0] > INT_MAX || src0->ne[1] <= 0) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) ||
        src1->nb[0] != sizeof(float) ||
        dst->nb[0]  != sizeof(float)) {
        return false;
    }
    if (src0->nb[1] < ggml_row_size(src0->type, src0->ne[0])) {
        return false;
    }

    const struct ggml_type_traits_cpu * traits_cpu = ggml_get_type_traits_cpu(src0->type);
    if (traits_cpu == nullptr || traits_cpu->vec_dot == nullptr) {
        return false;
    }
    const enum ggml_type    vec_dot_type = traits_cpu->vec_dot_type;
    const ggml_from_float_t from_float   = ggml_get_type_traits_cpu(vec_dot_type)->from_float;
    if (vec_dot_type != GGML_TYPE_F32 && from_float == nullptr) {
        return false;
    }
    if ((src0->ne[0] % ggml_blck_size(src0->type)) != 0 ||
        (src0->ne[0] % ggml_blck_size(vec_dot_type)) != 0) {
        return false;
    }

    const int64_t D = src0->ne[0];
    const int64_t V = src0->ne[1];
    if (vec_dot_type != GGML_TYPE_F32) {
        const size_t need = ggml_row_size(vec_dot_type, D);
        if (params->wdata == nullptr || params->wsize < need) {
            return false;
        }
    }

    const int ith = params->ith;
    const int nth = params->nth;
    if (nth <= 0 || ith < 0 || ith >= nth || (nth > 1 && params->threadpool == nullptr)) {
        return false;
    }

    OpState * state = get_op_state(params->threadpool, nth);
    if (ith == 0) {
        if (load_allow_snapshot(state, V) && vec_dot_type != GGML_TYPE_F32) {
            from_float((const float *) src1->data, params->wdata, D);
        }
    }
    // Thread 0 decides eligibility before the barrier so all threads exit together if inactive.
    grammar_sieve_barrier(params);

    if (!state->active) {
        return false;
    }

    float * dst_f32 = (float *) dst->data;
    const int64_t v0      = (V * ith) / nth;
    const int64_t v1      = (V * (ith + 1)) / nth;
    const float   neg_inf = -std::numeric_limits<float>::infinity();
    for (int64_t v = v0; v < v1; ++v) {
        dst_f32[v] = neg_inf;
    }
    grammar_sieve_barrier(params);

    const int64_t        M       = state->n_allowed;
    const int64_t        c0      = (M * ith) / nth;
    const int64_t        c1      = (M * (ith + 1)) / nth;
    const size_t         nb01    = src0->nb[1];
    const void *         h_vec   = (vec_dot_type == GGML_TYPE_F32) ? src1->data : (const void *) params->wdata;
    const ggml_vec_dot_t vec_dot = traits_cpu->vec_dot;

    for (int64_t i = c0; i < c1; ++i) {
        const int32_t v = state->ids[(size_t) i];
        const void * row_ptr = (const char *) src0->data + (size_t) v * nb01;
        vec_dot((int) D, &dst_f32[v], 0, row_ptr, 0, h_vec, 0, 1);
    }
    grammar_sieve_barrier(params);
    return true;
}
