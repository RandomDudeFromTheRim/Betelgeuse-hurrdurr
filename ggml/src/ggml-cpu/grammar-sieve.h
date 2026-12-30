#pragma once

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_compute_params;
struct ggml_tensor;

// Exact pre-lm_head sparse vec_dot over grammar-allowed rows for single-token decode.
// Returns true if dst was fully computed (disallowed rows set to -INFINITY).
bool ggml_cpu_grammar_sieve_mul_mat(
        const struct ggml_compute_params * params,
              struct ggml_tensor         * dst);

#ifdef __cplusplus
}
#endif
