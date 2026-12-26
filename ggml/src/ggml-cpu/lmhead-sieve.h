#pragma once

#include <stdbool.h>

struct ggml_compute_params;
struct ggml_tensor;

#ifdef __cplusplus
extern "C" {
#endif

// Opt-in 2-stage Continuous-h x 1-bit vpshufb LUT lm_head sieve for single-token
// decode (B = 1) on large-vocab output projections (enabled via BEL_LMHEAD_SIEVE=1).
// Returns true if the op was computed here, false to fall through to the stock path.
bool ggml_cpu_lmhead_sieve_mul_mat(const struct ggml_compute_params * params,
                                   struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif
