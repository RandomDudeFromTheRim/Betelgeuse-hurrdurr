#pragma once

#include "common.cuh"

// Opt-in sm_86-tuned 2-stage Continuous-h x 1-bit LUT lm_head sieve + pre-lm_head
// exact grammar allow-list skipping for single-token decode (B = 1).
// Returns true if the op was computed here, false to fall through to stock mmvq/cublas.
bool ggml_cuda_lmhead_sieve_mul_mat(ggml_backend_cuda_context & ctx,
                                    const ggml_tensor * src0,
                                    const ggml_tensor * src1,
                                    ggml_tensor * dst);

// Returns true if dynamic per-token grammar allow-list mode would intercept this op
// (used to avoid capturing a stale grammar mask into a static CUDA Graph).
bool ggml_cuda_lmhead_sieve_needs_graph_bypass(const ggml_tensor * op);

// Release any cached 1-bit index entries whose weight pointer falls in [base, base + size).
void ggml_cuda_lmhead_sieve_evict_range(int device, const void * base, size_t size);
