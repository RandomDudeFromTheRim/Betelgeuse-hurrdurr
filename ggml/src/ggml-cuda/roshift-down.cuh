#pragma once

#include "common.cuh"

// Opt-in online-calibrated RoShift sparse-column GEMV for dense SwiGLU ffn_down layers.
// Controlled via BEL_ROSHIFT_DOWN=<sparsity> (e.g., 0.50 or 0.60; 0 = disabled).
// Optional `residual` tensor fuses dst = W * x + residual in the epilogue (handles in-place aliasing).
// Returns true if dst was computed by RoShift; false to fall through to standard ggml-cuda mul_mat.
bool ggml_cuda_roshift_down_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        const ggml_tensor * residual = nullptr);

// Returns true only while a qualifying ffn_down layer still needs one-time repack/calibration
// (so CUDA graph capture waits until steady-state decode, then captures RoShift inside the graph!).
bool ggml_cuda_roshift_down_needs_graph_bypass(const ggml_tensor * node);

// Release any cached RoShift entries whose weight pointer falls in [base, base + size).
void ggml_cuda_roshift_down_evict_range(int device, const void * base, size_t size);
