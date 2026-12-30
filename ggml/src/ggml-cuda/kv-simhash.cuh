#pragma once

#include "common.cuh"

// Opt-in low-frequency RoPE SimHash KV-cache screener (BEL_KV_SIMHASH=1).
// Stores one 64-bit (32-bit for hd=64) sign card per (token, KV head) on the
// low-frequency / unrotated channels and compacts top-K rows into fattn kv_rows.
// NVIDIA Turing+ (32-lane warps) only; clean no-op on HIP/MUSA/pre-Turing.

bool ggml_cuda_kv_simhash_enabled();

void ggml_cuda_kv_simhash_on_set_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst);

bool ggml_cuda_kv_simhash_prepare(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst,
        ggml_tensor & simhash_dst,
        ggml_tensor & simhash_kv_rows,
        ggml_tensor & simhash_mask);

void ggml_cuda_kv_simhash_evict_range(int device, const void * base, size_t size);
