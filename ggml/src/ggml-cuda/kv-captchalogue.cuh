#pragma once

#include "common.cuh"

// Homestuck 64-Bit Low-Freq RoPE Captchalogue KV Screener (Wave 11 #3):
//   - Punches one 64-bit (8 byte) post-MTI sign card per (KV token, KV head) on the
//     64 low-frequency / NoPE RoPE dimensions (zero dim-variance calibration needed!).
//   - At single-token decode, screens the KV cache in 1 single hardware __popcll(~(Q ^ K))
//     per token + 65-bin shared-memory histogram thresholding, compacting only the top-K
//     rows (+ 4 attention sinks + local window) into fattn's native kv_rows indirection!
//   - Strictly opt-in via BEL_KV_CAPTCHALOGUE=1 (< 1 ns fast-path when disabled).

void ggml_cuda_kv_captchalogue_on_set_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst);

bool ggml_cuda_kv_captchalogue_prepare(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst,
        ggml_tensor & cap_dst,
        ggml_tensor & cap_kv_rows,
        ggml_tensor & cap_mask);

void ggml_cuda_kv_captchalogue_evict_range(int device, const void * base, size_t size);
