#pragma once

#include "common.cuh"

// Homestuck 64-Bit Low-Freq RoPE Captchalogue KV Screener (Wave 11 #3, hardened):
//   - Punches one 64-bit (32-bit for hd=64) post-MTI sign card per (KV token, KV head)
//     on the low-frequency / NoPE RoPE channels (auto-detected from GGML_OP_ROPE; refuses
//     unknown RoPE layouts instead of guessing).
//   - At single-token decode, screens the KV cache using __popcll(~(Q_card ^ K_card)) +
//     multi-SM zero-atomic deterministic histogram prefix-sum compaction into fattn's
//     native kv_rows indirection (exact newest-first tie-break, hole-aware sinks/local window).
//   - Strictly opt-in via BEL_KV_CAPTCHALOGUE=1 (< 1 ns fast-path when disabled).
//   - NVIDIA Turing+ (32-lane warp) only; clean no-op on HIP/MUSA/pre-Turing.

bool ggml_cuda_kv_captchalogue_enabled();

void ggml_cuda_kv_captchalogue_on_set_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst,
        bool already_mti_centered);

bool ggml_cuda_kv_captchalogue_prepare(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst,
        ggml_tensor & cap_dst,
        ggml_tensor & cap_kv_rows,
        ggml_tensor & cap_mask);

void ggml_cuda_kv_captchalogue_evict_range(int device, const void * base, size_t size);
