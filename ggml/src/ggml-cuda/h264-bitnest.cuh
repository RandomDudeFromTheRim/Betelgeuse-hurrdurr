#pragma once

#include "common.cuh"

// Opt-in in-place BitNest 2+2 (4.25 bpw inside Q4_K/Q6_K buffer, ZERO extra weight VRAM!)
// + GPU Gram-Schmidt H.264 P-Frame Subspace Coding for dense attn_q/k/v + ffn_gate/up layers.
//
// Controlled via env vars:
//   BEL_H264_BITNEST=1       (enable, default 0)
//   BEL_H264_BASIS=32        (orthonormal basis size B: 32 -> ~110 MiB, 64 -> ~220 MiB on 12B)
//   BEL_H264_GOP=0           (0 = static prefill basis, >0 = periodic exact 4-plane I-Frame refresh)
//   BEL_H264_PLANES=2        (P-Frame bit-planes: 2 = 2.25 bpw Lloyd-Max POPC, 4 = exact 4-plane LM16)
//   BEL_H264_VERBOSE=1       (print repack + calibration stats)
//
// Also exposes ggml_cuda_h264_set_draft_mode(bool) for 100% lossless H.264 self-speculation:
//   draft_mode=true  -> 2-plane POPC P-Frames
//   draft_mode=false -> exact 4-plane BitNest LM16 verify + automatic GPU I-Frame basis refresh!

bool ggml_cuda_h264_bitnest_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

bool ggml_cuda_h264_bitnest_fused_glu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate_w,
        const ggml_tensor * up_w,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        ggml_glu_op glu_op,
        float glu_limit);

bool ggml_cuda_h264_bitnest_needs_graph_bypass(const ggml_tensor * node);

// Returns true if src0 is owned (repacked in-place) by H.264 BitNest, so other fusions must not read it as raw Q4_K.
bool ggml_cuda_h264_bitnest_owns_tensor(const ggml_tensor * src0);

// Runtime mode switch for 100% lossless self-speculative decoding (0 = normal env mode, 1 = force draft 2-pl, 2 = force verify 4-pl + refresh)
void ggml_cuda_h264_set_spec_mode(int mode);

// Release any cached H.264 BitNest entries whose weight pointer falls in [base, base + size).
void ggml_cuda_h264_bitnest_evict_range(int device, const void * base, size_t size);
