#pragma once

#include "common.cuh"

#define CUDA_SET_ROWS_BLOCK_SIZE 256

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Release any cached MTI K_bar entries whose KV cache pointer falls in [base, base + size).
void ggml_cuda_mti_evict_range(int device, const void * base, size_t size);
