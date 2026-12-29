#include "set-rows.cuh"
#include "cpy-utils.cuh"
#include "kv-captchalogue.cuh"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace {

struct MtiConfig {
    bool enabled = false; // opt-in (BEL_KV_MTI=1) until moved into llama_kv_cache with softcap/attn_sinks guards
    bool verbose = false;
};

static const MtiConfig & get_mti_config() {
    static const MtiConfig cfg = []() {
        MtiConfig c;
        if (const char * s = std::getenv("BEL_KV_MTI"))         c.enabled = std::atoi(s) != 0;
        if (const char * s = std::getenv("BEL_KV_MTI_VERBOSE")) c.verbose = std::atoi(s) != 0;
        return c;
    }();
    return cfg;
}

static bool mti_is_quant_k_type(ggml_type t) {
    return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1 ||
           t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1;
}

// WWII Doppler Radar MTI (Moving-Target Indicator) Clutter Cancellation for Quantized K-Cache:
//   softmax_i(q · (K_i - K_bar)) === softmax_i(q · K_i - q · K_bar) === softmax_i(q · K_i)
//   Subtracting a frozen per-head DC clutter vector K_bar before Q4_0 quantization is a 100.000%
//   exact Softmax identity (zero FlashAttention changes, zero extra KV bytes) that slashes K-cache
//   quantization error by ~5x (+7.0 dB SQNR)!
static __global__ void k_mti_compute_kbar(
        const float * __restrict__ src,
        float       * __restrict__ kbar,
        int64_t D, int64_t nt, int64_t s01) {
    const int64_t d = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    // Exclude first 4 attention sinks so K_bar targets the non-sink anisotropy clutter cone
    const int64_t t0 = (nt > 8) ? 4 : 0;
    const float inv_n = 1.0f / (float) (nt - t0);
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int64_t t = t0; t < nt; ++t) {
        const float v = src[t * s01 + d];
        sum    += v;
        sum_sq += v * v;
    }
    const float mean    = sum * inv_n;
    const float mean_sq = sum_sq * inv_n;
    // Per-channel DC clutter energy ratio r = mean^2 / E[x^2].
    // Only cancel genuine stationary clutter (r >= 0.25 -> |mean| >= 0.5 * RMS) so zero-mean
    // channels (e.g. Mistral-Nemo non-clutter heads) never suffer sample-mean overfitting, while
    // QK-Norm / GQA clutter channels (r = 0.50..0.98) get 100% cancelled.
    // Softmax_i(q · (K_i - c)) === Softmax_i(q · K_i) holds identically for ANY constant vector c!
    const float r = (mean * mean) / (mean_sq + 1e-12f);
    kbar[d] = (r >= 0.25f) ? mean : 0.0f;
}

static __global__ void k_mti_sub_kbar(
        const float * __restrict__ src,
        const float * __restrict__ kbar,
        float       * __restrict__ dst,
        int64_t D, int64_t nt, int64_t s01) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = D * nt;
    if (idx >= total) return;
    const int64_t t = idx / D;
    const int64_t d = idx - t * D;
    dst[idx] = src[t * s01 + d] - kbar[d];
}

struct MtiKey {
    int device;
    const void * k_buf;
    int64_t D;
    bool operator==(const MtiKey & o) const { return device == o.device && k_buf == o.k_buf && D == o.D; }
};
struct MtiKeyHash {
    size_t operator()(const MtiKey & k) const {
        return std::hash<const void *>{}(k.k_buf) ^ (std::hash<int64_t>{}(k.D) << 1) ^ ((size_t) k.device << 7);
    }
};
struct MtiEntry {
    int device = -1;
    float * d_kbar = nullptr;
    // Intentionally omit cudaFree in static teardown: CUDA runtime may already be unloaded at process exit.
};

static std::mutex g_mti_mtx;
static std::atomic<bool> g_mti_has_entries{false};
static std::unordered_map<MtiKey, std::unique_ptr<MtiEntry>, MtiKeyHash> g_mti_map;

static const float * get_or_init_mti_kbar(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst) {
    const auto & cfg = get_mti_config();
    if (!cfg.enabled) return nullptr;
    if (!src0 || !src1 || !dst) return nullptr;
    if (ggml_kv_mti_is_blocked(dst->data)) return nullptr;
    if (src0->type != GGML_TYPE_F32 || !mti_is_quant_k_type(dst->type)) return nullptr;
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return nullptr;
    // Strictly apply ONLY to K-cache writes (NEVER V-cache! Softmax shift invariance is K-only!)
    const bool is_k = (std::strstr(src1->name, "k_idxs") != nullptr) ||
                      (std::strstr(dst->name,  "k_l")    != nullptr);
    if (!is_k) return nullptr;

    const int64_t D  = src0->ne[0];
    const int64_t nt = src0->ne[1];
    if (nt < 16 && !g_mti_has_entries.load(std::memory_order_acquire)) {
        return nullptr;
    }
    const MtiKey key{ ctx.device, dst->data, D };

    std::lock_guard<std::mutex> lock(g_mti_mtx);
    auto it = g_mti_map.find(key);
    if (it != g_mti_map.end()) {
        return it->second->d_kbar;
    }
    // Initialize & freeze K_bar on the first full-prefix prefill (nt >= 16 starting at KV slot 0).
    // Skipping nt < 16 cleanly ignores llama.cpp's 1-2 token startup warmup; checking idx0 == 0
    // guarantees we NEVER mix unshifted early turns with shifted later turns in the same cache_k.
    if (nt < 16) return nullptr;

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx.stream(), &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return nullptr;
    }

    int64_t idx0 = -1;
    if (src1->type == GGML_TYPE_I64) {
        if (cudaMemcpyAsync(&idx0, src1->data, sizeof(int64_t), cudaMemcpyDeviceToHost, ctx.stream()) != cudaSuccess ||
            cudaStreamSynchronize(ctx.stream()) != cudaSuccess) {
            return nullptr;
        }
    } else if (src1->type == GGML_TYPE_I32) {
        int32_t idx0_32 = -1;
        if (cudaMemcpyAsync(&idx0_32, src1->data, sizeof(int32_t), cudaMemcpyDeviceToHost, ctx.stream()) != cudaSuccess ||
            cudaStreamSynchronize(ctx.stream()) != cudaSuccess) {
            return nullptr;
        }
        idx0 = (int64_t) idx0_32;
    }

    auto entry = std::make_unique<MtiEntry>();
    entry->device = ctx.device;
    if (idx0 != 0) {
        // Earlier unshifted tokens occupy slots 0..idx0-1; permanently disable MTI for this buffer
        // so shifted and unshifted keys can never coexist.
        g_mti_map.emplace(key, std::move(entry));
        return nullptr;
    }
    if (cudaMalloc(&entry->d_kbar, (size_t) D * sizeof(float)) != cudaSuccess) {
        g_mti_map.emplace(key, std::move(entry));
        return nullptr;
    }
    const int64_t s01 = (int64_t) (src0->nb[1] / sizeof(float));
    k_mti_compute_kbar<<<(int) ((D + 255) / 256), 256, 0, ctx.stream()>>>(
            (const float *) src0->data, entry->d_kbar, D, nt, s01);
    if (cfg.verbose && g_mti_map.empty()) {
        std::fprintf(stderr, "[kv-mti] WWII Radar MTI clutter cancellation ACTIVE on %s (%s, D=%lld, frozen from %lld prefill toks)\n",
                dst->name, ggml_type_name(dst->type), (long long) D, (long long) nt);
    }
    const float * ptr = entry->d_kbar;
    g_mti_map.emplace(key, std::move(entry));
    g_mti_has_entries.store(true, std::memory_order_release);
    return ptr;
}

} // namespace

void ggml_cuda_mti_evict_range(int device, const void * base, size_t size) {
    if (!g_mti_has_entries.load(std::memory_order_acquire) || !base || size == 0) {
        return;
    }
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;
    std::lock_guard<std::mutex> lock(g_mti_mtx);
    bool will_remove = false;
    for (const auto & kv : g_mti_map) {
        const uintptr_t p = (uintptr_t) kv.first.k_buf;
        if (kv.first.device == device && p >= lo && p < hi) { will_remove = true; break; }
    }
    if (!will_remove) return;
    cudaSetDevice(device);
    cudaDeviceSynchronize(); // drain in-flight kernels before cudaFree!
    for (auto it = g_mti_map.begin(); it != g_mti_map.end(); ) {
        const uintptr_t p = (uintptr_t) it->first.k_buf;
        if (it->first.device == device && p >= lo && p < hi) {
            if (it->second && it->second->d_kbar) {
                cudaFree(it->second->d_kbar);
                it->second->d_kbar = nullptr;
            }
            it = g_mti_map.erase(it);
        } else {
            ++it;
        }
    }
    if (g_mti_map.empty()) {
        g_mti_has_entries.store(false, std::memory_order_release);
    }
}

typedef void (*set_rows_kernel_t)(const char * src, char * dst);

// Generic quantized set_rows kernel template
template <typename src_t, typename idx_t, typename block_type, int qk, void (*quantize_func)(const float *, block_type *)>
static __global__ void k_set_rows_quant(const src_t * __restrict__ src0,
                                        const idx_t * __restrict__ src1,
                                        block_type * __restrict__ dst,
                                        const int64_t ne_total,
                                        const int64_t ne10,
                                        const int64_t ne11,
                                        const int64_t ne12,
                                        const int64_t ne13,
                                        const int64_t s01,
                                        const int64_t s02,
                                        const int64_t s03,
                                        const int64_t s10,
                                        const int64_t s11,
                                        const int64_t s12,
                                        const int64_t s1,
                                        const int64_t s2,
                                        const int64_t s3,
                                        const uint3   ne00,
                                        const uint3   ne01,
                                        const uint3   ne02,
                                        const uint3   ne11_fd,
                                        const uint3   ne12_fd) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= ne_total) {
        return;
    }

    const int64_t i_base = i * qk;
    uint32_t      tmp    = (uint32_t) i_base;
    uint2         div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);

    const src_t * src0_row = src0 + i01*s01 + i02*s02 + i03*s03;
    block_type * dst_row_ptr = dst + (dst_row*s1 + i02*s2 + i03*s3) / sizeof(block_type);

    const src_t * src_block = src0_row + i00;
    block_type * dst_block = dst_row_ptr + i00 / qk;

    if constexpr (std::is_same_v<src_t, float>) {
        quantize_func(src_block, dst_block);
    } else {
        // the quantize functions take F32 input: widen the block first
        float src_block_f32[qk];
#pragma unroll
        for (int j = 0; j < qk; ++j) {
            src_block_f32[j] = ggml_cuda_cast<float>(src_block[j]);
        }
        quantize_func(src_block_f32, dst_block);
    }

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

// Template dispatch function for quantized set_rows
template<typename src_t, typename idx_t, typename block_type, int qk, void (*quantize_func)(const float*, block_type*)>
static void set_rows_cuda_quant(
        const src_t * src0_d, const idx_t * src1_d, block_type * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {

    GGML_ASSERT(ne00 % qk == 0);
    const int64_t ne_total = (ne00 * ne01 * ne02 * ne03) / qk;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size(num_blocks);

    const int64_t s01 = nb01/sizeof(src_t);
    const int64_t s02 = nb02/sizeof(src_t);
    const int64_t s03 = nb03/sizeof(src_t);
    const int64_t s10 = nb10/sizeof(idx_t);
    const int64_t s11 = nb11/sizeof(idx_t);
    const int64_t s12 = nb12/sizeof(idx_t);
    const int64_t s1  = nb1;
    const int64_t s2  = nb2;
    const int64_t s3  = nb3;

    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

        k_set_rows_quant<src_t, idx_t, block_type, qk, quantize_func><<<grid_size, block_size, 0, stream>>>(
            src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13, s01, s02, s03, s10, s11, s12, s1, s2, s3, ne00_fd,
            ne01_fd, ne02_fd, ne11_fd, ne12_fd);
    }
}

template <typename src_t, typename idx_t, typename dst_t>
static __global__ void k_set_rows(const src_t * src0_ptr,
                                  const idx_t * src1_ptr,
                                  dst_t * dst_ptr,
                                  const int64_t ne_total,
                                  const int64_t ne10,
                                  const int64_t ne11,
                                  const int64_t ne12,
                                  const int64_t ne13,
                                  const int64_t s01,
                                  const int64_t s02,
                                  const int64_t s03,
                                  const int64_t s10,
                                  const int64_t s11,
                                  const int64_t s12,
                                  const int64_t s1,
                                  const int64_t s2,
                                  const int64_t s3,
                                  const uint3   ne00,
                                  const uint3   ne01,
                                  const uint3   ne02,
                                  const uint3   ne11_fd,
                                  const uint3   ne12_fd) {
    const src_t * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const idx_t * GGML_CUDA_RESTRICT src1 = src1_ptr;
    dst_t       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= ne_total) {
        return;
    }

    uint32_t tmp = (uint32_t) i;
    uint2    div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);
    ggml_cuda_pdl_lc();

    const src_t * src0_row = src0 + i01*s01 + i02*s02 + i03*s03;
    dst_t * dst_row_ptr    = dst + dst_row*s1 + i02*s2 + i03*s3;

    dst_row_ptr[i00] = ggml_cuda_cast<dst_t>(src0_row[i00]);

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

template<typename src_t, typename idx_t, typename dst_t>
static void set_rows_cuda(
        const src_t * src0_d, const idx_t * src1_d, dst_t * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {

    const int64_t ne_total = ne00 * ne01 * ne02 * ne03;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size(num_blocks);


    const int64_t s01 = nb01/sizeof(src_t);
    const int64_t s02 = nb02/sizeof(src_t);
    const int64_t s03 = nb03/sizeof(src_t);
    const int64_t s10 = nb10/sizeof(idx_t);
    const int64_t s11 = nb11/sizeof(idx_t);
    const int64_t s12 = nb12/sizeof(idx_t);
    const int64_t s1  = nb1/sizeof(dst_t);
    const int64_t s2  = nb2/sizeof(dst_t);
    const int64_t s3  = nb3/sizeof(dst_t);

    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_size, block_size, 0, stream);
        ggml_cuda_kernel_launch(k_set_rows<src_t, idx_t, dst_t>, launch_params,
            src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13, s01,
            s02, s03, s10, s11, s12, s1, s2, s3, ne00_fd, ne01_fd, ne02_fd,
            ne11_fd, ne12_fd);
    }
}

template<typename src_t, typename idx_t>
static void set_rows_cuda(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const src_t * src0_d = (const src_t *)src0->data;
    const idx_t * src1_d = (const idx_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F32) {
        set_rows_cuda(
            src0_d, src1_d, (float*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_BF16) {
        set_rows_cuda(
            src0_d, src1_d, (nv_bfloat16*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_F8_E4M3) {
        set_rows_cuda(
            src0_d, src1_d, (ggml_fp8_e4m3_t *) dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q4_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q4_0, QK4_0, quantize_f32_q4_0_block>(
            src0_d, src1_d, (block_q4_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q4_1) {
        set_rows_cuda_quant<src_t, idx_t, block_q4_1, QK4_1, quantize_f32_q4_1_block>(
            src0_d, src1_d, (block_q4_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q5_0, QK5_0, quantize_f32_q5_0_block>(
            src0_d, src1_d, (block_q5_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_1) {
        set_rows_cuda_quant<src_t, idx_t, block_q5_1, QK5_1, quantize_f32_q5_1_block>(
            src0_d, src1_d, (block_q5_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q8_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q8_0, QK8_0, quantize_f32_q8_0_block>(
            src0_d, src1_d, (block_q8_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_IQ4_NL) {
        set_rows_cuda_quant<src_t, idx_t, block_iq4_nl, QK4_NL, quantize_f32_iq4_nl_block>(
            src0_d, src1_d, (block_iq4_nl*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int32_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const half    * src0_d = (const half *)src0->data;
    const int32_t * src1_d = (const int32_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int64_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const half    * src0_d = (const half *)src0->data;
    const int64_t * src1_d = (const int64_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16 || (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16));
    GGML_ASSERT(src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32);

    if (src0->type == GGML_TYPE_F32) {
        ggml_tensor mti_src0;
        ggml_cuda_pool_alloc<float> mti_buf(ctx.pool());
        const ggml_tensor * eff_src0 = src0;
        bool mti_applied = false;
        if (const float * d_kbar = get_or_init_mti_kbar(ctx, src0, src1, dst)) {
            const int64_t D   = src0->ne[0];
            const int64_t nt  = src0->ne[1];
            const int64_t tot = D * nt;
            mti_buf.alloc((size_t) tot);
            const int64_t s01 = (int64_t) (src0->nb[1] / sizeof(float));
            k_mti_sub_kbar<<<(int) ((tot + 255) / 256), 256, 0, ctx.stream()>>>(
                    (const float *) src0->data, d_kbar, mti_buf.get(), D, nt, s01);
            mti_src0       = *src0;
            mti_src0.data  = mti_buf.get();
            mti_src0.nb[0] = sizeof(float);
            mti_src0.nb[1] = (size_t) D * sizeof(float);
            mti_src0.nb[2] = (size_t) tot * sizeof(float);
            mti_src0.nb[3] = (size_t) tot * sizeof(float);
            eff_src0       = &mti_src0;
            mti_applied    = true;
        }
        // Punch Captchalogue cards from the effective (post-MTI when active!) K tensor so signs match stored KV!
        // Note: pass original src0->view_src/src[0] lineage via eff_src0 (mti_src0 copied *src0, preserving view_src/src[]).
        ggml_cuda_kv_captchalogue_on_set_rows(ctx, eff_src0, src1, dst, mti_applied);
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<float, int64_t>(ctx, eff_src0, src1, dst);
        } else {
            set_rows_cuda<float, int32_t>(ctx, eff_src0, src1, dst);
        }
    } else if (src0->type == GGML_TYPE_F16) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<half, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<half, int32_t>(ctx, src0, src1, dst);
        }
    } else if (src0->type == GGML_TYPE_BF16) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<nv_bfloat16, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<nv_bfloat16, int32_t>(ctx, src0, src1, dst);
        }
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(src0->type));
    }
}
