# Draft Upstream `llama.cpp` PR: Per-Channel Mean Centering for Quantized K-Cache

**Title:** `llama/ggml: per-channel mean centering for quantized K-cache (Q4_0/Q4_1/Q5_0/Q5_1)`

> **Status:** Design updated after maintainer review. Current numbers below were measured with the initial CUDA prototype in [`ggml/src/ggml-cuda/set-rows.cu`](ggml/src/ggml-cuda/set-rows.cu); the upstream implementation moves all state, guards, graph wiring, and serialization into `llama_kv_cache` ([`src/llama-kv-cache.h`](src/llama-kv-cache.h), [`src/llama-kv-cache.cpp`](src/llama-kv-cache.cpp)) with zero `ggml` model-awareness.

---

## Summary

Adds opt-out **per-channel mean centering** for quantized K-cache writes (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`). Inspired by radar **Moving-Target Indication (MTI)** clutter cancellation, it estimates and subtracts a frozen per-channel stationary mean $\bar{K}$ from post-RoPE Keys before quantization.

On modern GQA / QK-Norm models (e.g., Qwen3 / Qwen4), stored Keys exhibit a strong, near-constant per-channel DC offset ("anisotropy cone") that dominates quantization scales (`PPL 9.27 -> 39.32` on `Qwen3-0.6B` under `-ctk q4_0`). This also degrades **asymmetric** formats (`Q4_1`, `Q5_1`) because ggml quantizes 32-element blocks across head channels of a single token (not across tokens), so opposing per-channel DC offsets (e.g., `+40` on channel `d`, `-40` on channel `d+1`) still blow up each block's `[min, max]` range.

Because Softmax attention is strictly shift-invariant to any constant vector $\bar{K}$ subtracted identically from every cached Key in a head (when attention logits are uncapped and have no virtual attention sinks):

$$\text{softmax}_i\big(q \cdot (K_i - \bar{K})\big) = \text{softmax}_i\big(q \cdot K_i - \underbrace{q \cdot \bar{K}}_{\text{const in } i}\big) \equiv \text{softmax}_i(q \cdot K_i)$$

subtracting a frozen $\bar{K}$ **before quantization** requires:
- **Zero changes** to FlashAttention or standard attention kernels
- **Zero extra KV cache VRAM** (`n_embd_k_gqa * sizeof(float)` ≈ 4 KB per layer)
- **Zero decode overhead** in the fused kernel path (CUDA-graph safe; `0.00 ms/tok` measured)
- **Zero degradation** on well-centered architectures (e.g., Mistral-Nemo) via per-channel DC-energy gating

**Comparison to prior art:**
- **KIVI** requires a transposed per-channel KV layout and custom FlashAttention kernels; **Hadamard/SpinQuant** (`llama_kv_cache::init_rotation` in [`src/llama-kv-cache.cpp`](src/llama-kv-cache.cpp#L385)) transforms both Q and K at every step.
- **Per-channel K mean centering** requires zero KV layout changes, zero FlashAttention kernel changes, and zero Q-side work.

---

## Upstream Architecture (`llama_kv_cache`-Owned, Backend-Agnostic)

The initial prototype hooked [`ggml/src/ggml-cuda/set-rows.cu`](ggml/src/ggml-cuda/set-rows.cu) using tensor-name sniffing (`"k_idxs"` / `"k_l"` at lines 113–114) and a global pointer-keyed map (`g_mti_map` keyed on `(device, cache_k_ptr, D)` at line 100). **That prototype will not be upstreamed as-is:** `ggml` must stay model-agnostic, pointer-keyed maps risk stale reuse after reallocation, and CUDA-only hooks lock out Metal/Vulkan/ROCm/SYCL/CPU.

The clean upstream design moves ownership into `llama_kv_cache`, mirroring the existing `attn_rot_bufs` / `init_rotation` pattern ([`src/llama-kv-cache.h`](src/llama-kv-cache.h#L334-L336), [`src/llama-kv-cache.cpp`](src/llama-kv-cache.cpp#L385-L443)).

### Naming Note
`llama_kv_cache` **already uses `k_shift`** for RoPE position shifts (`llm_graph_input_k_shift::k_shift` at [`src/llama-kv-cache.cpp`](src/llama-kv-cache.cpp#L2511) and `set_input_k_shift` at [`src/llama-kv-cache.h`](src/llama-kv-cache.h#L260)). To avoid confusion, the mean-centering tensors and state use the `k_mean` prefix throughout.

### 1. Eligibility Guards (Where Shift-Invariance Silently Breaks)

Mean centering is enabled in the `llama_kv_cache` constructor ([`src/llama-kv-cache.cpp`](src/llama-kv-cache.cpp#L69)) **only if every check below passes**:

```cpp
// Eligible KV quantization formats (K-only; never V, never F16/BF16/Q8_0)
const bool is_k_mean_type =
    type_k == GGML_TYPE_Q4_0 || type_k == GGML_TYPE_Q4_1 ||
    type_k == GGML_TYPE_Q5_0 || type_k == GGML_TYPE_Q5_1;

// 1. Attention logit softcapping: s * tanh((q·K_i)/s) is nonlinear and NOT shift-invariant.
//    NOTE: hparams.f_attn_logit_softcapping defaults to 50.0f even when disabled
//    (src/llama-hparams.h:156), so check attn_soft_cap (line 292) AND LLM_ARCH_GROK
//    (matching src/llama-graph.cpp:3565, 3630, 3643).
const bool has_softcap =
    (hparams.attn_soft_cap && hparams.f_attn_logit_softcapping != 0.0f) ||
    model.arch == LLM_ARCH_GROK;

// 2. Learned virtual attention sinks (src/llama-model.h:544): shifting q·K_i does not
//    shift s_sink, rescaling the sink weight by exp(q·K_bar).
//    Present in openai-moe (GPT-OSS), flint, granite-swa, mimo2, dflash,
//    deepseek4, deepseek41, dspark, hy-v4, hy-v4-flash.
const bool has_attn_sinks = std::any_of(layers.begin(), layers.end(),
    [&](const kv_layer & layer) {
        return model.layers[layer.il].attn_sinks != nullptr;
    });

// 3. Structural exclusions:
//    - is_indexer: lightning indexer keys use ReLU/top-k scoring, not softmax
//    - hparams.is_mla(): layer.k stores shared compressed KV latent (has_v = !is_mla, line 240)
//    - other != nullptr: shared-cell mirror cache (must follow source cache)
//    - host_backed: QSA host store bypasses ggml_set_rows
//    - layers[i].k_rot != nullptr: handle interaction explicitly (see §3 below)
const bool k_mean_eligible =
    !k_mean_disable && is_k_mean_type &&
    !has_softcap && !has_attn_sinks &&
    !is_indexer && !hparams.is_mla() &&
    !other && !host_backed;
```

> **Note on `has_attn_sinks` & `has_softcap`:** Both can alternatively be checked per-layer if mixed-attention models ever need it; cache-wide opt-out is simpler and matches how `attn_soft_cap` is currently modeled in `llama_hparams`.

> **Note on `gemma3` / `gemma4`:** In this repo, [`src/models/gemma2.cpp`](src/models/gemma2.cpp#L7) sets `hparams.attn_soft_cap = true`; [`src/models/gemma3.cpp`](src/models/gemma3.cpp#L14) and [`src/models/gemma4.cpp`](src/models/gemma4.cpp#L27) only use `f_final_logit_softcapping` (on output logits, not attention logits). Checking `attn_soft_cap` + `LLM_ARCH_GROK` matches `build_attn_mha` exactly; if a future Gemma variant enables attention softcapping, `attn_soft_cap` automatically disables `k_mean`.

### 2. Owned Tensors & Fields in `llama_kv_cache`

In [`src/llama-kv-cache.h`](src/llama-kv-cache.h#L291-L345):

```cpp
struct kv_layer {
    ...
    ggml_tensor * k_rot  = nullptr;
    ggml_tensor * v_rot  = nullptr;

    // Cache-wide per-channel mean vector for K centering: F32 [n_embd_k_gqa]
    // Shared across all streams so seq_cp() raw tensor copies remain valid.
    ggml_tensor * k_mean = nullptr;
};

enum class k_mean_state_t : uint32_t {
    DISABLED           = 0, // ineligible model/type/flag
    UNINITIALIZED      = 1, // cache is empty; ready to calibrate on next eligible write
    ACTIVE             = 2, // k_mean is frozen and subtracted on every cpy_k write
    DISABLED_FOR_EPOCH = 3, // cache became non-empty unshifted (short prompt / legacy load);
                            // resets to UNINITIALIZED once all streams are empty
};

bool           k_mean_eligible = false;
k_mean_state_t k_mean_state    = k_mean_state_t::DISABLED;

// Separate buffer container mirroring attn_rot_bufs (RAII cleanup, multi-GPU safe)
llama_memory_bufs k_mean_bufs;

void init_k_mean(const char * name_tag);
bool all_cells_empty() const;
```

- `init_k_mean(name_tag)` allocates one `F32 [n_embd_k_gqa]` tensor per `kv_layer` on `ggml_backend_buffer_get_type(layer.k->buffer)` (identical buft grouping as `init_rotation` at [`src/llama-kv-cache.cpp`](src/llama-kv-cache.cpp#L393-L434)), zero-initialized via `ggml_backend_buffer_clear`.
- `memory_breakdown()` ([`src/llama-kv-cache.cpp`](src/llama-kv-cache.cpp#L769-L777)) adds `k_mean_bufs.memory_breakdown()` right next to `attn_rot_bufs`.
- Destruction frees `k_mean_bufs` automatically via RAII — no global map, no stale pointers.
- **Why cache-wide (not per-stream):** `llama_kv_cache::seq_cp` ([`src/llama-kv-cache.cpp`](src/llama-kv-cache.cpp#L584-L611)) and `update()` (line 923) copy raw quantized K bytes between streams (`ggml_backend_tensor_copy(layer.k_stream[ssrc], layer.k_stream[sdst])`). Per-stream means would silently mismatch after `seq_cp`; a single cache-wide `k_mean` per layer makes `seq_cp` and unified (`-np > 1`, `n_stream == 1`) automatically consistent.

### 3. Graph Wiring in `llama_kv_cache::cpy_k` (Works on All Backends)

[`llama_kv_cache::cpy_k`](src/llama-kv-cache.cpp#L1662-L1696) is the single choke point for standard KV writes across [`src/llama-graph.cpp`](src/llama-graph.cpp) (lines 3872, 3955, 4059, 4160, 4254) and model-specific graph builders. Right before `ggml_set_rows`:

```cpp
ggml_tensor * llama_kv_cache::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const {
    if (host_backed) throw std::logic_error("QSA host-backed KV writes must use the native row store");
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);
    ggml_tensor * k = layers[ikv].k;

    const int64_t n_embd_head = k_cur->ne[0];
    const int64_t n_head      = k_cur->ne[1];
    const int64_t n_tokens    = k_cur->ne[2];
    const int64_t n_embd_gqa  = n_embd_head * n_head;

    GGML_ASSERT(ggml_row_size(k_cur->type, n_embd_head) == k_cur->nb[1]);
    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

    // Per-channel K mean centering: k_cur [n_embd_gqa, n_tokens] - k_mean [n_embd_gqa]
    // Broadcasts over n_tokens; works on CUDA, Metal, Vulkan, ROCm, SYCL, and CPU day one.
    // Note: k_cur is not read again after cpy_k (attention reads back from get_k()).
    if (layers[ikv].k_mean && k_mean_state == k_mean_state_t::ACTIVE) {
        if (k_cur->type != GGML_TYPE_F32) {
            k_cur = ggml_cast(ctx, k_cur, GGML_TYPE_F32);
        }
        k_cur = ggml_sub(ctx, k_cur, layers[ikv].k_mean);
    }

    const int64_t n_stream = k->ne[2];
    if (n_stream > 1) {
        const int64_t kv_size = get_size();
        assert(n_embd_gqa == k->ne[0]);
        assert(kv_size    == k->ne[1]);
        k = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size * n_stream);
    }

    return ggml_set_rows(ctx, k, k_cur, k_idxs);
}
```

- **Backend portability:** Uses standard `ggml_sub` + `ggml_set_rows` — works identically on CUDA, Metal, Vulkan, ROCm, SYCL, and CPU.
- **Graph stability:** `k_mean` is allocated once and filled during prefill calibration; keeping the `ggml_sub` node conditional on `k_mean_state == ACTIVE` (or always present with a zero-filled `k_mean` when `k_mean_eligible`) ensures zero graph topology churn during decode and full CUDA Graph compatibility.
- **Optional follow-up optimization:** Fuse `SUB + SET_ROWS` inside backend kernels (`k_set_rows_quant` in CUDA, Metal, Vulkan) to eliminate the intermediate buffer on large prefills and recover exact `0.00 ms/tok` decode latency on every backend.
- **Interaction with `attn_rot_k` (Hadamard rotation):** `llama_kv_cache::init_rotation` ([`src/llama-kv-cache.cpp`](src/llama-kv-cache.cpp#L320-L345)) already applies a Walsh-Hadamard transform `H` to `q_cur` and `k_cur` *before* `cpy_k` ([`src/llama-graph.cpp`](src/llama-graph.cpp#L3838-L3841)) when `n_embd_head_k % 64 == 0` and `LLAMA_ATTN_ROT_DISABLE` is not set. Because `cpy_k` runs *after* `llama_mul_mat_hadamard`, `k_mean` simply lives in the post-Hadamard basis (and `build_rope_shift` reverses the transforms in exact LIFO order — see §4). Benchmarks must report both `LLAMA_ATTN_ROT_DISABLE=1` (pure mean centering) and default (`attn_rot_k` + mean centering) to isolate the incremental gain.

### 4. Handling `kv_shift` (In-Place RoPE Position Shift)

When context shifting re-rotates stored Keys in place, `R(K_i - K_bar) ≠ R(K_i) - K_bar`. `llama_kv_cache::build_rope_shift` ([`src/llama-kv-cache.cpp`](src/llama-kv-cache.cpp#L2436-L2502)) already casts quantized K to F32 and undoes/redoes `rot` (`llama_mul_mat_hadamard`) and `rp.k_norm` around RoPE (lines 2473–2501).

When `layer.k_mean && k_mean_state == ACTIVE`, add `k_mean` back **before** undoing Hadamard/norm, rotate, then subtract `k_mean` again **after** re-applying norm/Hadamard:

```cpp
// In llama_kv_cache::build_rope_shift() (src/llama-kv-cache.cpp:2473-2501):
ggml_tensor * tmp = ggml_reshape_3d(ctx, ggml_cast(ctx, k, GGML_TYPE_F32), n_embd_head_k, n_head_kv, n_cells);

// Undo mean centering (in stored post-Hadamard basis)
if (k_mean) {
    tmp = ggml_add(ctx, tmp, ggml_reshape_2d(ctx, k_mean, n_embd_head_k, n_head_kv));
}
if (rot)    { tmp = llama_mul_mat_hadamard(ctx, tmp, rot); }
if (rp.k_norm) { tmp = ggml_div(ctx, tmp, rp.k_norm); }

tmp = ggml_rope_ext(ctx, tmp, ...);
if (rp.n_offs > 0) { tmp = ggml_rope_set_offset(tmp, rp.n_offs); }

if (rp.k_norm) { tmp = ggml_mul(ctx, tmp, rp.k_norm); }
if (rot)    { tmp = llama_mul_mat_hadamard(ctx, tmp, rot); }
if (k_mean) {
    tmp = ggml_sub(ctx, tmp, ggml_reshape_2d(ctx, k_mean, n_embd_head_k, n_head_kv));
}

return ggml_cpy(ctx, tmp, k);
```

- Because `build_rope_shift` enters the F32 round-trip whenever `ggml_is_quantized(k->type)` is true (line 2458), this adds only one `ggml_add` + one `ggml_sub` on the rare context-shift path, and preserves `get_can_shift() == true`!
- *(Alternative if keeping the initial PR minimal: return `false` from `get_can_shift()` only if `k_mean_state == ACTIVE`, or opt out when `cparams` enables context shifting — however, updating `build_rope_shift` as shown above is ~6 lines and keeps `--ctx-shift` working.)*

### 5. Serving & Lifecycle Edge Cases (`"Hi"`, `-np > 1`, `clear()`, `seq_rm()`)

The prototype's `nt >= 16 && idx0 == 0` heuristic breaks in two real `llama-server` scenarios:
1. **Short initial prompts (`"Hi"` = 3 tokens):** Skips calibration on slots `0..2`, then sees `idx0 != 0` on slot `3` and leaves centering permanently dead for the entire session.
2. **Parallel slots (`-np > 1`) & prompt reuse:** Freeing slot 0 while slot 1 is still live makes `idx0 == 0` appear on a non-empty cache, risking mixed shifted/unshifted keys.

**Exact lifecycle rule in `llama_kv_cache`:**
- Helper `all_cells_empty()` checks `v_cells[s].get_used() == 0` ([`src/llama-kv-cells.h`](src/llama-kv-cells.h#L130)) for all `s < n_stream`.
- **State transitions:**
  - `clear(bool data)` ([`src/llama-kv-cache.cpp`](src/llama-kv-cache.cpp#L445)): if `k_mean_eligible`, resets `k_mean_state = UNINITIALIZED` (and clears `k_mean_bufs` if `data`).
  - `seq_rm()` ([`src/llama-kv-cache.cpp`](src/llama-kv-cache.cpp#L465)) and `seq_keep()` (line 618): if `k_mean_eligible && all_cells_empty()`, resets `k_mean_state = UNINITIALIZED`.
  - **First write into an empty cache (`k_mean_state == UNINITIALIZED`):**
    - If `n_tokens >= 16` (normal prefill): compute per-channel mean $\mu_d$ and second moment $\mathbb{E}[x_d^2]$ over tokens `t = 4 .. n_tokens-1`, apply DC-energy gate $r_d = \mu_d^2 / (\mathbb{E}[x_d^2] + \epsilon) \ge 0.25$, write `layers[ikv].k_mean`, set `k_mean_state = ACTIVE`.
    - If `n_tokens < 16` (e.g., `"Hi"` = 3 tokens): set `k_mean_state = DISABLED_FOR_EPOCH` — stays unshifted safely **only until the cache becomes empty again** (never permanently dead across a session).
  - **Subsequent writes (`k_mean_state == ACTIVE`):** Every write across all streams (`-np > 1`, unified or multi-stream) subtracts the exact same frozen `k_mean`. Never recalibrated while any cell is occupied.
- **Note on `"Hi"` in `llama-server`:** Two clean options exist so even a 3-token first request benefits:
  1. **Preferred minimal rule (above):** Never permanently dead; re-arms on the next `clear()` or when all slots drain via `seq_rm()`.
  2. **Optional follow-up (`llama-server` / eager calibration):** Because the DC offset is predominantly a stationary model-weight/norm direction, a one-time calibration pass on context creation (e.g., 16–32 fixed tokens, cleared immediately while retaining `k_mean` and `ACTIVE` across `clear(false)`) enables centering for every slot regardless of prompt length. *(Requires separate PPL validation before making it default.)*
- **Note on calibrating inside `llama_kv_cache` without a mid-graph host sync:**
  Instead of `cudaMemcpyAsync` + `cudaStreamSynchronize` inside `set_rows`, run the calibration via a tiny **reserved `ggml_cgraph`** (mirroring `build_graph_shift` / `lctx->get_gf_res_reserve()` in [`src/llama-kv-cache.cpp`](src/llama-kv-cache.cpp#L944-L962)) or a lightweight 1-pass reduction over the prefill batch's K tensor **before** the first `cpy_k` writes to the cache. The `k_mean` tensor is updated in device memory via standard ggml ops — zero raw `cudaMalloc`, zero backend-specific code.

### 6. State Serialization (`state_write_data` / `state_read_data`)

Following the exact precedent used for `n_rot_k` / `n_rot_v` ([`src/llama-kv-cache.cpp`](src/llama-kv-cache.cpp#L2750-L2753), lines 3049–3077), serialize `k_mean` inside the cache data header and bump `LLAMA_SESSION_VERSION` (`11 -> 12`) and `LLAMA_STATE_SEQ_VERSION` (`4 -> 5`) in [`include/llama.h`](include/llama.h#L46-L49) (checked at [`src/llama-context.cpp`](src/llama-context.cpp#L5853,L5892,L5913,L5963)):

```cpp
// In llama_kv_cache::state_write_data() (after n_rot_v, line 2753):
const uint32_t k_mean_active = (k_mean_state == k_mean_state_t::ACTIVE) ? 1u : 0u;
io.write(&k_mean_active, sizeof(k_mean_active));
if (k_mean_active) {
    for (const auto & layer : layers) {
        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(layer.il);
        io.write(&n_embd_k_gqa, sizeof(n_embd_k_gqa));
        io.write_tensor(layer.k_mean, 0, n_embd_k_gqa * sizeof(float));
    }
}
```

**Restore rules in `llama_kv_cache::state_read_data()`** (after `n_rot_v_ref`, line 3077):
1. Read `k_mean_active_ref` (and the `layers.size()` vectors into temporary host buffers if `k_mean_active_ref == 1`).
2. **Whole-context restore (`seq_id == -1`):** `state_read_sinfo` already calls `clear(true)` at line 2672, so `k_mean_state == UNINITIALIZED`. Adopt the blob unconditionally (fail if `k_mean_active_ref == 1 && !k_mean_eligible`; upload vectors and set `ACTIVE` if active, else `DISABLED_FOR_EPOCH`).
3. **Single-sequence restore (`seq_id != -1`):**
   - If the cache is empty (after `state_read_meta`'s `seq_rm(dest_seq_id, -1, -1)`): adopt the blob exactly as above.
   - If other sequences are still live in the cache:
     - `k_mean_active_ref == 1` vs live `ACTIVE`: compare each layer's saved `k_mean` against live `layer.k_mean`. If any layer mismatches, **return `false`** (triggers `state_clear` rollback at line 2701) so shifted and unshifted keys can never mix.
     - `k_mean_active_ref != live_active`: **return `false`**.

*(This guarantees restored prompt caches in both `llama_state_load_file` and `llama_state_seq_load_file` never mix shifted and unshifted Keys.)*

### 7. Control Knob
- Replace prototype env vars (`BEL_KV_MTI*`) with a standard `llama_context_params` option / CLI flag (e.g., `--kv-mean-center` / `LLAMA_KV_MEAN_CENTER_DISABLE=1`, mirroring `LLAMA_ATTN_ROT_DISABLE`).

---

## Method Summary (DC-Energy Gate)

1. **Calibration window:** Over tokens `t = 4 .. n_tokens - 1` of the initial prefill (skipping initial attention-sink tokens `0..3`), compute per-channel mean $\mu_d$ and second moment $\mathbb{E}[x_d^2]$.
2. **Per-channel DC clutter SNR gate:**
   $$r_d = \frac{\mu_d^2}{\mathbb{E}[x_d^2] + \epsilon}, \qquad \bar{K}_d = \begin{cases} \mu_d & r_d \ge 0.25 \\ 0 & r_d < 0.25 \end{cases}$$
   Only cancels channels with genuine stationary DC energy ($|\mu_d| \ge 0.5\,\text{RMS}$). Clean zero-mean channels stay untouched, preventing sample-mean overfitting across chunks/turns while keeping $\bar{K}$ strictly constant across all tokens $i$.

---

## Prototype Benchmarks (Measured on RTX 3060 12 GB, `sm_86`, `-fa on`, 5 chunks = 2,560 tokens)

*Preliminary numbers from the CUDA prototype (`set-rows.cu`); full upstream validation matrix is listed below.*

| Model | KV Type | Exact `F16` PPL | Baseline (`MTI=0`) | **With Centering (`MTI=1`)** | Delta |
|---|---|---:|---:|---:|---|
| `Qwen3-0.6B-Base` (`Q8_0`) | `-ctk q4_0 -ctv f16` | `9.2674` | `39.1745` | **`10.0328`** | **`3.90×` lower PPL** (`+7.00 dB` K SQNR) |
| `Qwen3-0.6B-Base` (`Q8_0`) | `-ctk q4_0 -ctv q4_0` | `9.2674` | `39.3202` | **`10.0677`** | **`3.91×` lower PPL** |
| `Mistral-Nemo-12B` (`Q4_K_M`) | `-ctk q4_0 -ctv q4_0` | `9.8244` | `9.8113` | **`9.8228`** | Neutral (matches `F16`) |

**Decode throughput (`Mistral-Nemo-12B`, `-ctk q4_0 -ctv q4_0`, 80 tokens, CUDA Graphs active):**
- `MTI=0`: `30.90 tok/s` (`32.36 ms/tok`)
- `MTI=1`: **`31.01 tok/s`** (`32.25 ms/tok`) — **0.00 ms/tok overhead**.

---

## Expanded Validation Matrix Required Before Merge

To satisfy upstream review on `ggml-org/llama.cpp`, run and report the following matrix against the `llama_kv_cache` implementation:

| Dimension | Required Coverage |
|---|---|
| **Models** | Larger affected GQA/QK-Norm model (**Qwen3-4B / Qwen3-8B** or **Qwen4**), unaffected baseline (**Mistral-Nemo-12B** or Llama-3-8B), **softcap guard test** (Gemma-2), and **`attn_sinks` guard test** (GPT-OSS / `openai-moe` or `granite-swa`) |
| **Dataset / length** | Full **wikitext-2** (or `>= 50` chunks) |
| **Metrics** | PPL **and** `llama-perplexity --kl-divergence --kl-divergence-base <f16-kv.kld>` ([`tools/perplexity/perplexity.cpp`](tools/perplexity/perplexity.cpp#L1675), [`common/arg.cpp`](common/arg.cpp#L2603)) |
| **KV types** | `-ctk q4_0`, **`-ctk q4_1`**, `-ctk q5_0`, `-ctk q5_1` (paired with `-ctv f16` and matching `-ctv`) |
| **Hadamard ablation** | Both `LLAMA_ATTN_ROT_DISABLE=1` (centering alone) and default (existing `attn_rot_k` Hadamard + centering) |
| **Lifecycle / correctness** | `"Hi"` (3-token first prompt) followed by long prompt, `-np 4` unified & multi-stream with `seq_rm` / `seq_cp`, `--ctx-shift` (`build_rope_shift`), and `llama_state_seq_save_file` / `llama_state_seq_load_file` round-trip + mismatch rejection |
| **Backends & perf** | CUDA + at least one non-CUDA backend (CPU / Metal / Vulkan); prefill & decode tok/s before and after optional `SUB + SET_ROWS` fusion |

---

## Implementation Checklist

- [ ] Move `k_mean` tensor ownership (`k_mean_bufs`, `init_k_mean`) and `k_mean_state` into `llama_kv_cache` ([`src/llama-kv-cache.h`](src/llama-kv-cache.h), [`src/llama-kv-cache.cpp`](src/llama-kv-cache.cpp)) and remove prototype hooks from [`ggml/src/ggml-cuda/set-rows.cu`](ggml/src/ggml-cuda/set-rows.cu).
- [ ] Add `has_softcap` (`attn_soft_cap && f_attn_logit_softcapping != 0.0f || LLM_ARCH_GROK`), `has_attn_sinks`, `is_indexer`, `is_mla()`, `other`, `host_backed` guards.
- [ ] Wire `ggml_sub(ctx, k_cur, layers[ikv].k_mean)` right before `ggml_set_rows` in `llama_kv_cache::cpy_k`.
- [ ] Add `k_mean` undo/redo in `llama_kv_cache::build_rope_shift` around `k_rot` / `rp.k_norm` / `ggml_rope_ext`.
- [ ] Implement `UNINITIALIZED` / `ACTIVE` / `DISABLED_FOR_EPOCH` transitions across `clear()`, `seq_rm()`, `seq_keep()`, and calibration helper.
- [ ] Serialize `k_mean` in `state_write_data` / `state_read_data` and bump `LLAMA_SESSION_VERSION` / `LLAMA_STATE_SEQ_VERSION` in [`include/llama.h`](include/llama.h).
- [ ] Rename env/flag from `BEL_KV_MTI*` to `llama_context_params` / `LLAMA_KV_MEAN_CENTER_DISABLE`.
- [ ] Complete expanded benchmark matrix above (including Qwen3-4B/8B or Qwen4, `>=50` chunks wikitext-2, `--kl-divergence`, `Q4_1`, and `LLAMA_ATTN_ROT_DISABLE` ablation).
- [ ] *(Optional follow-up PR)* Fuse `SUB + SET_ROWS` into backend quantized `set_rows` kernels (CUDA/Metal/Vulkan).
