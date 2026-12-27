# Betelgeuse-hurrdurr (`opt/betelgeuse-mega`) — Benchmarks & Research Lab

Built and live-verified on a single consumer workstation:
- **GPU:** NVIDIA RTX 3060 12 GB (`sm_86`, GA106, `360 GB/s` GDDR6 bus)
- **CPU / RAM:** Intel Xeon E5-2680 v4 (14c/28t Broadwell AVX2, pinned `taskset -c 0-11 -t 12`), `15.5 GiB` RAM
- **OS:** CachyOS Linux (`btrfs`)

---

## 1. Dense-Model "Trifecta" — Breaking the 360 GB/s Wall on `Miku-12B` (`Q4_K_M`, 0.0 MiB Extra Weight VRAM)

Three orthogonal, opt-in `sm_86` CUDA engines stacked together on `Mistral-Nemo-12B` (`mn12b_npow-Q4_K_M.gguf`, `7.4 GiB`, `-fa on -ctk q8_0 -ctv q8_0`):

1. **`H.264 BitNest 2+2` (`BEL_H264_BITNEST=1`)** — Repacks `ffn_gate` + `ffn_up` **in-place** (`Q4_K 4.50 bpw → 4.25 bpw` nested 4-plane Lloyd-Max bit-planes = **0.0 MiB extra weight VRAM**). Stores an orthonormal `B=64` prefill/rolling subspace `(Q_basis, Y_basis)` (`~157 MiB` total across 38 layers). On decode, projects $x_t$ onto $Q$ (`Y_basis · α` via coalesced 32B sectors) and computes the residual $r_t = x_t - Q^\top \alpha$ via **90° bit-sliced `AND + __popcll`** on the top 2 bit-planes (`2.25 bpw`, `706.7 GB/s` effective).
   - **MP3-VBR Surprise-Gated 4-Plane POPC (`BEL_H264_VBR_THR=0.80`)**: When `||r_t|| / ||x_t|| > vbr_thr`, upgrades on-the-fly in registers to all 4 bit-planes (`17.93 dB` pure `AND + __popcll`) from the exact same VRAM bytes, and writes truly novel tokens (`> 0.90`) back into rolling `(Q_basis, Y_basis)` slots with zero host sync.
2. **`RoShift` Sparse `ffn_down` (`BEL_ROSHIFT_DOWN=0.60`)** — Online 6-iter IRLS L1-median Lazy Shift (`b_lazy = W·m`, 10 KB/layer) + 4×-MLP `__ldcs` SoA column-major sparse GEMV skipping 60% of dead SwiGLU columns.
3. **`sm_86` 1-Bit `vpshufb` `lm_head` Sieve + Pre-`lm_head` Grammar Skip (`BEL_LMHEAD_SIEVE=1`, `BEL_GRAMMAR_SIEVE=1`)** — Continuous-`h` 4-bit LUT × 1-bit sign matrix screening (`100.00%` Top-1 @ `K=2048`, `med_KL = 0.0078`) + 100% lossless pre-`lm_head` constrained JSON/grammar skip.

### Live A-B-A-B Results (`Miku-12B Q4_K_M`, 200 tokens, `-ctk q8_0 -ctv q8_0`, RTX 3060)

| Configuration | Decode `tok/s` | `ms/tok` | vs. Dense | Notes |
|---|---:|---:|---:|---|
| `dense_base` (native `Q4_K_M`) | `38.32 tok/s` | `26.10 ms` | `1.00×` | Exact baseline |
| `TRIFECTA` + MP3-VBR (`vbr_thr=0.72`, `auto`) | `43.26 tok/s` | `23.12 ms` | `+12.9%` | Zero rare-name typos, rolling I-frames |
| `TRIFECTA` + MP3-VBR (`vbr_thr=0.78`, `auto`) | `44.32 tok/s` | `22.56 ms` | `+15.7%` | Zero typos, balanced speed/quality |
| `TRIFECTA` + MP3-VBR (`vbr_thr=0.82`, `q4_0` down) | **`46.11 tok/s`** | **`21.69 ms`** | **`+20.3%`** | Zero typos, crisp RP prose |
| `TRIFECTA` Turbo (`vbr_thr=0`, pure 2-plane POPC) | **`57.91 tok/s`** | **`17.27 ms`** | **`+51.1%`** | **`~428 GB/s` effective (>118% of 360 GB/s bus!)** |

*(Earlier 40-layer GPU perplexity audit on `Miku-12B`: raw 2-plane `PPL 37,495` → `H.264 B=64 + 2-plane` **`PPL 9.298` vs `9.209` exact `Q4_K_M`** (`+0.97%`, `4,032×` PPL rescue, `86.8%` P-Frame Top-1, `96.0%` Top-5).)*

### Recommended `bel-server` Launch Command (`Miku-12B`)

```bash
BEL_H264_BITNEST=1 BEL_H264_BASIS=64 BEL_H264_VBR_THR=0.80 \
BEL_ROSHIFT_DOWN=0.60 BEL_ROSHIFT_DOWN_FMT=auto \
BEL_LMHEAD_SIEVE=1 BEL_LMHEAD_SIEVE_K=2048 BEL_GRAMMAR_SIEVE=1 \
BEL_GRAPH_RESERVE_MAX_OUTPUTS=16 \
taskset -c 0-11 bel-server \
  -m /path/to/mn12b_npow-Q4_K_M.gguf \
  -c 16384 -b 512 -ub 512 \
  -ngl 99 -np 1 -t 12 -fa on \
  -ctk q8_0 -ctv q8_0 \
  --no-warmup --port 8080
```
*(Set `BEL_H264_VBR_THR=0` for `57+ tok/s` turbo mode, or keep `0.78–0.82` for crisp zero-typo long-context RP.)*

---

## 2. Offloaded MoE + Speculative Decode — `Qwen4-35B-A3B-Unbound` v2.0 (`RCO-IQ3_S`)

Combining our stacked optimizations (`opt/async-pager-swar`, `opt/s3fifo-skew-slots`, `opt/sam-spec`, `opt/iq4xs-repack`, `opt/cpu-macro-fuse`, `opt/vram-diet`, `opt/cuda-lmhead-sieve`, upstream Betelgeuse `N13–N19`) with `Qwen4-35B-A3B-Unbound` v2.0 `RCO-IQ3_S` + `DFlash2-MXFP4`:

- **Warm Decode Speed:** **`50.46 tok/s`** (`19.8 ms/tok`) on RTX 3060 12 GB + 12 pinned Xeon E5-2680 v4 cores (`CPU_MOE=26`, `14` GPU layers, `MOE_CACHE=1536 MiB`, `-c 32768`, `--load-mode mmap`)
- **Memory Footprint:** **`10,286 MiB` VRAM** (`1.75 GiB` free headroom), **`7.4 GiB` Host RSS** on a `15.5 GiB` machine (zero swap)
- **Key CPU Win:** Pinning `taskset -c 0-11 -t 12` avoids Broadwell's `t=28` SMT/spin-wait cliff (`18.2×` regression: `30.92` vs `1.70 tok/s` on `Qwen3-0.6B`).

---

## 3. Additional Engine Features on `opt/betelgeuse-mega`

- **Sync-stall & I/O fixes:** Async `moe_pager` streams + unlock before sync + O(1) LRU; removed `qwen4exp.cpp` sync 8-byte stream-0 D2H; device-side `lightning-indexer` early-return; O(`penalty_last_n`) sampler fast path; ping-pong `qsa-host-store`; `io_uring` `SINGLE_ISSUER|COOP_TASKRUN|DEFER_TASKRUN`.
- **MoE Caching (`S3-FIFO`):** Probation + main + exact `ghost_present` + skew-aware per-layer quotas (`llama-moe-cache-lru.h`).
- **Exact Suffix Automaton Speculation (`--spec-type sam`):** 100% lossless adaptive-length SAM (`3.91×` on Code, `21%` fewer wasted drafts on RP).
- **CPU Kernels:** Bit-exact `0.00e+00` 4-row `IQ4_XS` AVX2 repack (`1.52×–2.51×` on Qwen4 MoE shapes), fused `ADD+RMS_NORM+MUL` & `gate+up+SwiGLU`, L1 Q8 activation reuse.
- **VRAM Diet:** `BEL_GRAPH_RESERVE_MAX_OUTPUTS=16` reclaims `~1.2–1.6 GiB` VRAM for `--moe-cache-mib`; deduplicated KV Hadamard matrices; `BEL_GLIMMER` guard.
- **Models & Runtimes:** Ported `OpenSenseNova/SenseNova-Decision` runtime & localization heads + upstream `llama.cpp` PR `#32766` (Dory 2.0 + rectangular GDN).

---

## 4. The 16-Idea "Monkey-Typewriter" & Database-Assimilated Kill-Test Scorecard

Every idea was tested against real model weights (`Miku-12B` / `Qwen3-0.6B`) and real activations — **no hand-waving, brutal kills**.

| # | Idea | Measured Result | Verdict |
|---:|---|---|---|
| 1 | **H.264 P-Frame Subspace Coding** (runtime `Q_basis`/`Y_basis` residual) | `50%–83%` of input energy in `B=64` subspace; rescues 2-bit `Miku-12B` from `PPL 37,495 → 9.298` (`4,032×`!) | **SHIPPED (`h264-bitnest.cu`)** |
| 2 | **90° Bit-Sliced `AND + __popcll` (BitNest 2+2)** | `58.4 µs` (`706.7 GB/s` eff) at 2b, `30.2 µs` (`1,369 GB/s`) at 1b on RTX 3060; 0.0 MiB extra weight VRAM | **SHIPPED (`h264-bitnest.cu`)** |
| 3 | **MP3 VBR Bit-Reservoir** (surprise-gated `2b → 4b` POPC + rolling I-Frame) | `2.55×` lower KL on 28-layer `Qwen3-0.6B`; kills `"Mku"` typos on `Miku-12B` at `44–46 tok/s` | **SHIPPED (`h264-bitnest.cu`)** |
| 4 | **Continuous-`h` × 1-Bit `vpshufb` `lm_head` Sieve + Grammar Skip** | `100.00%` Top-1 @ `K=2048` (`med_KL=0.0078`), `6.27×–10.16×` CPU speedup, `540 MB → 63.5 MB` | **SHIPPED (`lmhead-sieve`)** |
| 5 | **PostgreSQL BRIN** (`[K_min, K_max]` 16-tok KV pages @ 32K) | Needle **Rank `#1 / 2048`** in all 4 RoPE/outlier regimes; `top-32` pages (`1.6%`) keep `66%–73%` mass | **HIT (Top-K ranker, not provable pruner)** |
| 6 | **Redis HyperLogLog Adaptive `S3-FIFO` (`64 B`)** | `+1.75%` hit rate (`50.32% → 52.07%`) on phase-shifting 26-layer MoE; 512 B CMS **failed (`-9.71%`)** | **HLL = HIT / CMS = KILLED** |
| 7 | **Depth-ODE Layer Extrapolation** | Layer-to-layer cosine similarity `0.031` (orthogonal bases) | **KILLED** |
| 8 | **Dual-Ridge Layer Wormhole** | `31%` Top-1 match — skips too much nonlinear composition | **KILLED** |
| 9 | **SMEM 256-Entry LUT (`sm_86`)** | `47–98 GB/s` — crushed by 32-way shared-memory bank conflicts | **KILLED** |
| 10 | **SACD / Floyd-Steinberg 1-Bit Error Diffusion** | Real adjacent activation correlation `0.394 < 0.70` → `PPL 70.9 → 114.1` (worse than raw sign) | **KILLED** |
| 11 | **Matryoshka Diagonal Channel Staircase (`1.4 bpw`)** | `PPL 45.6` vs `20.9` MP3 VBR — dropping bottom 20% channels hurts more than uniform VBR | **KILLED** |
| 12 | **Bi-Sorted 2D Haar Wavelet ("JPEG2000 Weights")** | `+0.50 dB` over unsorted Haar — weights remain white noise after bi-clustering | **KILLED** |
| 13 | **Barnsley 16×16 Dihedral Fractal IFS Atlas (`1 MB` L2)** | Only `11%` Frobenius energy captured by 2,048 canonical tiles | **KILLED** |
| 14 | **Hamilton Quaternion (`4×4 → 4` floats) Folding** | `25.00%` (top-1) / `43.75%` (top-2) energy — exact theoretical random Gaussian floor | **KILLED** |
| 15 | **Cross-Layer Procrustes / `.kkrieger` Procedural Shaders & `kkrunchy` 2D Signs** | Cross-layer `cos=0.45`; 2D sign entropy `H_2D = 0.991 bpw`, `zstd -19 = 1.000`; FFT/Philox = JL noise floor | **KILLED** |
| 16 | **PostgreSQL GIN on `lm_head` Outliers & Low-Rank SVD-INT8 (`R=128`)** | GIN `15.0%` Top-1 (top-32 `|h|` outliers hold `70.3%` energy but only `24.5%` winning margin!); SVD-128 `27.0%` Top-1 (`22.4%` energy) | **KILLED (proves why 1-bit full-rank sieve wins!)** |

### Unifying Physical Law Discovered
> **Pretrained LLM static weight space is near-maximum-entropy isotropic Gaussian noise** — every static weight-compression geometry (Haar wavelets, fractal atlases, quaternions, 2D sign context coding, procedural shaders, low-rank `lm_head` SVD) hits the Shannon/Johnson-Lindenstrauss white-noise wall.
> **Every single genuine speedup (`H.264 P-Frame`, `MP3 VBR`, `RoShift`, `1-Bit vpshufb Sieve`, `BRIN KV Pages`, `HLL S3-FIFO`) exploits low-dimensional structure in *runtime activation space*!**
