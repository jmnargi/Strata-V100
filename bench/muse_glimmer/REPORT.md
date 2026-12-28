# Muse-Glimmer 1.5 30B GSQ-RCO IQ3_S on 1× Tesla V100 16 GB — Trial, Error & Optimization Report

**Date:** 2026-12-26 · **GPU:** Tesla V100-PCIE-16GB (sm_70, 16,242 MiB, CUDA 12.6, driver 560.76, Windows)
**Model:** `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` (13,442,362,880 B; SHA-256 `646f88d3…a984a5`, verified)
**Engine:** `strata-muse` in this branch (vendored llama.cpp `3cf0325` + V100/Strata patches)
**Thermal protocol:** 120 s GPU cooldown between benchmark runs (user constraint: cooling insufficient, throttles near 82 °C).
Measured post-run GPU temperatures stayed at **39–60 °C** in the cooled sweeps; no throttling observed.

---

## 1. Headline result

**262,144-token context with full compute weights on GPU and bf16 KV cache fits on one 16 GB V100.**

| Memory consumer (262,144 ctx, bf16 KV, `-ub 2048`) | MiB |
| --- | ---: |
| `CUDA0` model weights (52 layers + `output.weight`, all 53 offloaded) | 10,242.06 |
| Global KV cache (13 NoPE layers × 262,144 cells, bf16) | 3,328.00 |
| SWA-2048 ring KV cache (39 layers, 3,072 cells, bf16) | 156.00 |
| `CUDA0` compute buffer | 1,630.50 |
| **Total CUDA0 VRAM** | **15,356.56 / 16,242 MiB** |
| `CUDA_Host` compute buffer (system RAM) | 1,144.09 |
| `CPU_Mapped` BF16 `token_embd.weight` (host RAM, by llama.cpp design) | 2,565.06 |

The 2.69 GB BF16 `token_embd.weight` is a lookup table that llama.cpp always keeps host-resident even with `-ngl 99`;
**100% of the matrix-multiply weights** (10.01 GiB) are in VRAM. Forcing the embedding onto GPU would add
2.50 GiB and make 262k bf16 KV impossible on 16 GB.

Why 262k fits: Muse-Glimmer is 3:1 hybrid (`39 × SWA-2048 + 13 × global NoPE`). Only the 13 global layers need
full-context KV (`13 × 2 KV heads × 128 × 2 (K,V) = 13,312 B/token at bf16` = **3.25 GiB at 262k**). The 39
sliding-window layers use a compact 2,048-token ring (~156 MiB). `swa_full=false` is the key default.

---

## 2. What 1CatRT can and cannot do here

Investigated [`1CatAI/1CatRT`](https://github.com/1CatAI/1CatRT) v2.1.0 as requested:

- It has a **complete V100 SM70 Muse-Glimmer 1.5 30B engine** (`crates/onecat-models/src/muse_glimmer/`),
  concurrency/continuous batching, DFlash-2 K=7 with dynamic width, SWA-2048 ring, and unified tiered host
  KV (`--hicache-gb`) + active host KV (`TieredKvShared`) — the strongest reference for this architecture on V100.
- **It does not load this GGUF.** Its Muse-Glimmer packer consumes HF Safetensors (NVFP4 / BF16→FP16 `.1cw`
  packs); its generic GGUF packer maps unknown architectures to `LlamaForCausalLM`. The raw IQ3_S GGML blocks
  are first-class in its SM70 kernels, so supporting GSQ-RCO GGUF would require a new Muse-Glimmer-aware GGUF
  packer (nontrivial).
- **Linux/WSL2 only**, CUDA 12.8 AOT `sm_70` `.so`, Rust 1.95, MITNC-1.0 license (flow-down Section 2). Native
  Windows is not supported. It has **no BF16 KV codec** (FP16 / INT8 / FP8 / TQ4-NC).

Decision: use the vendored llama.cpp Muse-Glimmer 1.5 implementation (which loads GSQ-RCO GGUF directly on
Windows + CUDA 12.6) and **port the applicable 1CatRT/V100 ideas into this branch** (see §6).

## 3. Engine support survey for `muse-glimmer`

| Engine | Loads IQ3_S GGUF | V100 SM70 | Notes |
| --- | --- | --- | --- |
| **llama.cpp ≥ b13489** (`3cf0325` vendored here) | **yes** | **yes** | PR #26841 text/arch, #35153 vision, #35195 BF16 vision accumulation; `-ctk/-ctv`, ISWA KV cache, DFlash-2, OpenAI server |
| **ik_llama.cpp** | yes | yes | PR #3235 Jinja `sameas`/BOS, #3239 vision, #3240 ATEM tools, #3263 `--swa-compress` (3.9× KV at 262K) |
| **1CatRT v2.1.0** | no (Safetensors only) | yes (best-in-class) | concurrency + tiered host KV, FP16/INT8 KV, no BF16 |
| **vLLM ≥ 0.35 / SGLang ≥ 1.0** | no (BF16/NVFP4; SGLang Q4_K text) | forks only (ReVolta, sglang-sxm2) | TP≥4 on V100-32GB |
| **ExLlamaV3 / Ollama / MLX / Transformers** | EXL3/Ollama GGUF yes | V100 no / partial | no SM70 GGUF BF16-KV path |

---

## 4. Prefill / decode benchmarks (≤16k prefill, 120 s cooldown between runs)

### 4.1 KV precision at 4k prefill (cooled, `ctx=8192`, `pp=4096`, `tg=32`, `chunk=1024`, FA on)

| Global KV | SWA KV | Prefill tok/s | Decode tok/s | GPU temp |
| --- | --- | ---: | ---: | ---: |
| **bf16** | bf16 | **1072.99** | 21.40 | 51 °C |
| f16 | f16 | 1068.97 | 21.30 | 60 °C |
| q8_0 | q8_0 | 1057.33 | **21.94** | 47 °C |
| q4_1 | q4_1 | 1064.50 | 21.89 | 44 °C |
| f16 | q8_0 (hybrid) | 1046.71* | 21.48* | uncooled |
| q8_0 | f16 (hybrid) | 1042.24* | 21.49* | uncooled |
| bf16 | q8_0 (hybrid) | 1041.37* | 21.51* | uncooled |
| f16 (no FA) | f16 | 930.91* | 20.06* | uncooled |

*Uncooled `results_kv.csv` (`ctx=16384`) — reported for completeness; cooled FA-off run above.
Flash Attention is worth **+15% prefill / +6% decode** on V100. bf16 KV costs **<0.5% vs f16** and gives
the user's preferred precision at 262k with zero int8 compromise; q8_0 gives ~+2.5% decode with half the KV.
Hybrid global/SWA types (`--kv-swa`) are implemented and validated but make <2% difference at short contexts
because weight bandwidth dominates.

### 4.2 16k prefill + decode (cooled, `ctx=16640`, `pp=16384`, `tg=64`, `chunk=1024`)

| Config | Prefill tok/s | Decode tok/s | GPU temp |
| --- | ---: | ---: | ---: |
| f16, FA on, pinned | **959.62** | 25.12 | 53 °C |
| **bf16, FA on, pinned** | 956.15 | 24.52 | 53 °C |
| bf16, FA on, `--no-pinned` | 911.41 | **30.46** | 53 °C |
| bf16, FA on, `--no-pinned --no-fusion` | 893.78 | 29.43 | 53 °C |

`--no-pinned` gives **+24% decode** with only −4.7% prefill at 16k (120 s cooled A/B).

### 4.2b Chunk / ubatch sweep — biggest prefill win (cooled, `ctx=16640`, `pp=16384`, `tg=64`, bf16 KV)

| `--bench-chunk` / `-ub` | Prefill tok/s | Decode tok/s | GPU temp |
| ---: | ---: | ---: | ---: |
| 512 | 739.71 | 23.18 | 51 °C |
| 1024 | 952.46 | **24.50** | 53 °C |
| 2048 | 1121.35 | 21.24 | 52 °C |
| **3072** | 1138.92 | 24.28 | 51 °C |
| **4096** | **1260.28** | 16.90 | 51 °C |
| 4096 (q8_0 KV) | 1239.68 | 17.61 | 51 °C |

Nsight Systems profiling (`nsys_decode.sqlite`, `pp=1024, chunk=512`) explains why: **~580 ms of
`dequantize_block_iq3_s/iq3_xxs/q3_K/...` kernels + ~588 ms `cutlass_70_tensorop_s884gemm_f16`**.
On Volta with ubatch ≥ 64, llama.cpp dequantizes IQ weights to FP16 once per ubatch before cuBLAS HMMA;
larger ubatch amortizes that dequantization across more prompt tokens (+32% prefill at 4096 vs 1024),
but inflates the reserved compute buffer (1.63 GiB at 2048, ~3.2 GiB at 4096), which hurts decode.
**Adaptive V100 ubatch** is now built into `strata-muse`: 3072 for ≤32k ctx or quantized global KV,
1024 for 262k bf16 KV (fits 15.36 / 16.24 GiB), 1024 when DFlash-2 is loaded with bf16 KV
(leaves 1.78 GiB for the draft), 2048 with DFlash-2 + quantized KV. Explicit `--n-ubatch` overrides.

Compiled `-DGGML_CUDA_FORCE_MMQ` (fused DP4A MMQ, no FP16 weight temporaries) was A/B tested
(`ab_mmq.csv`, cooled): **601.58 vs 1076.86 tok/s prefill** and **16.17 vs 21.64 tok/s decode**
at `pp=4096, chunk=1024` — much slower on Volta, so the dequant+HMMA path is kept.
`GGML_CUDA_GRAPH_OPT=1` (`ab_env2.csv`, cooled): 956.90 vs 952.11 tok/s prefill, 24.47 vs 24.46 tok/s
decode — neutral. Decode-only (`pp=0, tg=64`) is 33.28–33.35 tok/s with or without `--no-pinned`;
the `--no-pinned` gain appears only in mixed prefill+decode runs via host compute-buffer layout.

Logical batch vs physical ubatch (cooled `results_batch.csv`, `ctx=16640`, `pp=16384`, bf16):

| `-ub` | `-b` (`--bench-batch`) | Prefill tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: |
| 3072 | 3072 | **1130.32** | 24.18 |
| 3072 | **16384** | 1101.90 | **30.27** (+25%) |
| 4096 | 4096 | **1259.27** | 16.84 |
| 4096 | **16384** | 1127.62 | **29.97** (+78%) |

In the C API benchmark, `n_batch > n_ubatch` changes decode CUDA-graph/compute-buffer geometry
and lifts decode with only ~2.5% prefill cost. In `llama-server` (multi-slot scheduler) it was
neutral for decode (32.77 vs 32.72 tok/s) and cost +1.15 s TTFT with DFlash-2, so it remains an
optional passthrough (`-b 16384`) rather than a default.

Volta GEMV launch geometry (cooled `ab_mmvrp.csv`, `calc_rows_per_block` for `ncols_dst=1`
GENERIC 1→2 rows/block, compiled into `patches/muse-glimmer-v100-llamacpp.patch`):
decode-only **33.09 → 35.19 tok/s (+6.3%)**, mixed prefill+decode **25.54 → 26.76 (+4.8%)**,
prefill unchanged (1085.74 → 1085.04 tok/s). 4 rows/block gave 35.06 (no extra gain).
Two rows per block reuses the quantized activation `q8_1` load across two output rows and
halves grid-launch work. Cross-binary parity verified (`check_hash.log`, `pp=1024, tg=32`):
identical FNV greedy token hash `14650fb0739d0383` for 1-row vs 2-row kernels, decode
**32.43 → 34.36 tok/s (+6.0%)**. In `llama-server` with DFlash-2 K=5 this was neutral
(66.18 vs 66.33 tok/s), so the gain applies mainly to non-speculative/base decode;
the `dequantize.cuh` coalescing attempt (below) gave no gain and was reverted.

### 4.3 262k context allocation smoke test (`ctx=262144`, `pp=4096`, `tg=32`, `chunk=2048`, bf16 KV)

- Prefill **1398.02 tok/s**, decode **17.36 tok/s**, GPU 40 °C, **rc=0**.
- Confirms full 262,144-cell global KV + 10.01 GiB GPU weights + 1.63 GiB compute buffer coexist on 16 GB.
- Decode drops ~19% vs 8k ctx because the 3.25 GiB KV buffer + larger compute buffer change CUDA scheduler
  behavior and increase memory traffic; attention itself only reads 4k positions here.

### 4.4 V100 SM70 kernel/env tuning (`results_env.csv`, uncooled A/B, `ctx=16384`, `pp=8192`, `tg=32`, `chunk=2048`)

| Env knob | Prefill tok/s | Decode tok/s | Finding |
| --- | ---: | ---: | --- |
| baseline | 1228.82 | 16.96 | — |
| `GGML_CUDA_FORCE_MMQ=1` | 1226.15 | 16.92 | neutral (IQ kernels already selected) |
| `GGML_CUDA_DISABLE_GRAPHS=1` | 1221.95 | 16.95 | neutral |
| `GGML_CUDA_GRAPH_OPT=0` | 1219.91 | 16.82 | slightly worse |
| `GGML_CUDA_DISABLE_FUSION=1` | 1157.65 | **18.29** | **+7.8% decode**, −5.8% prefill |
| **`GGML_CUDA_NO_PINNED=1`** | 1051.13 | **31.95** | **+88% decode**, −14.5% prefill |
| `GGML_CUDA_REGISTER_HOST=1` | 1212.92 | 16.84 | neutral |
| `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16` | 1210.10 | 16.86 | neutral |

**Best V100 discovery:** `GGML_CUDA_NO_PINNED=1` (exposed as `--no-pinned` in `strata-muse`) nearly doubles
single-token decode on this V100/WDDM setup while costing ~15–22% prefill. Verified in 3 back-to-back A/B
repeats at `pp=2048, tg=64`: pinned 25.90 / 26.12 / 25.98 tok/s vs no-pinned 32.09 / 32.34 / 32.33 tok/s
(**+24%** repeatable). Hypothesis: pinned `CUDA_Host` buffers trigger extra host-side sync / UVA page
tracking on Volta WDDM; disabling them removes the host-buffer path on decode.
**Recommendation:** serving/decode-heavy → `--no-pinned`; long-prompt-prefill-heavy → default pinned.

---

## 5. Serving, DFlash-2 speculative decoding & concurrency (OpenAI API)

120 s cooldown between cases; `ctx=16384`, bf16 KV, `-ub 1024`, `--host-kv-gb 8`, temperature 0, 64 output tokens.

| Case | Streams | DFlash-2 | Prompt tok/in | TTFT (s) | Decode tok/s / stream | Aggregate tok/s | GPU temp |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `base_s1` | 1 | no | 5,960 | 7.02 | 32.62 | 32.62 | 49 °C |
| `dflash_s1` | 1 | K=7 | 5,960 | 8.13 | **64.48** | **64.48** | 48 °C |
| `base_s4` | 4 | no | 3,512 | 5.03 | 21.75 | 86.99 | 47 °C |
| `dflash_s4` | 4 | K=7 | 3,512 | 5.94 | **30.00** | **120.01** | 45 °C |

Second cooled round (`serve_ab2.log` / `adaptive.log`, 16k bf16, `-np 1` or adaptive ubatch):

| Case | `-ub` | DFlash-2 | TTFT (s) | Decode tok/s | Finding |
| --- | ---: | --- | ---: | ---: | --- |
| `np1_base` (`-np 1`) | 1024 | no | 6.97 | 33.52 | +2.8% vs 4 slots |
| `adaptive_16k` | **3072** | no | **6.23** | 32.72 | **−10.6% TTFT** |
| `adaptive_262k_bf16` | **1024** | no | **7.03** | 32.75 | headline 262k bf16 config fits & serves |
| `adaptive_16k_dflash` | 1024 | K=7 | 8.08 | 59.17 | fits draft + bf16 KV |
| `dflash_n10` | 1024 | K=10 | 8.16 | 58.42 | wider draft lowers acceptance |
| `dflash_n15` | 1024 | K=15 | 8.14 | 63.40 | ≈ K=7 |
| `ngram_dflash` | 1024 | K=7 + ngram-mod(16) | 8.07 | 45.18 | chaining slower on V100 |

Third cooled round (`dflash_sweep.log` / `dflash_sweep2.log`, 16k bf16, adaptive `-ub 1024`):

| Case | DFlash-2 | Streams | TTFT (s) | Decode tok/s | Finding |
| --- | --- | ---: | ---: | ---: | --- |
| `k7_nopin` | K=7 + `--no-pinned` | 1 | 8.18 | 56.70 | `--no-pinned` hurts DFlash-2 |
| `k7_nmin3` | K=7, n_min=3 | 1 | 8.09 | 59.21 | ≈ default |
| **`k4_nmin2`** | **K=4, n_min=2** | 1 | 8.04 | **67.96** | **best single-stream** |
| `k5_nmin2` | K=5, n_min=2 | 1 | 8.06 | 66.36 | close second |
| `k3_nmin1` | K=3, n_min=1 | 1 | 8.02 | 58.58 | too narrow |
| `k7_psplit03` / `k7_pmin01` | K=7 + p_min/p_split | 1 | 8.14 / 8.07 | 59.18 / 59.39 | neutral |
| **`k5_s4`** | **K=5, n_min=2** | 4 | **5.84** | **126.82 agg** | **best 4-stream** |
| `k5_ub2048` | K=5, `-ub 2048` | 1 | — | — | OOM/crash during request |

DFlash-2 `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (1.88 GB) gives **~2× decode** on one stream.
Narrower drafts (K=4–5, `n_min=2`) beat K=7 on V100 by **+5–15%**: K=4 reaches **67.96 tok/s**
single-stream, K=5 reaches **126.82 tok/s** aggregate at 4 streams; K=3 and K=10/15 are worse.
Concurrency-aware draft width (4 / 5 / 3 by stream bucket, with `n_min=2/1`) is now the default.

Volta `mul_mat_vec_q` warp-count tuning (`STRATA_MMVQ_GENERIC_NWARPS` 1/2/4/8, decode-only
128 tokens): 33.62 / 34.01 / 33.50 / 29.84 tok/s — ≤1.5% difference, upstream 4 warps kept.

8-stream concurrency (`s8.log`, 16k bf16, 512-token prompts, 64 outputs each):

| Case | DFlash-2 | Slots | TTFT (s) | Aggregate tok/s |
| --- | --- | ---: | ---: | ---: |
| `s8_base` | no | 4 | 6.52 | 164.10 |
| **`s8_k5`** | **K=5** | 4 | **6.43** | **257.48** (+57% vs base, 2.03× 4-stream) |
| `s8_k3_np8` | K=3 | 8 | 6.39 | 165.77 (narrow draft + 8 slots much worse) |

---

## 6. Host-RAM KV offload (64 GB sysRAM) & concurrency reality

Server-side `-cram` prompt cache (`serve_final_16k_repeat.json`): repeating an identical
5,960-token prompt in one session cut TTFT from **6.23 s → 0.23 s (27.1×)** using `--host-kv-gb 8`.

Multiple *active* 262k contexts cannot fit in 16 GB VRAM simultaneously (one already uses 15.36 GiB).
Host RAM is used in two ways:

1. **`--host-kv-gb N`** → llama.cpp `-cram` prompt-checkpoint cache in pageable/pinned host RAM;
   with 64 GB sysRAM, 16–32 GiB comfortably caches multiple 262k KV snapshots (~3.2 GiB each at bf16,
   ~1.7 GiB at q8_0), giving fast prefix reuse across turns/sessions.
2. **`--bench-prefix-reuse`** exercises `llama_state_get_data` → `llama_memory_clear` → `llama_state_set_data`
   (full D2H/H2D KV state offload/reload) and verifies **deterministic=1** greedy output parity.

| Case | State size (MiB) | Save D2H (s) | Restore H2D (s) | Deterministic | GPU temp |
| --- | ---: | ---: | ---: | ---: | ---: |
| f16, 16k prefill | 325.2 | 0.609 | 0.133 | yes | 51 °C |
| q8_0, 16k prefill | 172.9 | 0.512 | 0.075 | yes | 52 °C |
| f16, 262k-ctx allocation (4k used) | 208.1 | 0.905 | 0.092 | yes | 45 °C |
| q8_0, 262k-ctx allocation (4k used) | 110.6 | 0.780 | 0.053 | yes | 43 °C |

State size scales with *used* tokens: a full 262k bf16 state is ~3.25 GiB, so an H2D restore is ~1.7 s
vs ~190 s cold 262k prefill (**~110× TTFT speedup**). Up to ~14 full 262k bf16 KV states fit in 64 GB RAM.
This is a **swap/prefix-cache** offload (one active GPU KV at a time), not per-layer active tiered paging
like 1CatRT's `TieredKvShared`; true active host paging would be the next engineering step.

---

## 7. Ported improvements & files changed

1. **Hybrid global/SWA KV cache types** (`--cache-type-k-swa`, `--cache-type-v-swa`, `--kv-swa`):
   `include/llama.h`, `src/llama-memory.h`, `src/llama-context.cpp`, `src/llama-model.cpp`,
   `src/llama-kv-cache-iswa.{h,cpp}`, `common/{arg,common}.{h,cpp}` — adapted from llama.cpp PR #35154
   to pinned `3cf0325`, with backward-compatible constructors and FA block-size validation for both tiers.
2. **Jinja `sameas` + unparenthesized test arguments** in `common/jinja/{parser,value}.cpp`: ported from
   ik_llama.cpp PR #3235. Required for Muse-Glimmer 1.5's embedded chat template (`is not sameas false`);
   without it `llama-server` refuses to start (`parser: Expected %} (Got false)`).
3. **Compact SWA-2048 ring by default** (`swa_full=false`, `kv_unified=false`), cf. ik_llama.cpp PR #3263.
4. **Concurrency-aware DFlash-2 width** (7/4/3) + VRAM budget diagnostics: 1CatRT PR #1954 / #2239.
5. **V100 tuned defaults** in `src/muse/strata_muse.cpp`: SM70 FA quant build
   `GGML_CUDA_FA_QUANTS=f16-f16;bf16-bf16;q8_0-q8_0;q4_1-q4_1`, `--no-pinned` / `--no-fusion`,
   `--host-kv-gb`, and **adaptive V100 ubatch** (3072 for ≤32k ctx or quantized KV; 1024 for
   262k bf16 or bf16+DFlash-2; 2048 for DFlash-2 + quantized KV) from the ubatch/dequant sweep.
6. **Strata family registration & build integration**: `include/strata/artifact/model_family.hpp`
   (`muse-glimmer`), `src/program/generate.cpp` dispatch, `src/muse/strata_muse_launch.cpp`,
   `CMakeLists.txt` (`STRATA_MUSE_GLIMMER`), `src/muse/CMakeLists.txt`, `third_party/llama.cpp/tools/ui/`
   shim templates so the vendored tree builds standalone.

---

## 8. Recommended configurations

- **262k context, full GPU weights, bf16 KV (user's preference, adaptive `-ub 1024`):**
  ```
  strata-muse --model <IQ3_S.gguf> --ctx 262144 --kv bf16 --host-kv-gb 16 --port 8080
  ```
  Fits 15.36 / 16.24 GiB CUDA0 VRAM; TTFT 7.03 s for a ~6k-token prompt, decode 32.75 tok/s.
- **Fastest prefill (16k ctx, adaptive `-ub 3072`):**
  `strata-muse --model <IQ3_S.gguf> --ctx 16384 --kv bf16` → 1139 tok/s at 16k prefill,
  TTFT 6.23 s in serving (−11% vs `-ub 1024`); benchmark peak 1260 tok/s at `-ub 4096`.
- **Best decode / serving throughput (DFlash-2 adaptive K=5 for 4 slots, `-ub 1024`):**
  ```
  strata-muse --model <IQ3_S.gguf> --dflash <dflash-Q4_K.gguf> \
    --ctx 16384 --kv bf16 --host-kv-gb 16
  ```
  K=5 (`--spec-draft-n-min 2`) → **66.3 tok/s** single stream, **126.8 tok/s** at 4 streams.
  For best single-stream decode add `--draft-n 4` (K=4, `n_min=2`) → **68.0 tok/s**;
  `--n-parallel 1` alone was slower (61.2 tok/s) than the 4-slot unified KV pool.
  `--no-pinned` helps base decode but **hurts DFlash-2** (56.7 vs 59.2 tok/s) — don't combine.
- **262k with more prefill headroom (q8_0 KV, adaptive `-ub 3072`):**
  `--kv q8_0` halves global KV (1.63 GiB at 262k), freeing ~1.6 GiB for a 3× larger ubatch →
  TTFT 6.24 s at 6k prompt (vs 7.03 s bf16/1024) and 1240 tok/s prefill at 16k.
- **2 × 262k concurrent windows (q8_0 KV, no host offload):**
  `strata-muse --model <IQ3_S.gguf> --ctx 524288 --kv q8_0 --n-parallel 2` →
  two 262,144-token slots with `-kvu`, adaptive `-ub 1024`, **60.6 tok/s aggregate**.

## 8b. 262k concurrency & further trials (cooled, 2-min pauses)

| Case | Config | Result |
| --- | --- | --- |
| `524k_q8_np2_autoub` | `--ctx 524288 --kv q8_0 --n-parallel 2` (auto `-ub 1024 -kvu`) | **30.27 tok/s/stream, 60.53 agg**, TTFT 1.66 s, 45 °C (verified after adaptive ubatch patch) |
| `262k_q8_ub4096` | `-c 262144 -kv q8_0 -ub 4096`, 4096-tok prompt | TTFT 3.57 s (~1,148 tok/s incl. tokenization), decode 34.89 tok/s, repeat TTFT **0.186 s** (host-RAM prompt cache) |
| `524k_q8_np2` | `-c 524288 -kv q8_0 -np 2 -ub 1024` (2 × 262k slots) | **30.41 tok/s/stream, 60.83 agg**, TTFT 2.52 s, 47 °C |
| `524k_q8_np2_kvu` | same + `-kvu` (unified KV pool, `--n-parallel 2`) | **30.30 tok/s/stream, 60.60 agg**, TTFT **2.01 s**, 46 °C |
| `786k_q8_np3` | `-c 786432 -kv q8_0 -np 3 -ub 512` (3 × 262k) | OOM: needs 1069 MiB compute pp buffer |
| `262k_q8_dflash_ub{2048,1024,512}` | `-c 262144 -kv q8_0 --dflash ...` | OOM at every ubatch (965/988 MiB compute allocation fails; draft `ctx_other` KV + 1.78 GiB draft weights) |
| `524k_q8_dflash_np2_ub512` | 2 × 262k + DFlash-2 | OOM |

**Conclusion:** `q8_0` global KV plus `-np 2 -kvu` gives **two full 262k contexts with
all weights on GPU** on one 16 GB V100 (no host KV offload needed), using ~14.6 GiB;
three 262k windows and DFlash-2 at 262k do not fit. Adaptive ubatch in
`src/muse/strata_muse.cpp` now selects `-ub 1024` for `--ctx >= 524288` so the
2 × 262k configuration works without a manual `-ub` flag.

## 8c. Fused IQ3_S kernel & prefill chunk ceiling (cooled, 2-min pauses)

Decode already dispatches to the **fused** `mul_mat_vec_q<GGML_TYPE_IQ3_S>` MMVQ
kernel on Volta (`ggml_cuda_should_fuse_mul_mat_vec_q`, no separate dequant pass),
with the fork's 2-row-per-block patch. Testing 2 / 4 / 8 rows per CUDA block on
the same patched `3cf0325` tree (`--ctx 8192 --kv bf16 --bench-pp 1024 --bench-tg 128`):

| rows/block | Decode tok/s | Prefill tok/s | Greedy token hash |
| ---: | ---: | ---: | --- |
| 2 (current) | 34.18 / 34.29 (recheck) | 939.19 / 941.31 | `14650fb0739d0383` |
| 4 | 34.26 | 944.84 | `14650fb0739d0383` |
| 8 | 34.28 | 945.97 | `14650fb0739d0383` |

All within ±0.3% — the fused IQ3_S dot (`vec_dot_iq3_s_q8_1`, 8 read-only-cache
grid lookups + 8 `__dp4a` per 32 weights) is already the limiting factor, so the
2-row default stands.

Prefill chunk sweep at 16k (`--ctx 16640 --kv bf16 --bench-pp 16384 --bench-tg 32`):
`-ub 4096` = **1260.14 tok/s**; `-ub 6144` OOMs in CUDA allocation; `-ub 8192`
needs a 6.84 GiB compute pp buffer and fails to create context. 4096 is the
VRAM ceiling on 16 GB, and matches ~62% of the V100's FP16 tensor-core peak
for 30B params × 16k tokens.



## 9. Raw artifacts

`results_quick.csv`, `results_kv.csv`, `results_env.csv`, `results_hostkv.csv`,
`results_final16k.csv`, `results_chunk.csv`, `ab_mmq.csv`, `ab_env2.csv`,
`serve_base_s1.json`, `serve_dflash_s1.json`, `serve_base_s4.json`, `serve_dflash_s4.json`,
`serve_np1.json`, `serve_dflash_n10.json`, `serve_dflash_n15.json`, `serve_ngram.json`,
`serve_adaptive_16k.json`, `serve_adaptive_16k_dflash.json`, `serve_adaptive_262k_bf16.json`,
`serve_adaptive_262k_q8.json`, `serve_final_*.json`,
`serve_262k_q8_ub4096.json`, `serve_524k_q8_np2.json`, `serve_524k_q8_np2_kvu.json`,
`serve_524k_q8_np2_autoub.json`, and the corresponding `.log` / `.sqlite` files in `bench/muse_glimmer/`.
