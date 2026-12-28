# Muse-Glimmer 1.5 30B on Tesla V100 (Strata-V100)

Support for **Muse-Glimmer 1.5 30B** GGUFs (architecture `muse-glimmer`), built on the vendored
llama.cpp checkout in `third_party/llama.cpp` (pinned `3cf0325`) with `sm_70` CUDA kernels.
The engine binary is **`strata-muse`**; `strata --model <muse-glimmer.gguf>` detects the
architecture from the GGUF header and execs it automatically.

## Model architecture (verified from the GGUF header)

| Field | Value |
| --- | --- |
| `general.architecture` | `muse-glimmer` |
| Layers | 52 (`3 × SWA-2048 + 1 × global NoPE`, repeated 13 times; global at `il=3,7,...,51`) |
| Hidden / FFN | 6,656 / 19,968 (SwiGLU) |
| Attention | Gated: 32 Q heads, 2 KV heads, `head_dim=128`, QK-norm, `sigmoid(gate) * attn_out` |
| RoPE | NeoX θ=500,000 on SWA layers only; global layers NoPE |
| Output | `logit_scale=0.1961161`, `final_logit_softcapping=20`, vocab 202,048 |
| Context | 1,048,576 native; this guide targets 262,144 |
| IQ3_S file | 13,442,362,880 B; 10.01 GiB of compute weights on GPU, 2.50 GiB BF16 `token_embd.weight` in host RAM |

Global-layer KV per token: `13 layers × 2 KV heads × 128 × 2 (K,V) = 6,656 elements`
= **13,312 B/token at f16/bf16** = **3.25 GiB at 262,144 tokens**.
39 SWA layers use a compact 2,048-token ring (~90 MiB/sequence at f16) instead of full context.
`10.01 + 3.25 + ~0.09 + ~1.0 GiB compute/graph ≈ 14.4 GiB`, fitting a 16 GiB V100 with
**bf16 or f16 global KV — no int8 required**.

## Build

cmake -S . -B build-win-release -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 ^
  -DSTRATA_MUSE_GLIMMER=ON ^
  -DSTRATA_MUSE_NINJA=C:/Users/Jonathan/Desktop/ninja.exe
cmake --build build-win-release --target strata strata-muse-engine

The `strata-muse-engine` ExternalProject first runs `cmake/strata_muse_patch.cmake`, which idempotently
applies `patches/muse-glimmer-v100-llamacpp.patch` to the gitignored `third_party/llama.cpp` checkout
(pulled by `setup.py`), then builds `strata-muse` with `GGML_CUDA=ON` and `sm_70`.

`STRATA_MUSE_GLIMMER=ON` builds `strata-muse` as an isolated CMake `ExternalProject` against
`third_party/llama.cpp` so its `GGML_CUDA=ON` / shared-library cache settings never collide with
Strata's own static ggml-cpu build. The `strata` launcher registers `muse-glimmer` in
`include/strata/artifact/model_family.hpp` and dispatches to the sibling `strata-muse` binary.

## Run

```bat
strata-muse --model K:\AIModels\Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf ^
  --ctx 262144 --kv bf16 --ngl 99 --host-kv-gb 16 --port 8080
```

or via the Strata launcher:

```bat
strata.exe --model K:\...\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf --ctx 262144 --kv bf16
```

## Concurrent 262k windows (one V100 16 GB)

q8_0 global KV halves the 262k KV footprint to 1.63 GiB and fits **two independent
262,144-token slots** with all 10.01 GiB of weights on GPU (no host KV offload required):

```bat
strata-muse --model ...\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf ^
  --ctx 524288 --kv q8_0 --n-parallel 2 --ngl 99 --port 8080
```

`--n-parallel` passes `-np 2 -kvu`, and adaptive ubatch picks `-ub 1024` at
`--ctx >= 524288`. Measured with two concurrent 512-token prompts: **30.3 tok/s per
stream, 60.6 tok/s aggregate**, TTFT 2.01 s, 46 °C. Three 262k windows
(`--ctx 786432 -np 3`, 4.98 GiB global KV) OOM on the compute pp buffers
(-1069 MiB request at `-ub 512`). DFlash-2 at 262k also OOMs even at `-ub 512`
(draft `ctx_other` KV + 1.78 GiB draft weights); keep speculation at ≤16k context.


Key flags:

| Flag | Purpose |
| --- | --- |
| `--ctx N` | Context length (default 262,144) |
| `--kv TYPE` | Global KV type: `bf16`, `f16`, `q8_0`, `q4_1`, `q5_0`, `q5_1`, `iq4_nl`, `f32` (default `f16`) |
| `--kv-swa TYPE` | Separate SWA-ring KV type (hybrid cache; port of llama.cpp PR #35154) |
| `--ngl N` | GPU layers (default 99 = all compute weights) |
| `--n-parallel N` | Concurrent sequences; also selects DFlash-2 draft width |
| `--host-kv-gb N` | Host RAM KV/prompt-cache budget in GiB (`-cram`, default 8; 64 GB sysRAM allows 16–32) |
| `--dflash FILE --draft-n N` | DFlash-2 speculative decoding; width auto 7/4/3 by concurrency (1CatRT #1954) |
| `--mmproj FILE` | Muse-Glimmer 1.5 vision projector (`mmproj-...-Q8_0.gguf`) |
| `--bench-pp N --bench-tg N --bench-chunk N` | Deterministic prefill/decode benchmark |
| `--bench-prefix-reuse` | Save KV state to host RAM, clear GPU KV, restore, and verify greedy parity |
| `--no-flash-attn` | Disable Flash Attention (for A/B) |
| `--` | Any remaining flags are passed through to llama-server (`-ctk`, `-ctv`, `--cache-type-k-swa`, etc.) |

## Improvements ported into this branch

1. **Hybrid global/SWA KV cache types** (`--cache-type-k-swa`, `--cache-type-v-swa`,
   `--kv-swa`): `llama_context_params`, `llama_memory_params`, `llama_kv_cache_iswa`,
   `common_params`, `common/arg.cpp`, plus FA block-size validation for both tiers.
   Lets the 13 long-lived global layers keep bf16/f16 KV while the 39 SWA-ring layers use
   q8_0 (or vice versa). Adapted from llama.cpp PR #35154 to pinned `3cf0325`.
2. **Compact SWA-2048 ring by default** (`swa_full=false`, `kv_unified=false`):
   avoids allocating 262k cells for the 39 sliding-window layers (3.9× KV reduction at 262K,
   cf. ik_llama.cpp PR #3263's `--swa-compress` measurement).
3. **Concurrency-aware DFlash-2 width** (7 / 4 / 3 draft tokens for 1–4 / 5–8 / ≥9 streams),
   adapted from 1CatRT PR #1954 `muse_glimmer_spec_widths_for_bucket`, plus GPU-first KV
   budgeting diagnostics from 1CatRT PR #2239.
4. **Host-RAM KV offload**: `-cram` host prompt-checkpoint cache (up to `--host-kv-gb`),
   plus `--bench-prefix-reuse` exercising `llama_state_get_data` / `llama_state_set_data`
   for full KV state save/restore with deterministic verification.
5. **SM70 FA quant build**: `GGML_CUDA_FA_QUANTS=f16-f16;bf16-bf16;q8_0-q8_0;q4_1-q4_1`
   enables Flash Attention with quantized K/V on Volta (which has no native FP8/BF16 MMA).

## Benchmark results

See [`bench/muse_glimmer/REPORT.md`](../bench/muse_glimmer/REPORT.md) for the exhaustive
trial-and-error, prefill/decode sweeps, KV precision comparisons, V100 env-kernel tuning,
host-RAM KV offload measurements, and the final recommended configuration.
