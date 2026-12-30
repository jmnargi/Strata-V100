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
| Default serving file | `AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF` `Muse-Glimmer-1.5-30B-Uncensored-IQ3_S.gguf`, 12,524,102,336 B (11.65 GiB total GGUF, rank-1 uncensored edit baked in; HF BF16 top-1 agreement 92.064%, KL 0.05725). With 262k `q8_0` KV + DFlash-2 K=15: **14.86 GiB device bytes**, 12/13 global KV layers resident + 136 MiB host KV, all compute weights on GPU (`gpu_emb=0`, `cpu_ffn=0/0`). |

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
strata-muse --model K:\AIModels\Muse-Glimmer-1.5-30B-Uncensored-GGUF\Muse-Glimmer-1.5-30B-Uncensored-IQ3_S.gguf ^
  --ctx 262144 --kv bf16 --ngl 99 --host-kv-gb 16 --port 8080
```

or via the Strata launcher:

```bat
strata.exe --model K:\...\Muse-Glimmer-1.5-30B-Uncensored-IQ3_S.gguf --ctx 262144 --kv bf16
```

## Concurrent 262k windows (one V100 16 GB)

q8_0 global KV halves the 262k KV footprint to 1.63 GiB and fits **two independent
262,144-token slots** with all 10.01 GiB of weights on GPU (no host KV offload required):

```bat
strata-muse --model ...\Muse-Glimmer-1.5-30B-Uncensored-IQ3_S.gguf ^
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

## Native Strata-V100 glimmer engine (`strata-glimmer`)

Upstream Strata's native `engine/src/glimmer` C++/CUDA engine (including the SM70 Volta paths
`glimmer_attn70.cuh`, `glimmer_prefill70.cuh`, `glimmer_v70.cu`, `glimmer_tiles70.cu`) is
ported to `src/glimmer/` with `include/strata/quant/strata-quant-common.h` and
`third_party/stb/stb_image.h`. It reads the IQ3_S GGUF directly (no llama.cpp) and builds
standalone for `sm_70`:

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set PATH=C:\Users\Jonathan\Desktop;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin;%PATH%
cmake -S src/glimmer -B build-glimmer -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70
ninja -C build-glimmer strata-glimmer -j 8
```

`strata-glimmer --info <gguf>` reads the 52-layer / 6656-hidden / 2-KV-head model natively.
Serving uses Strata's own server (`serve/server.py --engine strata`) and Strata web UI:

- `muse-glimmer-v100-tailscale.json` + `serve-muse-glimmer-tailscale.bat`
- Native engine args: `--model K:/AIModels/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-IQ3_S.gguf --draft <dflash-Q4_K.gguf> --draft-k 15 --capacity 262144 --kv q8_0 --serve`
- With the default Uncensored IQ3_S (262k `q8_0`, draft K=15): **14.86 GiB device bytes**, 12/13 global KV layers resident + 136 MiB host KV, all compute weights on GPU; 153-token chat prompt 94 greedy tokens in 1.28 s (**72.7 tok/s**), `17*23` → `391`. Forcing 13/13 VRAM KV spills one FFN layer to CPU and drops to 27.7 tok/s; leave `GLIMMER_KV_RESIDENT` unset.
- Previous ISTA-DASLab IQ3_S measurements (historical; this quant is no longer the default):
- Measured on the V100: 262k context + DFlash-2 K=4 **14.27 GiB VRAM** (q8_0 global KV,
  fp16 SWA ring), model name `local`, no API key, Strata web UI at `/` (`<title>Strata</title>`),
  **73.07 tok/s** single-stream decode over Tailscale (`/v1/chat/completions`), 0.74 s TTFT
  for a short prompt, 5.79 s for a 4k-token prompt.
- DFlash-2 verify width K=15 fills all 16 rows of the WMMA FP16 tensor-core tiles in the target verify
  pass and amortizes the weight read over the whole draft block (K=4 leaves 11 of 16 rows idle).
  On a 153-token chat prompt at 262k q8_0 KV, 64 greedy tokens: K=4 **55.6 tok/s** in 15 rounds vs
  K=15 **121.3 tok/s** in 7 rounds, identical token IDs (`--profile` run). Without suffix drafts on an
  8,191-token unique prompt: K=4 62.6 vs K=15 61.3 tok/s, identical IDs, prefill unchanged (6.78 s);
  the gain is short/medium-context where draft acceptance is high. K=15 verify buffers are ~15.16 GiB
  of device bytes vs ~14.27 GiB for K=4 (both fit the 16 GiB V100; pick K=4 if headroom is needed).
- `serve/frontend.py` / `serve/server.py` gained `GlimmerOutputParser` for the model's channel
  spelling (` to=self<|message|>reasoning<|eom|> to=user<|message|>answer<|eot|>`), so
  responses split cleanly into `reasoning_content` / `content` (`17*23` → `content: "391"`).
- Tokenizer: `strata-glimmer --export-tokenizer <gguf> <dir>` produces `vocab.json`,
  `merges.txt`, `token_type.json`, `chat_template.jinja` for `serve/server.py`.

## Benchmark results

See [`bench/muse_glimmer/REPORT.md`](../bench/muse_glimmer/REPORT.md) for the exhaustive
trial-and-error, prefill/decode sweeps, KV precision comparisons, V100 env-kernel tuning,
host-RAM KV offload measurements, and the final recommended configuration.

## Prefill acceleration, quality & tool-calling validation (V100)

Baseline on the native engine (262k context, q8_0 global KV, DFlash-2 K=4): the solo planner
picked `chunk=256` (its 2.5 GiB headroom rule rejected larger chunks), and a 2,481-token
prompt prefilled at **389.8 tok/s** — ~3x slower than the llama.cpp path. An `nsys` profile of
a 2048-token prefill chunk showed that cuBLAS FP16 tensor-core GEMMs
(`volta_s884gemm_fp16_256x128/128x256`) account for ~78% of GPU kernel time across 3,174
GEMM calls, tile dequantization (`tiles70::k_dequant`) ~11%, and prefill attention ~4%.

Changes:

1. **Planner chunk scaling** (`src/glimmer/glimmer_planner.hpp`): added 512 to the solo
   prefill candidates and replaced the conservative 2.5/6/10 GiB headroom gates with small
   safety cushions (512 MiB for 1024, 1 GiB for 2048, 4 GiB for 4096); the exact
   `cand_need <= total_usable_vram` check still guards allocation. At 262k q8_0 KV + DFlash
   draft on the 16 GB V100 the planner now selects `chunk=2048` automatically (~15.2 GiB).
2. **Volta tile-dequant pool** (`src/glimmer/glimmer_engine.cu`): the pool auto-expands from
   32 MiB to 64 MiB (free VRAM >= 512 MiB) or 128 MiB (>= 1 GiB), overridable with
   `GLIMMER_TILE_POOL_MIB`; pre-SM80 prefill uses the dynamic panel size and rounds tile rows
   down to a multiple of 256 (cuBLAS tensor-core granularity) instead of 64.
3. **Vectorized FP16 tile stores** (`src/glimmer/nc_kquant_kernels.cu`): IQ3_S / IQ3_XXS
   dequantization packs eight values into one aligned 16-byte `uint4` store (`kq_store8_signed`)
   and marks grid loads `__ldg`. Values are bit-identical; `glimmer_unit_tests` (22/22 on
   sm_70) and `glimmer_protocol_tests` pass.

Prefill results (2,481-token prompt unless noted; 120 s pauses; 262k q8_0 KV + DFlash K=4):

| Config | Prefill tok/s |
| --- | ---: |
| chunk 256 (old auto) | 389.8 |
| chunk 512 | 659.1 |
| chunk 1024 | 892.7 |
| chunk 2048 | 969.5 |
| chunk 2048 + 64 MiB tile pool | 1,158.6 |
| chunk 2048 + 128 MiB tile pool (new auto) | **1,205.5** |
| 4,096-token prompt, new auto | **1,222.5** |

That is a **3.1x prefill speedup**; 64 greedy tokens from the new binary are identical to the
pre-change binary (`PARITY: IDENTICAL`).

Quality and tool-calling fixes found by testing real prompts with a 16k-token budget:

- **Stop handling** (`serve/server.py`): glimmer templates now put `<|eot|>` and
  `<|end_of_text|>` in `stop_ids`, so a finished turn reports `finish_reason: "stop"` (was
  always `"length"`).
- **Muse dialect** (`serve/muse_dialect.py`, ported from upstream Strata): `GlimmerOutputParser`
  now parses `to=self` / `to=user` / `to=NAME` channels and translates ATEM tool calls
  (`<atem:function_calls><atem:invoke name=...><atem:parameter name=...>`) into `tool_call`
  events with parsed arguments for streaming and non-streaming responses.
- **Tool history** (`serve/frontend.py`): `openai_to_messages` / `anthropic_to_messages`
  preserve tool-call ids and resolve `tool_call_id` to the tool name so the template's
  `<tool_output>` turn renders; flat-tool template adaptation, glimmer capability detection
  (`supports_tools`, `supports_tool_calls`) and effort mapping (none -> low) added.
- **Verified**: 6/6 real prompts correct at 16k budget (`17*23=391`, Hamlet author, GCD code,
  4:45 PM, `PONG`, logic answer); `get_weather(city=Paris)` non-stream, stream, and multi-turn
  tool-result flow ("The weather in Paris is 20°C and sunny."); existing serve tests plus new
  `serve/test_glimmer_dialect.py` pass.
