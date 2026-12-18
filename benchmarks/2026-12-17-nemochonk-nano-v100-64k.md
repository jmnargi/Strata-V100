# Mistral 5 Nano (NemoChonk 95B-A7B) on one Tesla V100: 64K benchmark

Measured 2026-12-17 on the V100 fork machine (Gen3 x16 slot after the PCIe slot fix).
Model: [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
at revision `734979ee6f2e51b194a223139ce58b00f7a6dde2` (95.2B total, 6.7B active,
native context 1,048,576 tokens). The official checkpoint is 63,283,851,710 bytes
(about 63.3 GB on disk). It has MXFP4 routed experts and FP8 E4M3 block-32 dense
weights.

Two V100 paths were validated on this branch:

1. **Native Strata NemoChonk engine (`src/nemochonk` → `strata-nemochonk`)**:
   ported native architecture implementation with `sm_70` Volta support, SAFETENSORS +
   GGUF loaders, MXFP4/S_K/K-quant kernels, AVX2 cold-expert CPU pool, VRAM expert LRU,
   1-8 GPU / 2-GPU pipeline / Peer-Direct support, MTP, and an OpenAI-compatible
   HTTP/SSE server. `nc_unit_test` passes all checks; `17*23` chat returns `391`.
   Its 8K single-V100 benchmark is **161.74 tok/s prefill** and **37.22 tok/s decode**
   (Base, `--chunk 256 --promote 3 --overlap 1`, VRAM hit 68.9%). MTP was slower on a
   single 16 GB card (34.6 tok/s decode in the bench run) because fewer experts fit in
   VRAM and speculative verification multiplies CPU expert misses.
2. **llama.cpp V100 backend (`tools/nemochonk.py`, pinned `80ca635e`)**:
   the official checkpoint is converted to GGUF with Q8_0 dense weights and lossless
   MXFP4 routed experts, and llama.cpp's MoE cache streams active experts over Gen3 x16
   into a 2 GiB VRAM cache. This is the fastest measured single-V100 runtime for long
   prompts and is the source of the full 64K ladder below.

## Machine and settings

| Item | Measured / used |
| --- | --- |
| GPU | 1 × Tesla V100-PCIE-16GB, driver 560.76, CUDA 12.6, **250 W power limit**, 16,384 MiB VRAM; PCIe **Gen3 x16** (slot maximum Gen3 x16) |
| Host | AMD Ryzen 5 3600 (6C/12T, AVX2), 128 GiB RAM (4 × 32 GiB DDR4-3200), Windows 11 Home |
| Model | `nemochonk-nano-95b-a7b-q8_0.gguf` (Q8_0 dense + native MXFP4 routed experts, 53,382,819,008 bytes) plus `mtp-...gguf` (3,530,486,528 bytes) |
| Backend | llama.cpp `80ca635e13fe0baadbb82861e5937b0400ce7ba2` (NemoChonk arch + MoE cache), MSVC 19.44, `CMAKE_CUDA_ARCHITECTURES=70`, `GGML_CUDA=ON` |
| Context | 65,536 tokens native (`--ctx-size 65536`, no YaRN / no context scaling) |
| Profile | `-ngl 99 --cpu-moe --load-mode none -t 6 -tb 6 -b 12288 -ub 12288 --moe-cache-mib 2048 -fa auto -ctk f16 -ctv f16` |
| Method | `tools/nemochonk.py bench`: exact prompt sizes via `/v1/chat/completions/input_tokens`, unique-prefix cold requests, 64 greedy output tokens (`ignore_eos`), `reasoning_effort=low`, one repeat per target, from llama.cpp `timings` |

The earlier measurements in this session used a Gen3 x4 link; after moving the card
to the Gen3 x16 slot the prefill ladder roughly doubled. Every row below is from the
post-reboot x16 slot. `nvidia-smi` reports a 250 W enforced limit; the monitor sampled
a peak of 283.94 W (transient), 84 °C, 100% GPU utilization, and 15,369 MiB peak VRAM.

## Correctness

- llama.cpp: 60,899-token needle-in-a-haystack query at `--ctx-size 65536` returned
  exactly `4815162342` from the middle of the document (prompt prefill 823.9 tok/s,
  35 generated tokens). The full 64K benchmark prompt also completes without truncation
  or OOM at 65,215 prompt tokens + 64 output tokens.
- Native engine (`src/nemochonk`, built for `sm_70`): `nc_unit_test.exe` reports
  **ALL UNIT TESTS: PASS** (MXFP4 CPU AVX2 vs CUDA, grouped MXFP4, GDP Householder-3,
  DSA top-2048 over 2500 and 65536 tokens, FP8 block-32, S4_K/S3_K/S2_K DP4A,
  parallel MoE routers, Q4_K/Q6_K/Q5_K/Q3_K/Q8_0, fused Q8_1 epilogues, MQA-16
  shared-KV; Peer-Direct signal test skipped with one device). A greedy chat of
  "What is 17*23?" returned 391.
- llama.cpp 8K MTP test (`--spec-type draft-mtp --spec-draft-cpu-moe
  --spec-draft-n-ubatch 256 --moe-cache-mib 1024`): draft acceptance 45.9%, mean
  length 2.33; prefill fell to 678.8 tok/s and decode to 18.3 tok/s, so MTP is
  disabled in the reported Base profile. With `--moe-cache-mib 2048` and the default
  draft batch, the draft context's 5.2 GiB allocation OOMs on 16 GiB VRAM.

## Results: llama.cpp V100 profile (Gen3 x16, Base, no MTP)

| Target (tok) | Prompt tokens | Prefill (tok/s) | Decode (tok/s) | Wall (s) |
|---:|---:|---:|---:|---:|
| 2,048 | 2,047 | 477.24 | 28.10 | 6.565 |
| 4,096 | 4,060 | 745.62 | 27.54 | 7.787 |
| 8,192 | 8,093 | 972.24 | 27.87 | 10.667 |
| 16,384 | 16,325 | 986.61 | 27.94 | 18.934 |
| 32,768 | 32,623 | **1,033.28** | **28.87** | 33.980 |
| 65,280 | 65,215 | 912.13 | 27.73 | 74.221 |

Prefill peaks at 1,033 tok/s at 32K and stays above 900 tok/s at 65K. Decode is
effectively flat across the ladder (27.5-28.9 tok/s), as the KV/index caches and GDP
state fit easily in the remaining VRAM. The 2K/4K rows are lower because each request
has only one small ubatch relative to the `-b 12288 -ub 12288` profile; the
long-context efficiency comes from amortizing expert uploads across many tokens.

## Native engine vs llama.cpp on the same 16 GB V100

| Engine / mode | Prompt (tok) | Prefill (tok/s) | Decode (tok/s) | Notes |
| --- | ---: | ---: | ---: | --- |
| llama.cpp Base, `--moe-cache-mib 2048` | 8,093 | 972.24 | 27.87 | streaming experts over Gen3 x16 |
| llama.cpp MTP draft d=3 | 8,093 | 678.84 | 18.29 | 45.9% accept; draft model prefills prompt too |
| Native `strata-nemochonk` Base | 8,192 | 161.74 | 37.22 | CPU AVX2 cold experts; 101/512 VRAM slots/MoE (19.7%) |
| Native `strata-nemochonk` MTP | 8,192 | 142.44 | 34.56 | 75.0% accept, 2.50 tok/step; fewer VRAM expert slots |

On a single 16 GB V100, llama.cpp's streaming MoE cache wins prefill by about 6x;
the native engine wins decode by about 1.33x thanks to its AVX2 CPU pool and hot
expert LRU overlap. The native engine is the path intended for multi-GPU / Peer-Direct
and larger-VRAM systems, where its cold-expert work moves to the second GPU.

Reproduce the llama.cpp ladder:

```sh
python tools/nemochonk.py fetch
python tools/nemochonk.py build --cuda-arch 70 --jobs 6
python tools/nemochonk.py convert --model K:/AIModels/NemoChonk-Nano-95B-A7B-Preview \
  --out K:/AIModels/NemoChonk-GGUF
python tools/nemochonk.py serve \
  --model K:/AIModels/NemoChonk-GGUF/nemochonk-nano-95b-a7b-q8_0.gguf \
  --ctx-size 65536 --port 8080
python tools/nemochonk.py bench --base http://127.0.0.1:8080 \
  --targets 2048,4096,8192,16384,32768,65280 --max-tokens 64 \
  --reasoning-effort low --monitor \
  --out bench/results/2026-12-17-nemochonk-v100-x16
```

Raw rows and telemetry are in `bench/results/2026-12-17-nemochonk-v100-x16/`.
See [docs/NEMOCHONK_V100.md](../docs/NEMOCHONK_V100.md) for both engines' build,
serve, MTP and multi-GPU instructions.

## Limits

- Single-V100 measurements; native 2-GPU pipeline and Peer-Direct paths compile and are
  supported by the CLI but were not measured here because only one GPU is installed.
- The full 64K ladder is on the llama.cpp backend; the native engine was measured at 8K
  plus correctness checks. Its single-card prefill is CPU-bound with only ~20% of
  experts resident in 16 GB VRAM.
- MTP is slower than Base on a single 16 GB V100 for both engines; it remains available
  for larger VRAM configurations.
- Vision / multimodal inputs are not covered.
