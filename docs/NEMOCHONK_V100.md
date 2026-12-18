# Mistral 5 Nano (NemoChonk 95B-A7B) on a Tesla V100

Mistral 5 Nano Preview (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) is a 95.2B-total,
6.7B-active MXFP4 mixture-of-experts model with a hybrid GDP linear-attention and DSA
sparse-MQA trunk, three-stream wide residuals, a 3-token MTP head and a Pixtral vision
encoder. The official Mistral runtime targets Hopper and Blackwell and uses CUDA FP8/FP4
kernels that do not run on Volta.

This branch adds two Volta-capable paths:

1. **Native Strata NemoChonk engine (`src/nemochonk` → `strata-nemochonk`)**. The
   complete architecture implementation from the native Strata NemoChonk branch is
   vendored as a standalone target. It loads safetensors checkpoints and GGUF directly
   (BF16/F16/F32, FP8 block-32, MXFP4, Strata S_K, Q4_K/Q5_K/Q6_K/Q3_K/Q8_0), runs the
   dense trunk and hot experts on CUDA with an AVX2 cold-expert CPU pool, and supports
   1-8 GPUs, 2-GPU layer-split pipelines, asymmetric Peer-Direct experts, MTP, and an
   OpenAI-compatible HTTP/SSE server. This branch adds the Volta build (`sm_70`) and
   its FP16 Tensor Core fallback path.
2. **Pinned llama.cpp V100 backend (`tools/nemochonk.py`)**. A reproducible wrapper
   around llama.cpp commit `80ca635e` (NemoChonk arch support and the MoE expert cache)
   converts the official checkpoint to GGUF, builds for `sm_70`, and serves/benchmarks
   with the x16 V100 profile. This is the fastest measured single-card path on this
   machine for long prompts and is what produced the 64K benchmark ladder.

## Architecture and the V100 plan

From the checkpoint (`params.json` and `consolidated.safetensors.index.json`):

| Item | Value |
| --- | --- |
| Trunk / total layers | 40 blocks + 1 MTP block (72 source layer symbols) |
| Hidden size | 3,072 |
| Mixers | 32 GDP linear-attention layers + 8 DSA sparse-MQA layers (top-k 2,048) |
| KV heads / head size (DSA) | 1 / 256 (16 query heads) |
| Indexer | 4 heads x 128 dim, FP8 |
| Routed experts | 512 per MoE block, top-10, plus 1 shared expert |
| Expert latent size / expert hidden | 768 / 4,096 |
| Active parameters | 6.7B (95.2B total) |
| Context | 1,048,576 tokens (native; no YaRN config in `params.json`) |
| Precision | MXFP4 routed experts; FP8 E4M3 block-32 dense weights in the checkpoint |
| MTP | 1 block, 3 draft depths, separate `mtp-*.gguf` |

The checkpoint is about 63.3 GB on disk (59.9 GB text + 3.3 GB vision). A single
16 GB V100 cannot hold it, but the host has 128 GiB RAM. Both profiles keep the
routed MXFP4 experts in host RAM and the dense trunk, KV/index caches, GDP recurrent
state and compute buffers in VRAM. The benchmark runs at the model's native
65,536-token context with no context scaling.

Volta notes:

- `sm_70` has no native BF16 arithmetic or `mma.sync`; the native engine compiles the
  same kernels for `sm_70` and automatically uses the FP16 Tensor Core cuBLAS fallback
  (`has_bf16_tc == false`) for dense projections, and all MXFP4 CPU/GPU kernels compile
  and pass the unit tests.
- PCIe bandwidth matters: the tests below were run with the card in a **Gen3 x16**
  slot. The earlier Gen3 x4 slot gave roughly half the long-prompt prefill throughput.
- On one 16 GB card the native engine's prefill is CPU-bound on cold ranked experts
  (161.7 tok/s prefill at 8K); llama.cpp's MoE cache streams active experts over Gen3
  x16 to the GPU and reaches about 1,000 tok/s prefill. Decode is fast on the native
  engine (37.2 tok/s at 8K) because its AVX2 CPU pool and VRAM LRU cache overlap.

## Requirements

- One or more NVIDIA V100 (sm_70) cards; CUDA 12.x toolkit (12.6 tested here).
- 128 GiB RAM recommended for the 63 GB checkpoint plus the converted GGUF
  (host-resident routed experts).
- CMake >= 3.24, Ninja, MSVC 2022 on Windows (or GCC/Clang on Linux).
- Python 3.10-3.14 with `torch`, `numpy`, `safetensors`, `transformers`,
  `mistral-common[image] >= 2.0.0rc1` for llama.cpp conversion.

## Native Strata engine

Build the standalone target from the repository root:

```sh
cmake -S src/nemochonk -B build-nemochonk -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build-nemochonk -j 6
./build-nemochonk/nc_unit_test
```

Run a chat or benchmark directly against the GGUF:

```sh
./build-nemochonk/strata-nemochonk \
  --model K:/AIModels/NemoChonk-GGUF/nemochonk-nano-95b-a7b-q8_0.gguf \
  --gpus 1 --ctx 65536 --chunk 256 --promote 3 --overlap 1 \
  --chat "What is 17*23? Answer with just the number." --gen 64

./build-nemochonk/strata-nemochonk \
  --model K:/AIModels/NemoChonk-GGUF/nemochonk-nano-95b-a7b-q8_0.gguf \
  --gpus 1 --ctx 65536 --bench --pp 8192 --tg 64 --repeats 1
```

It also serves safetensors checkpoints (including MTP, `--mtp 1` or `--mtp-dir DIR`)
and the OpenAI-compatible HTTP/SSE API with `--port 8080`. Multi-GPU flags are
`--gpus N` / `--gpu-ids 0,1`, `--split B` for a 2-GPU layer pipeline, and
`--gpus 1 --peer-device 1 --peer-direct 1` for the asymmetric Peer-Direct topology
(P2P is required for Peer-Direct; the 2-GPU paths were validated upstream on RTX 3090s,
not on this single-V100 host).

## llama.cpp V100 backend

```sh
# 1. Fetch the pinned llama.cpp source separately from Strata's ggml snapshot.
python tools/nemochonk.py fetch

# 2. Build llama-server, llama-cli and llama-bench for Volta.
python tools/nemochonk.py build --cuda-arch 70 --jobs 6

# 3. Official checkpoint (about 63 GB).
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir K:/AIModels/NemoChonk-Nano-95B-A7B-Preview

# 4. Convert to GGUF (trunk + MTP head).
python tools/nemochonk.py convert \
  --model K:/AIModels/NemoChonk-Nano-95B-A7B-Preview \
  --out K:/AIModels/NemoChonk-GGUF
```

`convert` runs llama.cpp's converter twice with `--mistral-format --outtype q8_0
--fp8-as-q8`: FP8 dense weights are dequantized with their supplied FP32 block scales
and stored as Q8_0, while routed experts are packed losslessly into GGML native MXFP4.
The second (`--mtp`) pass writes the separate 1-block MTP GGUF.

If running in a fresh virtual environment on Windows:

```powershell
python -m venv .venv-nemochonk
.venv-nemochonk\Scripts\python -m pip install -r third_party\llama.cpp-nemochonk\requirements\requirements-convert_hf_to_gguf.txt "mistral-common[image]>=2.0.0rc1"
.venv-nemochonk\Scripts\python tools\nemochonk.py convert --model ... --out ...
```

Serve the 16 GB V100 profile:

```sh
python tools/nemochonk.py serve \
  --model K:/AIModels/NemoChonk-GGUF/nemochonk-nano-95b-a7b-q8_0.gguf \
  --ctx-size 65536 --port 8080
```

The default profile for a 16 GB V100 is:

- `-ngl 99 --cpu-moe --load-mode none`, `--fit off`: every layer is on the V100 except
  the routed MXFP4 expert tensors, which live in host RAM. The dense trunk, attention,
  indexer, GDP recurrent state and KV cache stay on the card.
- `--ctx-size 65536` (native context; up to 1,048,576 is supported by the model).
- `-b 12288 -ub 12288`: largest safe physical batch for a 16 GB V100 at 64K (peak
  15.0 GiB VRAM measured with the expert cache). Larger batches reuse each routed
  expert across more tokens per prompt pass and cut 64K prefill time drastically over
  the llama.cpp default `-b 2048 -ub 512`.
- `--moe-cache-mib 2048`: gives host-resident MXFP4 experts a 2 GiB VRAM staging cache.
  With the Gen3 x16 link the active experts stream fast enough to reach ~1,000 tok/s
  prefill; this is the default in `tools/nemochonk.py serve`.
- `-fa auto`, FP16 K/V caches (`-ctk f16 -ctv f16`). Threads default to the 6 physical
  cores (`-t 6`).
- `--jinja` with the NemoChonk chat template and `--reasoning-effort` passthrough.

MTP speculative decoding was tested on the 16 GB V100 (`--draft mtp-...gguf
--draft-cpu-moe --spec-draft-n-ubatch 256 --moe-cache-mib 1024`, because the draft
context's 5.2 GiB compute buffer otherwise OOMs with the 2 GiB cache). It accepted
45.9% at mean length 2.33, but prefill dropped to 679 tok/s (the draft model also
prefills the prompt) and decode dropped to 18.3 tok/s (less main-model expert cache,
plus CPU draft work). Leave MTP off on a single 16 GB V100; the Base profile is faster.

Multi-GPU options are passed through by the same tool: `--gpus 0,1` sets
`CUDA_VISIBLE_DEVICES`, `--split-mode layer|row|tensor` with `--tensor-split` and
`--main-gpu` maps to llama.cpp multi-device placement, and `--n-cpu-moe` keeps only
some MoE layers on the host while the remaining experts fill multiple cards.

Query it through the OpenAI-compatible endpoint:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk","messages":[{"role":"user","content":"What is 9+8? Answer with just the number."}],"reasoning_effort":"low","temperature":0,"max_tokens":192}'
```

Vision is not covered by this text path; the Pixtral vision encoder is not loaded by
the V100 text profiles.

## Benchmark

With the llama.cpp server running:

```sh
python tools/nemochonk.py bench \
  --base http://127.0.0.1:8080 \
  --targets 2048,4096,8192,16384,32768,65280 \
  --max-tokens 64 --reasoning-effort low --monitor \
  --out bench/results/2026-12-17-nemochonk-v100-x16
```

The harness asks the server for exact templated prompt token counts with
`/v1/chat/completions/input_tokens`, builds a unique-prefix cold prompt for each target,
and records llama.cpp's `timings` fields (`prompt_per_second`, `prompt_ms`,
`predicted_per_second`, `predicted_ms`) plus usage and GPU telemetry. Prompt sizes are
capped to fit the 65,536-token window with 64 output tokens reserved.

Measured 2026-12-17 on one V100-PCIE-16GB (Gen3 x16): prefill peaks at **1,033 tok/s**
(32K prompt) and sustains **912 tok/s** at 65,215 prompt tokens; decode is **27.5-28.9
tok/s** across the ladder. The full table and correctness notes are in
[benchmarks/2026-12-17-nemochonk-nano-v100-64k.md](../benchmarks/2026-12-17-nemochonk-nano-v100-64k.md).

## Limits

- Single-card benchmarks; multi-GPU placement flags are implemented/passed through but
  were not measured here because only one V100 is installed.
- The native engine's 64K benchmark path on a single 16 GB V100 is CPU-bound for cold
  experts (161.7 tok/s at 8K); the full 64K ladder was measured with the llama.cpp MoE
  cache backend. The native engine's V100 build was verified with `nc_unit_test`
  (all checks pass) and a coherent greedy chat response (`391` for 17*23).
- MTP on a single 16 GB V100 is slower than Base; it remains available for larger-VRAM
  or multi-GPU setups.
- Vision / multimodal input is not covered.
