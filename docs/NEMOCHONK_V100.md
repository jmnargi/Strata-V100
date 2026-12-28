# Mistral 5 Nano (NemoChonk 95B-A7B) on a Tesla V100

Mistral 5 Nano Preview (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) is a 95.2B-total,
6.7B-active MXFP4 mixture-of-experts model with a hybrid GDP linear-attention and DSA
sparse-MQA trunk, three-stream wide residuals, a 3-token MTP/DMTP-5 drafter and a Pixtral
vision encoder. The official Mistral runtime targets Hopper and Blackwell.

This branch ports the upstream Strata NemoChonk engine (`upstream/main` at `464a7bde8`,
engine 0.1.96) to the V100 fork and defaults the standalone build to Volta `sm_70`:

1. **`ncx` - native `.strata v3.1` / GSQ-RCO pack runtime** (`src/nemochonk/ncx`). This is the
   current upstream runtime for NemoChonk Nano. It loads the Strata `.strata` packs
   (`Compact` / `Ultra`), the `DMTP5` drafter shard and the `Vision` shard, and the official
   ISTA-DASLab GSQ-RCO GGUF quantizations (IQ2/IQ3/IQ4/IQ1_S). `ncx_arch.hpp` carries a measured
   Volta profile: FP16 Tensor-Core trunk (`S8_K`/`S4_K`/`S3_K`), FP16 WMMA grouped routed-expert
   prefill, `__dp4a` single-token trunk GEMV, int8 decode experts, a host-RAM expert pool with
   AVX2/AVX-512 CPU miss kernels, and a 40% pool-coverage CPU-offload threshold.
2. **`strata-nemochonk` - GGUF / safetensors engine** (`src/nemochonk/nc_*`), updated to the
   same upstream revision (19 GGUF quant formats incl. IQ1_S/IQ2/IQ3/IQ4, `--port` HTTP+SSE
   server, `--serve` line protocol, FP16-TC fallback on `sm_70`).
3. **Pinned llama.cpp backend** (`tools/nemochonk.py`), unchanged from the earlier V100 port;
   see the 64K report in [benchmarks/2026-12-17-nemochonk-nano-v100-64k.md](../benchmarks/2026-12-17-nemochonk-nano-v100-64k.md).

The upstream engine already contains Volta (`sm_70`) kernels and tuning tables; this fork's
port commit adds the upstream tree (`src/nemochonk/`, `src/nemochonk/ncx/`, artifact reader,
quant tiers, zstd/stb deps) and sets `70` in the standalone CMake auto-architecture list
(CUDA < 13), plus two no-op compatibility hooks on the fork's older `SuffixDrafter` header.

## Quant choice: `.strata` Compact (35.53 GiB)

| Pack | Bytes | Routed experts | Fits single 16 GB V100 + host RAM |
| --- | ---: | ---: | --- |
| `NemoChonk-Nano-95B-A7B-Compact.strata` | 38,153,666,560 (35.53 GiB) | 30.72 GiB (partly S3/S2) | **Yes** (~31 GiB RAM, well under 70 GB) |
| `NemoChonk-Nano-95B-A7B-Ultra.strata` | 50,699,124,736 (47.22 GiB) | 42.22 GiB (MXFP4) | Yes (~42 GiB RAM), slower on one V100 |
| `NemoChonk-Nano-95B-A7B-DMTP5.strata` | 1,075,544,064 (1.00 GiB) | drafter | optional |
| `NemoChonk-Nano-95B-A7B-Vision.strata` | 1,742,110,720 (1.62 GiB) | vision | optional |
| `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` | 39,965,122,144 (37.22 GiB) | IQ3_S, 33.16 GiB | alternative official GGUF (ncx `--model *.gguf`) |
| `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf` | 31,086,095,968 (28.95 GiB) | IQ2_XS, 25.25 GiB | fastest decode / lowest RAM on this V100 (measured 44.6 tok/s decode, 25.25 GiB pinned) |
| `NemoChonk-Nano-95B-A7B-Compact-S4K-B.strata` | 36,161,000,000 (33.68 GiB) | 30.72 GiB (same as Compact) | **fastest single-pack decode on this V100**: trunk S8_K -> S4_K frees 1.856 GiB VRAM -> 5,027 hot slots (+25%), measured 36.42 tok/s decode (vs 29.90) and 228.7/708.8/942.6/1070.7/1024.2 tok/s prefill |
| `NemoChonk-Nano-95B-A7B-Compact-S4K-A.strata` | 36,664,164,352 (34.15 GiB) | 30.72 GiB | conservative repack: S4_K on GDP + Dense/Shared FFN only, keeps lm_head + DSA at S8_K; frees 1.39 GiB VRAM, better logit fidelity than B (top1 86-91%, KL 0.23-0.25) — **but degraded chat coherence on this host**; use B or original Compact |

Source: `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` at revision
`d3b310494081437ae27c6617e733d733ce43a098` (SHA-256 pinned in `tools/nemochonk.py`).

```sh
python tools/nemochonk.py fetch-pack --build compact --rate 20
# -> K:/AIModels/NemoChonk-Strata/{Compact,DMTP5,Vision}.strata + tokenizer/
python tools/nemochonk.py fetch-pack --build gsq-iq2-xs --out K:/AIModels/NemoChonk-GGUF-GSQ --rate 20
# -> K:/AIModels/NemoChonk-GGUF-GSQ/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf (needs tokenizer too: omit --no-tokenizer)
```

`--rate` is a download cap in MB/s (0 = unlimited); downloads resume from a partial file and
verify SHA-256.

Optional trunk repack (no extra download, ~9 min CPU, needs `torch`, `numpy`, `zstandard`):

```sh
python tools/nemochonk.py repack-trunk --src K:/AIModels/NemoChonk-Strata/NemoChonk-Nano-95B-A7B-Compact.strata \
  --out K:/AIModels/NemoChonk-Strata/NemoChonk-Nano-95B-A7B-Compact-S4K-B.strata \
  --config B --orig-dir K:/AIModels/NemoChonk-Nano-95B-A7B-Preview
# Config B: S8_K -> S4_K on GDP + Dense/Shared FFN + DSA + lm_head (sec1 4.77 -> 2.91 GiB, SNR 20.6 dB on those tensors)
# Config A (less aggressive): S4_K on GDP + Dense/Shared FFN only, keeps lm_head + DSA at S8_K
```

## Build (CUDA 12.6, MSVC 19.44, Volta)

```sh
python tools/nemochonk.py build-native --cuda-arch 70 --jobs 6
# or manually:
cmake -S src/nemochonk -B build-nemochonk -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build-nemochonk --target ncx nc_unit_test strata-nemochonk -j 6
```

Targets built: `build-nemochonk/ncx.exe`, `strata-nemochonk.exe`, `nc_unit_test.exe`.

## Run

```sh
# pack metadata / memory plan / section-5 self-check
build-nemochonk/ncx.exe info --model K:/AIModels/NemoChonk-Strata/NemoChonk-Nano-95B-A7B-Compact.strata
build-nemochonk/ncx.exe plan --model K:/AIModels/NemoChonk-Strata/NemoChonk-Nano-95B-A7B-Compact.strata --ctx 65536
build-nemochonk/ncx.exe s5check --model K:/AIModels/NemoChonk-Strata/NemoChonk-Nano-95B-A7B-Compact.strata

# direct greedy generation from token ids (chat template: <s>[MODEL_SETTINGS]{"reasoning_effort":"low"}[/MODEL_SETTINGS][INST]...[/INST])
build-nemochonk/ncx.exe run --model K:/AIModels/NemoChonk-Strata/NemoChonk-Nano-95B-A7B-Compact.strata \
  --ctx 8192 --ids 1,36,3745,69242,1322,7435,1719,1449,1557,1418,2358,23665,37,3,14603,1460,1032,2098,1042,2362,1063,7639,1724,3827,1327,3824,1046,4 --gen 64

# Strata serve line protocol on stdin/stdout (add --dmtp5 PATH for speculative decoding)
build-nemochonk/ncx.exe serve --model K:/AIModels/NemoChonk-Strata/NemoChonk-Nano-95B-A7B-Compact.strata \
  --dmtp5 K:/AIModels/NemoChonk-Strata/NemoChonk-Nano-95B-A7B-DMTP5.strata --ctx 8192
# stdin:  GEN 64 temperature=0.0 <ids>
# stdout: INFO ... / READY <max_ctx> stop / PP ... / T <id> ... / DONE ...

# prefill/decode bench over a prompts.json ({"id":...,"ids":[...]})
build-nemochonk/ncx.exe bench --model K:/AIModels/NemoChonk-Strata/NemoChonk-Nano-95B-A7B-Compact.strata \
  --prompts bench_prompts.json --ids 2048,8192,32768,65280 --gen 64 --ctx 65536 --out bench.json
```

The older GGUF path (`strata-nemochonk --model <gguf> --chat ...`) still works and was
re-checked against the existing `K:/AIModels/NemoChonk-GGUF/nemochonk-nano-95b-a7b-q8_0.gguf`.

## Verification

- `nc_unit_test.exe` (built sm_70): **ALL UNIT TESTS: PASS** on the Tesla V100-PCIE-16GB
  (CUDA 12.6); the sm_80+ tensor-core suites skip on Volta, the FP16-TC / DP4A / MXFP4 /
  GDP / DSA / MTP suites run.
- `ncx` on the Compact pack: `s5check`, chat (`17*23` -> `391`), 65K prefill ladder, decode
  (plain and DMTP-5) - see Results below.

## V100 fork tuning beyond upstream

The upstream Volta profile was measured on V100-SXM2/PCIE-32GB with a fast link. On this
Gen3 **x4** card (`pcie.link.width.max = 16`, `current = 4`; pinned H2D probe **2.8 GB/s**)
five fork changes in `src/nemochonk/ncx` are worth +16-38%:

1. **Auto-pin all host experts on 64 GB+ Windows hosts** (`ncx_main.cu`: cap 22 -> 34 GiB).
   Pinned 30.72 GiB, pageable 0. Pageable slabs were trimmed/paged under disk load:
   8K-prompt prefill 561 -> 691 tok/s (+23%), short serve decode 20.4-26.5 -> 26.5 tok/s.
2. **Volta 16 GB VRAM reserve** (`ncx_arch.hpp` reserve 0.0625 GiB; `ncx_main.cu` WDDM floor
   for `sm_70` 11-17 GB 1.15 -> 0.125 GiB, `NCX_WDDM_RESERVE_MIB` re-raises it): pool
   3,447 -> 4,031-4,184 hot slots (+17-21%), serve short decode 26.5 -> 29.5-30.0 tok/s.
3. **Q8_0 KV cache default on 16 GB Volta** (`--kv bf16` keeps BF16; attention parity cos
   0.99999): frees ~0.39 GiB at 64K -> more pool slots and faster long-context attention.
4. **Grouped DP4A X16 expert prefill on Volta** (was FP16 WMMA; `NCX_GROUPED_DP4A=0`
   restores): 8K 636 -> 651 tok/s, 65K 959 -> 1,022 tok/s (+6.6%).
5. **Slow-link CPU-expert rule**: the "pool >= 35% coverage -> CPU experts off" shortcut now
   requires host link >= 8 GB/s. On the x4 link IQ2_XS runs 44.6 tok/s with CPU misses on vs
   32.4 tok/s with them off (+38%).
6. **CPU expert threads**: 8 threads help 4K-context decode on Ryzen 5 3600 (21.0 -> 23.0 tok/s)
   but hurt short-prompt decode (29.90 -> 22.13 tok/s over 64 tokens), so 6 threads remains the
   default and `--cpu-experts 8` is an opt-in for long-context chat.

Rejected experiments: promo budget/off, 10/12 CPU threads, `NCX_TMAX` 512/2048, trunk
`NCX_PP_DP4A=1`, `NCX_PP_LM_MAX=65536` super-batch, `NCX_PP_CHUNK=8192`, DMTP5 dcut/depth
variants (details in the report). `NCX_SPEC_CPU=0` remains the bit-identity escape hatch.

## Results (Compact pack, tuned defaults)

Measured 2026-12-26 on this host: Tesla V100-PCIE-16GB (sm_70, 80 SMs, 15.9 GiB usable
VRAM, driver 560.76, CUDA 12.6, 250 W limit), AMD Ryzen 5 3600 (6C/12T, AVX2, no AVX-512),
128 GiB RAM, PCIe Gen3 x4 (2.8 GB/s).

Model: `NemoChonk-Nano-95B-A7B-Compact.strata` (35.53 GiB, SHA-256 verified) at `--ctx 65536`,
defaults: `Tmax 1024`, FP16-TC trunk, grouped DP4A X16 experts, int8 dp4a decode experts,
Q8_0 KV, 6 CPU AVX2 threads, 64 MiB reserve / 128 MiB WDDM floor, auto-pinned 30.72 GiB.

| Item | Upstream defaults | V100 fork tuned |
| --- | ---: | ---: |
| Load + hot-expert seed (cold / cached file) | 17.7 + 14.5 s | 92 s cold (disk indexing) / 18-20 s cached |
| VRAM | 14.75 GiB (pool 3,447 slots) | 15.80 GiB (trunk 4.33 + pool 9.43 = 4,031 slots + 128 scratch) |
| Host RAM | 22.00 pinned + 8.72 pageable | **30.72 GiB pinned + 0 pageable** |
| Prefill 2,048 / 8,192 / 16,384 / 32,768 / 65,280 tok | 202.4 / 553.1 / 771.2 / 912.1 / 877.6 tok/s | **210.6 / 677.1 / 923.2 / 1,070.0 / 1,016.9 tok/s** |
| Decode, 64 greedy tokens | 24.46 tok/s | **29.90 tok/s** (76.4% hit, 3.28 GiB fetched) |
| DMTP5 spec2 (`--gen 128`, 3 prompts) | plain 28.3 / spec 34.1 tok/s (1/3 identical) | plain **33.2** / spec **39.4 tok/s** x1.19 (**3/3 identical**, tau 1.66) |
| Compact-S4K-B repacked pack (33.68 GiB, same 30.72 GiB pinned, 5,027 hot slots) | — | **39.10 tok/s** decode with dynamic 6/8 CPU threads (36.42 static 6; 80.8% hit), prefill 228.8/708.6/939.8/1,063.5/1,024.3 tok/s; trunk SNR 20.6 dB, chat `391` |
| IQ2_XS GGUF (28.95 GiB, 25.25 GiB pinned) | CPU experts off at 43.6% pool coverage: 32.4 tok/s decode | **44.55 tok/s** decode (81.8% hit); 8K 643.1 / 65K 778.5 tok/s prefill; chat `391` |

Dynamic CPU-expert workers: on Volta the pool spawns `hc/2 + 2` AVX2 workers (8 on this
6C/12T host), keeps 6 active during prefill (`pp_begin`, freeing cores for PCIe read-ahead), and
wakes all 8 for `T <= 8` decode/window steps (`forward`). Bit-identical logits to static 6
(top-1 100%, KL 0.00000 over 160 positions); decode +7.4% on the 64-token bench, +5.0% on
natural 4K, +6.6% on short-prompt decode, with prefill unchanged. Override with
`NCX_CPU_THREADS_PREFILL`; `--cpu-experts N` fixes a static count. `NCX_CPU_INT8=1` is a separate
opt-in (~+26% decode, 23% greedy token agreement over 128 tokens) and is not default.

Optional CPU-expert activation quantisation: `NCX_CPU_ACT16=1` enables AVX2 int16-activation
`vpmaddwd` kernels (~1e-5 per-expert rel error, +3.8% 64-token decode, +11% natural 4K decode,
+18% short decode) and supersedes `NCX_CPU_INT8=1` (same speed, ~6e-3 error). Both are opt-in
because greedy 128-token agreement with float is 30/128 (first divergence token 28).
`NCX_CPU_THREADS_DECODE` overrides the decode active-worker count independently of
`NCX_CPU_THREADS_PREFILL`.

Correctness on the V100:
- `17*23` chat (`<s>[MODEL_SETTINGS]{"reasoning_effort":"low"}[/MODEL_SETTINGS][INST]What is
  17*23? Answer with just the number.[/INST]`, greedy): `[THINK]...[/THINK]391` on Compact
  plain, Compact `--dmtp5`, and IQ2_XS.
- `nc_unit_test.exe`: ALL UNIT TESTS PASS (sm_70).
- `ncx s5check`: PASS (S2_E8P / S3_K / S6_K / S8_K / MXFP4 match the embedded golden).
- `ncx spec2` final: identical to plain greedy on 3/3 prompts.
- GGUF path: `strata-nemochonk --model K:/AIModels/NemoChonk-GGUF/nemochonk-nano-95b-a7b-q8_0.gguf`
  loads in 132 s, answers `17*23` -> `391`, decode 19.67 tok/s, 22.9% VRAM expert residency.

Raw JSON: `bench/results/2026-12-26-nemochonk-compact-v100/bench.json` (tuned),
`bench-upstream-defaults.json` (before), `exp_*.json`, `iq2xs_*.json`. Full report:
[benchmarks/2026-12-26-nemochonk-compact-strata-v100.md](../benchmarks/2026-12-26-nemochonk-compact-strata-v100.md).

## llama.cpp V100 backend (legacy 64K benchmark)

The pinned llama.cpp path (`tools/nemochonk.py fetch|build|convert|serve|bench`,
`80ca635e13fe0baadbb82861e5937b0400ce7ba2`) remains the fastest measured single-V100
runtime for long prompts on the Q8_0 GGUF (MXFP4 experts + 2 GiB VRAM MoE cache): prefill
peaks at **1,033 tok/s** (32K) and sustains **912 tok/s** at 65,215 prompt tokens; decode is
27.5-28.9 tok/s. Full table and commands:
[benchmarks/2026-12-17-nemochonk-nano-v100-64k.md](../benchmarks/2026-12-17-nemochonk-nano-v100-64k.md).

## Basalt / Lapilli check

- **Basalt** (`jesdga95/basalt`) is a Blackwell (`sm_120`) engine; its `m5n` (Mistral 5 Nano)
  branch relies on Blackwell MXFP8/W4A8 tensor cores and CUDA 13 (runs on sm_120/121). Its
  `mistral5` kernels (`mx_fp8` expert GEMM, 16K prompt chunk cuBLAS) do not compile for
  `sm_70`; nothing was ported from it. The V100-relevant ideas in `docs/NVIDIA_V100.md`
  (expert-slot ranking, decode prefetch) are for the other engines in this fork.
- **Lapilli** (`Csavoldi/lapilli-inkling-old`) is an `sm_70` port of Basalt v0.5.5 for
  **Inkling 2 Mini**, not NemoChonk. No NemoChonk code exists there.
- Upstream Strata itself ships the V100 NemoChonk support (`ncx_arch.hpp` Volta profile,
  measured on V100-SXM2-16GB and V100-PCIE-32GB); this port brings that code into the fork.

## Limits

- Single-card measurements. Two-GPU / Peer-Direct paths compile but were not measured here
  (one V100 installed). The card's link negotiates **Gen3 x4** although the device supports
  x16 (`pcie.link.width.max = 16`); reseating to an x16 slot is the biggest hardware lever
  (the earlier x16 llama.cpp report was ~2x faster on prefill). All numbers here are on x4.
- Vision (`--vision Vision.strata`) is loaded by `ncx` but was not exercised; text path only.
- GSQ-RCO GGUFs are supported by the ported `ncx`; IQ2_XS was measured end to end here
  (decode/correctness/prefill), the other sizes only unit-tested at the codec level.
- The spec2 bit-identical result (3/3) holds on the tuned defaults; with different pool/CPU
  configurations use `NCX_SPEC_CPU=0` to force GPU-only verification if exact parity matters.
