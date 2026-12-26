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

Source: `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` at revision
`d3b310494081437ae27c6617e733d733ce43a098` (SHA-256 pinned in `tools/nemochonk.py`).

```sh
python tools/nemochonk.py fetch-pack --build compact --rate 20
# -> K:/AIModels/NemoChonk-Strata/{Compact,DMTP5,Vision}.strata + tokenizer/
```

`--rate` is a download cap in MB/s (0 = unlimited); downloads resume from a partial file and
verify SHA-256.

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

## Results

Measured 2026-12-26 on this host: Tesla V100-PCIE-16GB (sm_70, 80 SMs, 15.9 GiB usable
VRAM, driver 560.76, CUDA 12.6, 250 W limit), AMD Ryzen 5 3600 (6C/12T, AVX2, no AVX-512),
128 GiB RAM. The card's slot currently trains at **PCIe Gen3 x4** (2.8 GB/s pinned H2D
measured by `ncx`); the earlier Gen3 x16 slot is not in use today.

Model: `NemoChonk-Nano-95B-A7B-Compact.strata` (35.53 GiB, SHA-256 verified) at `--ctx 65536`,
default Volta profile (`Tmax 1024`, int8 dp4a experts, FP16-TC trunk, CPU miss pool 6 threads).

| Item | Measured |
| --- | --- |
| Load + hot-expert seed | 17.7 s + 14.5 s |
| VRAM | 14.75 GiB of 15.86 GiB budget (trunk 4.33 + expert pool 8.19 = 3447 hot slots + 128 scratch + state) |
| Host RAM | 22.00 GiB pinned + 8.72 GiB pageable = **30.72 GiB** experts (under the 70 GB budget) |

Prefill (no DMTP5, `ncx bench`, cold request per size; Tmax 1024, pool borrows hot slots):

| Prompt tokens | Prefill (tok/s) | Time |
| ---: | ---: | ---: |
| 2,048 | 202.4 | 10.12 s |
| 8,192 | 553.1 | 14.81 s |
| 16,384 | 771.2 | 21.25 s |
| 32,768 | **912.1** | 35.92 s |
| 65,280 | 877.6 | 74.38 s |

Plain greedy decode (bench, 64 tokens): **24.46 tok/s** (2.62 s, expert hit rate 73.9%,
3.59 GiB expert slabs fetched over PCIe during decode).

DMTP5 speculative decode (`ncx spec2 --gen 128`, `--dmtp5 DMTP5.strata`, 0.354 GiB loaded):

| Mode | Plain | Spec | Speedup | Identical to plain greedy |
| --- | ---: | ---: | ---: | --- |
| Default (concurrent CPU miss compute) | 28.3 tok/s | **34.1 tok/s** | x1.21 | 1 of 3 prompts |
| `NCX_SPEC_CPU=0` | 19.5 tok/s | 21.5 tok/s | x1.10 | 3 of 3 prompts |

The short `17*23` reply hits 39.7 tok/s (x2.24) with identical output; longer 128-token
coding replies gain 2-3% at tau 1.30-1.40. Use `NCX_SPEC_CPU=0` when bit-identical greedy
output is required.

Correctness on the V100:
- `17*23` chat (`<s>[MODEL_SETTINGS]{"reasoning_effort":"low"}[/MODEL_SETTINGS][INST]What is
  17*23? Answer with just the number.[/INST]`, greedy 64): `[THINK]...[/THINK]391` - same
  answer with and without `--dmtp5`.
- `nc_unit_test.exe`: ALL UNIT TESTS PASS (sm_70).
- `ncx s5check`: PASS (S2_E8P / S3_K / S6_K / S8_K / MXFP4 sections match the embedded golden).
- GGUF path: `strata-nemochonk --model K:/AIModels/NemoChonk-GGUF/nemochonk-nano-95b-a7b-q8_0.gguf`
  loads in 132 s, answers `17*23` -> `391`, decode 19.67 tok/s, 22.9% VRAM expert residency.

Raw JSON: `bench/results/2026-12-26-nemochonk-compact-v100/bench.json`. Full report:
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
  (one V100 installed). The current PCIe link reports Gen3 x4, not x16; expert streaming
  bandwidth depends on the slot.
- Vision (`--vision Vision.strata`) is loaded by `ncx` but was not exercised; text path only.
- GSQ-RCO IQ GGUF quantizations are supported by the ported `ncx` code and unit-tested at the
  codec level; only the `.strata` Compact pack was measured end to end here.
