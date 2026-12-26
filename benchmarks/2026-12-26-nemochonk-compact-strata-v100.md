# Mistral 5 Nano (NemoChonk 95B-A7B) `.strata` Compact on one Tesla V100

Measured 2026-12-26 on the V100 host. Engine: upstream Strata NemoChonk `ncx` runtime ported to
this fork (`src/nemochonk/ncx`, upstream `464a7bde8`, engine 0.1.96) with its measured Volta
profile selected automatically (`ARCH Tesla V100-PCIE-16GB: sm_70 -> class Volta`).

## Machine and settings

| Item | Measured / used |
| --- | --- |
| GPU | 1 x Tesla V100-PCIE-16GB, sm_70, 80 SMs, 15.9 GiB usable VRAM, driver 560.76, CUDA 12.6, 250 W limit |
| PCIe link | **Gen3 x4** (`pcie.link.width.current = 4`); `ncx` measured 2.8 GB/s pinned H2D |
| Host | AMD Ryzen 5 3600 (6C/12T, AVX2, no AVX-512), 128 GiB RAM, Windows 11 |
| Pack | `NemoChonk-Nano-95B-A7B-Compact.strata`, 38,153,666,560 bytes (35.53 GiB), SHA-256 `27d47907...60812` |
| Source | `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` @ `d3b31049` |
| Profile | default Volta: `Tmax 1024`, FP16-TC trunk (`S8_K`/`S4_K`/`S3_K`), grouped FP16 prefill experts, int8 dp4a experts, 6 CPU AVX2 threads, pool mode |
| Context | 65,536 tokens (`--ctx 65536`, `kv=bf16`, fixed KV: CUDA VMM elastic KV unavailable on this host) |

## Memory

| Resource | Measured |
| --- | --- |
| Load + seed | 17.7 s section-1 load + 14.5 s hot-expert seed (~33 s to READY) |
| VRAM | 14.75 GiB used of 15.86 GiB budget: trunk 4.33 + expert pool 8.19 (3,447 exact-size hot slots + 128 scratch) + state 0.10 |
| Host RAM | 22.00 GiB pinned + 8.72 GiB pageable = **30.72 GiB** routed experts |
| Plan output | `{"context_gib":0.780,"trunk_gib":4.330,"state_gib":0.026,"kv_max_gib":0.625,"kv_elastic":true,"scratch_gib":0.726,"experts_gib":9.763,"expert_mode":"pool","pool_slots":3136,"planned_start_vram_gib":15.625,"budget_gib":16.00}` |

The pack is 35.53 GiB on disk; resident RAM stays around 31 GiB, well inside the 70 GB target.

## Prefill / decode ladder (`ncx bench`, no DMTP5)

Prompt = flattened tokenized corpus, cold request per size; decode = 64 greedy tokens from a
1,024-token prompt; `--ctx 65536 --gen 64`.

| Target tokens | Prefill (tok/s) | Prefill time |
| ---: | ---: | ---: |
| 2,048 | 202.4 | 10.12 s |
| 8,192 | 553.1 | 14.81 s |
| 16,384 | 771.2 | 21.25 s |
| 32,768 | **912.1** | 35.92 s |
| 65,280 | 877.6 | 74.38 s |

Decode (plain greedy, 64 tokens): **24.46 tok/s** (2.62 s), expert hit rate **73.9%**,
3.59 GiB of expert slabs fetched over PCIe during those 64 tokens. No SSD reads; expert pool
is VRAM + host RAM only.

Prefill at 65K completes without OOM or truncation (`max_ctx=65536`, `tmax=1024`). Expert
uploads are amortized across 4096-token super-chunks; the last 65,280-token row uploads
53.7 GiB of expert slabs during prefill at 0.79 GB/s average (PCIe x4 bound). The 2K row is
lower because only two 1024-token chunks run and each pays the slot borrow/restore.

Raw JSON: `bench/results/2026-12-26-nemochonk-compact-v100/bench.json`.

## DMTP5 speculative decode (`ncx spec2`, `--gen 128`)

`--dmtp5 NemoChonk-Nano-95B-A7B-DMTP5.strata` loads 0.354 GiB (64/512 draft experts, INT8 KV
ring W=8192, zero-history GDP commit). Three chat prompts (`arith` 35 tokens, `lru` 128,
`refactor` 128):

| Mode | Plain (tok/s) | Spec (tok/s) | Speedup | Identical to plain greedy |
| --- | ---: | ---: | ---: | --- |
| Default (concurrent CPU miss compute ON) | 28.3 | **34.1** | x1.21 | 1 of 3 (arith; lru/refactor diverge after 97/63 tokens) |
| `NCX_SPEC_CPU=0` (GPU-only verify) | 19.5 | 21.5 | x1.10 | **3 of 3** |

The short arithmetic reply is the best case: 17.8 -> 39.7 tok/s (x2.24) with identical output.
On the two longer replies tau is 1.30-1.40 and verification dominates (`verify 63.9 ms/cycle`,
`draft 0.75 ms/cycle`), so the gain is small. With the default CPU overlap, speculative
verification can accept a different branch than plain greedy on this host; use
`NCX_SPEC_CPU=0` when bit-identical greedy output is required. Raw lines:
`bench/results/2026-12-26-nemochonk-compact-v100/spec2-{cpu-overlap,gpuonly}.txt`.

## Correctness

- `nc_unit_test.exe` (sm_70 build): **ALL UNIT TESTS: PASS** on the V100; sm_80+ tensor-core
  suites skip on Volta as expected, FP16-TC, MXFP4, GDP Householder-3, DSA top-k, K-quants,
  MTP sampling and serving tests pass.
- `ncx s5check`: **PASS** (S2_E8P, S3_K, S6_K, S8_K, MXFP4 golden vectors match).
- Chat, greedy 64 tokens, prompt `<s>[MODEL_SETTINGS]{"reasoning_effort":"low"}[/MODEL_SETTINGS][INST]What is 17*23? Answer with just the number.[/INST]`:
  `[THINK]I need to respond with just the number. 17*23 = 391 ...[/THINK]391</s>` - same with
  and without `--dmtp5`.
- `strata-nemochonk` GGUF engine on the existing `nemochonk-nano-95b-a7b-q8_0.gguf`
  (53.4 GB, llama.cpp conversion): loads in 132 s, answers `391`, decode 19.67 tok/s, dense
  4.63 GiB + experts 10.20 GiB VRAM (22.9% of 14,336 slots), 44.62 GiB experts in RAM.

## Reproduce

```sh
python tools/nemochonk.py build-native --cuda-arch 70 --jobs 6
python tools/nemochonk.py fetch-pack --build compact --rate 20
M=K:/AIModels/NemoChonk-Strata
build-nemochonk/ncx.exe s5check --model $M/NemoChonk-Nano-95B-A7B-Compact.strata
build-nemochonk/ncx.exe bench --model $M/NemoChonk-Nano-95B-A7B-Compact.strata \
  --prompts bench_prompts.json --ids 2048,8192,16384,32768,65280 --gen 64 --ctx 65536
build-nemochonk/ncx.exe spec2 --model $M/NemoChonk-Nano-95B-A7B-Compact.strata \
  --dmtp5 $M/NemoChonk-Nano-95B-A7B-DMTP5.strata --prompts chat_prompts.json --gen 128 --ctx 8192
```

`bench_prompts.json` / `chat_prompts.json` are `[{"id": "...", "ids": [...]}]` tokenized with
the pack's `tokenizer/tokenizer.json` (Tekken v15). See [docs/NEMOCHONK_V100.md](../docs/NEMOCHONK_V100.md)
for the full setup, engine notes and limits.
