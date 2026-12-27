# Mistral 5 Nano (NemoChonk 95B-A7B) on one Tesla V100: V100 fork tuning report

Measured 2026-12-26 on the V100 host. Engine: upstream Strata NemoChonk `ncx` runtime
(`src/nemochonk/ncx`, upstream `464a7bde8`, engine 0.1.96) **plus the V100 fork tuning in this
PR** (pinned host RAM, Volta 16 GB VRAM reserve, default Q8_0 KV, grouped DP4A prefill, slow-link
CPU-expert rule).

## Machine, pack and PCIe link

| Item | Measured / used |
| --- | --- |
| GPU | 1 x Tesla V100-PCIE-16GB, sm_70, 80 SMs, 15.9 GiB usable VRAM, driver 560.76, CUDA 12.6, 250 W limit |
| PCIe | **Gen3 x4** (`pcie.link.width.max = 16`, `current = 4`); pinned H2D probe = **2.8 GB/s**. The earlier 64K llama.cpp report ran with the card at Gen3 x16. Reseating to the x16 slot is the single biggest hardware lever (roughly 4x expert-streaming bandwidth). |
| Host | AMD Ryzen 5 3600 (6C/12T, AVX2, no AVX-512), 128 GiB RAM, Windows 11 |
| Primary pack | `NemoChonk-Nano-95B-A7B-Compact.strata`, 38,153,666,560 B (35.53 GiB), SHA-256 `27d47907...60812` |
| Alternate quant | `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf`, 31,086,095,968 B (28.95 GiB), SHA-256 `4ad38de3...5997a` |
| Context | 65,536 tokens (`--ctx 65536`) |
| Profile | Volta table + V100 fork defaults: `Tmax 1024`, FP16-TC trunk, grouped DP4A X16 expert prefill, int8 dp4a decode experts, 6 CPU AVX2 threads, Q8_0 KV cache (16 GB default), 64 MiB plan reserve / 128 MiB WDDM floor, auto-pinned 30.72 GiB host experts |

## Fork tuning beyond upstream (measured, same card)

Baseline column = upstream Volta table + upstream auto policies (`bench-upstream-defaults.json`).
Tuned column = this PR's defaults, no extra flags.

| Knob / change | Evidence | Verdict |
| --- | --- | --- |
| **Auto pin all host experts on 64 GB+ Windows** (was 22 GiB pinned + 8.7 GiB pageable) | Pinned 30.72 GiB, pageable 0. Serve 8K prompt prefill 561 -> 691 tok/s (+23%), short decode 20.4-26.5 -> 26.5 tok/s stable (pageable slabs were trimmed/paged under disk load) | **kept** |
| **Volta 16 GB VRAM reserve**: WDDM floor 1.15 -> 0.125 GiB, plan reserve 0.375 -> 0.0625 GiB | Pool 3,447 -> ~4,060-4,184 hot slots; serve short decode 26.5 -> 29.5-30.0 tok/s (+11-13%), long prefill +5% | **kept** (`NCX_WDDM_RESERVE_MIB` re-raises) |
| **Q8_0 KV cache default on 16 GB Volta** (was BF16) | At 64K, frees 0.39 GiB -> ~+150 slots and faster long-context attention; pairs with the reserve change for 29.99 tok/s vs 26.46 at 8K ctx (BF16, pinned). Upstream attention parity cos 0.99999; `--kv bf16` keeps BF16 | **kept** |
| **Grouped INT8 DP4A X16 expert prefill on Volta** (was FP16 WMMA `grouped_f16`) | 8K 636 -> 651 tok/s, 65K 959 -> 1,022 tok/s (+6.6%); bench decode after prefill unchanged within noise; chat parity `391` | **kept** (`NCX_GROUPED_DP4A=0` restores FP16) |
| **Slow-link CPU-expert rule**: the "pool covers >= 35% -> turn CPU experts off" shortcut now requires host link >= 8 GB/s | On Gen3 x4 (2.8 GB/s), IQ2_XS (6,255 hot slots = 43.6% coverage) ran 32.4 tok/s with CPU experts off vs **44.6 tok/s** with them on (+38%) | **kept** |

Rejected / no-gain experiments (left out of the patch): `NCX_ASYNC_PROMO=0` / `NCX_PROMO_BUDGET=0|1`
(no gain or -5%), `--cpu-experts 10|12` (worse: 10 threads -10%, 12 threads -1%),
`NCX_TMAX=512|2048` (mixed, 8K 554 vs 636), `NCX_PP_DP4A=1` (65K 765 vs 959 tok/s),
`NCX_PP_LM_MAX=65536` super-batch (65K 956 vs 959: compute-bound, uploads already overlapped),
`NCX_PP_CHUNK=8192` (8K 587 vs 636: bigger borrow + scratch), DMTP5 `dcut/depth` variants
(`c1` 18.19 / `c2` 18.86 vs default 18.09 tok/s on 8K-context serve, short prompt slower).

## Results: Compact pack, final defaults

`ncx bench --model Compact.strata --prompts bench_prompts.json --ids 2048,8192,16384,32768,65280 --gen 64 --ctx 65536`

| Target tokens | Upstream defaults (before) | V100 fork tuned (after) | Time (after) |
| ---: | ---: | ---: | ---: |
| 2,048 | 202.4 tok/s | **210.6 tok/s** (+4%) | 9.72 s |
| 8,192 | 553.1 | **677.1** (+22%) | 12.10 s |
| 16,384 | 771.2 | **923.2** (+20%) | 17.75 s |
| 32,768 | 912.1 | **1,070.0** (+17%) | 30.62 s |
| 65,280 | 877.6 | **1,016.9** (+16%) | 64.20 s |
| Decode, 64 greedy tokens | 24.46 tok/s | **29.90 tok/s** (+22%) | 2.14 s |

Decode after tuning: expert hit rate **76.4%**, 3.28 GiB fetched over PCIe, no SSD reads.
Memory: VRAM 15.80 / 15.86 GiB (trunk 4.33 + expert pool 9.43 = 4,031 hot slots + 128 scratch +
state 0.42), pinned RAM **30.72 GiB**, pageable 0. Load 18-20 s when the pack is in the OS file
cache; ~92 s when cold/under disk indexing (was 33 s at x16 in the earlier report).

Raw files: `bench/results/2026-12-26-nemochonk-compact-v100/bench.json` (tuned),
`bench-upstream-defaults.json` (before), `exp_*.json` (tuning runs).

### Why prefill is ~1,000 tok/s and not more

At 65K the prefill is compute-bound on the V100 (grouped DP4A experts), ~64 s; the 24.5 GiB of
expert slabs uploaded per prefill super-chunk overlap with compute (2.1 GiB/s at the x4 link).
For <=8K prompts the fixed ~24.5 GiB expert upload dominates (8K = 12.1 s). Restoring the x16
slot raises the upload ceiling ~4x and cuts the 2K-8K rows accordingly; the DP4A expert compute
(~1,020 tok/s sustained at 65K) remains the long-prompt bound.

## DMTP5 speculative decode (`ncx spec2 --gen 128`, final defaults)

`--dmtp5 NemoChonk-Nano-95B-A7B-DMTP5.strata` (0.354 GiB). Plain vs spec, 3 chat prompts:

| Prompt | Plain | Spec | Speedup | Identical to plain greedy |
| --- | ---: | ---: | ---: | --- |
| `arith` (35 tok) | 26.0 tok/s | 32.7 tok/s | x1.26 | YES |
| `lru` (128 tok) | 33.8 tok/s | 41.1 tok/s | x1.21 | YES |
| `refactor` (128 tok) | 35.2 tok/s | 40.0 tok/s | x1.14 | YES |
| **Total** | **33.2 tok/s** | **39.4 tok/s** | **x1.19** | **3 of 3** |

tau 1.66, verify 40.5 ms/cycle, draft 2.17 ms/cycle. With the tuned pool/CPU-expert setup the
serve/spec2 outputs were bit-identical to plain greedy on all 3 prompts; if a configuration
ever diverges, `NCX_SPEC_CPU=0` forces GPU-only verification (upstream escape hatch). Raw lines:
`bench/results/2026-12-26-nemochonk-compact-v100/spec2-tuned.txt`.

## Alternate quant: GSQ-RCO IQ2_XS GGUF (28.95 GiB)

`NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf` (ISTA-DASLab @ `e91443894077`), same
`ncx` runtime, default flags:

| Metric | IQ2_XS | Compact (tuned) |
| --- | ---: | ---: |
| File / pinned RAM | 28.95 GiB / **25.25 GiB** | 35.53 GiB / 30.72 GiB |
| VRAM | 15.79 GiB (trunk 2.72 + pool 10.96-11.29 = 6,255-6,442 hot slots) | 15.80 GiB (trunk 4.33 + pool 9.43 = 4,031 slots) |
| Load + seed | 18.5 s | 18-20 s cached / ~92 s cold |
| Prefill 8K / 65K | 643.1 / 778.5 tok/s | 677.1 / 1,016.9 tok/s |
| Decode 1024-prompt, 64 tok | **44.55 tok/s** (81.8% hit, CPU experts on) | 29.90 tok/s in the 64K bench |
| Chat `17*23` | `391` (33.8 tok/s decode in chat, CPU off before the slow-link fix) | `391` |

IQ2_XS wins short-prompt decode (+49%) and RAM/pool coverage, loses long-prompt prefill (-23%:
IQ dequant compute is heavier than Compact's S3/S2 + DP4A path on Volta). Both are usable; use
Compact for long prompts and quality, IQ2_XS for RAM headroom / short-chat decode. The slow-link
CPU-expert fix is what lets IQ2_XS decode at 44.6 instead of 32.4 tok/s on the Gen3 x4 card.
Raw: `iq2xs_bench.json`, `iq2xs_default.json`, `iq2xs_cpu6.json`.

## Trunk repack tuning (Compact -> Compact-S4K-B)

Repacking the fixed-trunk S8_K tensors (GDP, Dense/Shared FFN, DSA, lm_head) to S4_K with
`tools/nemochonk.py repack-trunk --config B --orig-dir <official BF16 safetensors>` shrinks
Section 1 from 4.766 -> 2.910 GiB and the pack from 35.53 -> 33.68 GiB, leaving section 4
(30.717 GiB of routed experts) untouched. The freed 1.856 GiB VRAM raises the hot-expert pool
from 4,031 -> **5,027 slots** (+25%), with no change in host RAM (30.72 GiB pinned).

| | Compact (tuned default) | Compact-S4K-B |
| --- | ---: | ---: |
| VRAM expert pool | 4,031 slots / 9.43 GiB | **5,027 slots / 11.50 GiB** |
| Decode 64 tokens (1024 prompt) | 29.90 tok/s (76.4% hit) | **36.42 tok/s** (+22%, 80.8% hit, 2.72 GiB fetched) |
| Prefill 2K / 8K / 16K / 32K / 65K | 210.6 / 677.1 / 923.2 / 1,070.0 / 1,016.9 tok/s | **228.7 / 708.8 / 942.6 / 1,070.7 / 1,024.2 tok/s** |
| Natural 4K prompt decode (128 tokens) | 21.0 tok/s (62.2% hit) / 23.0 with 8 CPU threads | **24.0 tok/s** (67.1% hit) / 25.8 with 8 CPU threads |
| Chat `17*23` | `391` | `391` (plain and `--dmtp5`) |
| Trunk quant SNR (vs BF16 origin) | — | 20.6 dB (relL2 0.093 on repacked tensors) |

Logit comparison (`ncx golden`, 160 positions of `docs/NVIDIA_V100.md`): top-1 agreement
**77.5%**, top-5 overlap 0.815, mean KL(orig || S4K-B) over top-64 + OTHER = **0.30**.
Config A (keep lm_head + DSA at S8_K, 1.39 GiB freed, sec1 4.77 -> 3.38 GiB) has higher
logit fidelity on the test prompts (top-1 **90.6%** / **86.2%**, symKL 0.255 / 0.231),
4,791 hot slots, prefill 224.2/703.6/946.8/1,082.6/1,036.8 tok/s and decode 28.74 tok/s —
but on the `17*23` chat it degenerated into garbage tokens (`progress pivot-x br ...`) twice,
so A is **not recommended** despite its better logit metrics on the doc prompt. Config B gives
the best combination of speed and coherent chat on this host.
Raw: `bench-s4k.json`, `bench-s4k-a.json`, `s4k-quality-and-knobs.txt`.

**Rejected:** grouped DP4A X8 (`NCX_GROUPED_DP4A=1`) was 9% faster at 65K prefill
(1,108 vs 1,017 tok/s) but destroyed logit fidelity (top-1 agreement 15.6% over 160 positions,
mean KL 12.4), so X16 remains the default. On the 6C/12T AVX2 host 8 CPU expert threads
improved 4K-context decode 21.0 -> 23.0 tok/s (Compact) and 24.0 -> 25.8 tok/s (S4K-B)
but regressed short/64-token decode 29.90 -> 22.13 tok/s, so 6 threads remains the default and
`--cpu-experts 8` is an opt-in for long-context chat; 10/12 threads regressed in all cases.

## CPU thread sweep on Ryzen 5 3600 (6C/12T, AVX2)

| Workload | 6 threads (default) | 8 threads | 10 threads | 12 threads |
| --- | ---: | ---: | ---: | ---: |
| Natural 4K-context decode (128 tok, Compact) | 21.01 tok/s (62.2% hit) | **22.96 tok/s** (+9%) | 18.99 tok/s | 25.49 tok/s* |
| Natural 4K-context decode (128 tok, S4K-B) | 23.99 tok/s (67.1% hit) | **25.80 tok/s** (+7.5%) | — | — |
| 64-token short-prompt bench (Compact) | **29.90 tok/s** | 22.13 tok/s | — | — |

*12 threads was measured on a different prompt family earlier; see `s4k-quality-and-knobs.txt`.
Long-context chat benefits from SMT overlap; short decode regresses, so **6 stays the code
default** and `--cpu-experts 8` is an opt-in for long-context chat.

## Dynamic CPU-expert worker count (2026-12-27, S4K-B)

On the 6C/12T AVX2 host, 8 CPU expert threads speed up decode (misses are computed on the CPU)
but steal cores from the 4-worker PCIe read-ahead pool during long prefill. The pool now spawns
`hc/2 + 2` workers on Volta (8 here), activates `hc/2` (6) during prefill via `pp_begin`, and
activates all 8 on `T <= 8` decode/window steps via `forward`. Inactive workers sleep without
spinning. `NCX_CPU_THREADS_PREFILL` overrides the prefill count; `--cpu-experts N` pins a static
worker count (no dynamic switching).

Before = static 6 threads (`--cpu-experts 6`, identical math); after = dynamic 6/8.
Measured on `Compact-S4K-B.strata`, `--ctx 65536`, Gen3 x4 link, warm pack cache.

| Workload | Before (static 6) | After (dynamic 6/8) | Change |
| --- | ---: | ---: | ---: |
| Prefill 2,048 tok | 228.7 tok/s | 228.8 tok/s | +0.0% |
| Prefill 8,192 tok | 708.8 tok/s | 708.6 tok/s | -0.0% |
| Prefill 16,384 tok | 942.6 tok/s | 939.8 tok/s | -0.3% |
| Prefill 32,768 tok | 1,070.7 tok/s | 1,063.5 tok/s | -0.7% |
| Prefill 65,280 tok (cool 2-size run) | 1,024.2 tok/s | 1,024.3 tok/s | +0.0% |
| Decode, 64 greedy tokens (cool run) | 36.42 tok/s | **39.10 tok/s** | **+7.4%** |
| Natural 4K-context decode, 128 tok (3 interleaved pairs, mean) | 23.42 tok/s (5,465 ms) | **24.60 tok/s** (5,202 ms) | **+5.0%** |
| Short 256-tok prompt decode, 128 tok | 29.36 tok/s | **31.29 tok/s** | **+6.6%** |
| Logit parity vs static 6 (160 positions) | — | top-1 100%, KL 0.00000, max|diff| 0.000 | bit-identical |

Note: running all 5 prefill sizes back-to-back drives the card to ~82 C / 1200 MHz and can drop
the last 65K row to 790-890 tok/s regardless of thread count; the cool-state 65K comparison above
isolates the code change from that thermal throttle.

Opt-in quality/speed tradeoff (not default): `NCX_CPU_INT8=1` enables int8-activation AVX2 CPU
expert kernels, lifting natural-4K decode to ~35.1 tok/s (+26% vs static 6) but changing 77% of
greedy tokens over 128 steps (23.4% agreement, first divergence at token 28); first 30 tokens
match. `NCX_CPU_QCLIP` clipping did not improve agreement (23-25%).

Raw: `bench/results/2026-12-26-nemochonk-compact-v100/bench-final.json`,
`bench-dyn-full.json`, `bench-t6.json`, `bench-t8.json`, `build-nemochonk/run_4k_ab.out`.

### Follow-up: int16 activation AVX2 kernels (`NCX_CPU_ACT16=1`, opt-in)

`ncx_cpu_expert_avx2i16.cpp` adds vpmaddwd kernels with int16 activations (per-64-block quantisation,
~1e-5 relative error vs ~6e-3 for `NCX_CPU_INT8=1`); same QAct buffer layout, no AVX-512 needed.
Verified against the float AVX2 kernels on synthetic DC_MX / DC_E8P / DC_S3 slabs: max relative
error 8.1e-5 (MX), 4.0e-5 (E8P), 4.9e-5 (S3). Default off; `NCX_CPU_ACT16=0` is bit-identical to
the float path, `NCX_CPU_ACT16=1` overrides `NCX_CPU_INT8`.

| Workload (S4K-B, dynamic 6/8 threads) | Float activations (default) | `NCX_CPU_ACT16=1` | Change |
| --- | ---: | ---: | ---: |
| Prefill 8,192 tok | 681.9 tok/s | 681.1 tok/s | -0.1% |
| Prefill 65,280 tok (cool run) | 1,028.5 tok/s | 983.5 tok/s | -4.4% (thermal) |
| Decode, 64 greedy tokens | 38.00 tok/s | **39.46 tok/s** | **+3.8%** |
| Natural 4K-context decode, 128 tok | 23.81 tok/s | **26.45 tok/s** | **+11.1%** |
| Short 256-tok prompt decode, 32 tok | 25.28 tok/s | **29.89 tok/s** | **+18.2%** |

Quality tradeoff (why it is opt-in): greedy 128-token agreement with float on the natural 4K prompt
is 30/128 (23.4%), first divergence at token 28 — the same divergence point as `NCX_CPU_INT8=1`,
despite 150x lower per-expert error; greedy decoding on this model is near-tie chaotic. Golden logits
(prefill, no CPU-expert jobs) are bit-identical to float.

`NCX_CPU_THREADS_DECODE` sets the active worker count on `T <= 8` steps independently of
`NCX_CPU_THREADS_PREFILL`; 8-9 active decode workers beat 10-12 on the 6C/12T host.

### DMTP5 speculative decode on S4K-B (`ncx spec2`, 3 chat prompts, `--ctx 8192`)

| Policy | Plain | Spec | Identical to plain greedy |
| --- | ---: | ---: | --- |
| Static 6 threads, `--no-look` | 38.2 tok/s | 49.9 tok/s (x1.31) | 2/3 |
| Dynamic 6/8 threads | 41.0 tok/s | **50.8 tok/s** (x1.24) | 2/3 |
| Dynamic 6/8 threads, `--no-look` | 42.8 tok/s | **53.4 tok/s** (x1.25) | 1/3 |

Not default on S4K-B: verify windows on the S4_K-repacked trunk are not bit-exact against plain
greedy (1-2/3 prompts), whereas the unrepacked Compact trunk was 3/3 identical at +19%.

## Correctness

- `nc_unit_test.exe` (sm_70): **ALL UNIT TESTS: PASS** on the V100.
- `ncx s5check` on Compact: **PASS**.
- Greedy chat `What is 17*23? ...` (`[MODEL_SETTINGS] reasoning_effort=low`): `[THINK]...[/THINK]391`
  on Compact (plain and `--dmtp5`) and on IQ2_XS.
- `ncx spec2` final: outputs identical to plain greedy on 3/3 prompts.
- GGUF q8_0 via `strata-nemochonk`: `391` (19.67 tok/s decode, earlier port check).

## Reproduce

```sh
python tools/nemochonk.py build-native --cuda-arch 70 --jobs 6
python tools/nemochonk.py fetch-pack --build compact --rate 20
python tools/nemochonk.py fetch-pack --build gsq-iq2-xs --out K:/AIModels/NemoChonk-GGUF-GSQ --rate 20
M=K:/AIModels/NemoChonk-Strata/NemoChonk-Nano-95B-A7B-Compact.strata
build-nemochonk/ncx.exe s5check --model $M
build-nemochonk/ncx.exe bench --model $M --prompts bench_prompts.json \
  --ids 2048,8192,16384,32768,65280 --gen 64 --ctx 65536
build-nemochonk/ncx.exe spec2 --model $M \
  --dmtp5 K:/AIModels/NemoChonk-Strata/NemoChonk-Nano-95B-A7B-DMTP5.strata \
  --prompts chat_prompts.json --gen 128 --ctx 8192
```

`bench_prompts.json` / `chat_prompts.json` are `[{"id": "...", "ids": [...]}]` tokenized with
the pack's `tokenizer/tokenizer.json` (Tekken v15). See [docs/NEMOCHONK_V100.md](../docs/NEMOCHONK_V100.md)
for setup and limits.
