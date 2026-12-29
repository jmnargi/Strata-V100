# Hardware texture-unit BC5 KV cache (`--kv bc5_tmu`) on Tesla V100

## What was ported

`--kv bc5_tmu` stores each QSA layer's K and V in persistent CUDA `cudaArray`s viewed as
`cudaResViewFormatSignedBlockCompressed5` (hardware BC5_SNORM texture compression) and decodes them in the SM
texture units with `tex2D<float2>`.  It follows the method of ESE v2.14's `tmu-kv` (MIT) but uses the native
Strata QSA engine, the existing `FWHT-256` rotation and the paged `[page][kv_head][page_size]` pool layout.

- Each 128-element rotated block is one FP16 max-abs scale + four 16-byte BC5_SNORM blocks:
  66 logical bytes / 128 values = **4.125 bits/element**, **3.88x smaller than FP16**.
- Compared with the engine's other KV formats (per cell and QSA layer, head_dim 256, 2 KV heads):

| format | bytes/cell/layer | vs FP16 |
| --- | ---: | ---: |
| `fp16` | 2048 | 1.00x |
| `int8` | 1056 | 1.94x smaller |
| `q4_0` | 576 | 3.56x smaller |
| **`bc5_tmu`** | **528** | **3.88x smaller** |

- Encoder: GPU kernel `kv_append_bc5_tmu_{step,batch,prompt}` writes `uint4` BC5 blocks with `surf2Dwrite` and
  updates the linear FP16 scale array.  The 8-point palette is the verified NVIDIA e0 > e1 fixed-point
  `36/72/144` palette, checked against the V100 TMU bit-exactly (max error 0.0).
- Reader: a dedicated chunked attention kernel in `qsa_decode_attn.cu` (mode 5) samples K with 4
  `tex2D<float2>` per lane per cell (the query tile is loaded in the same lane permutation) and V with 128
  `tex2D` per CTA per cell (each R/G texel pair feeds two dimensions via a warp shuffle).  The output stays in
  the rotated domain and is rotated back by the existing `FWHT-256`.
- Draft/MTP rings stay plain INT8 (same policy as TurboQuant); verify windows (`--spec >= 2`) and prompt
  chunks use the BC5 readers.  CUDA Graph capture/replay of the attention step is exact.

## V100 applicability

Tesla V100 (sm_70, CUDA 12.6, driver 560.76) supports the block-compressed resource view and hardware BC5
decode: a standalone probe (`cudaMallocArray` uint4 + `cudaCreateSurfaceObject` + `cudaCreateTextureObject`
with `cudaResViewFormatSignedBlockCompressed5`) succeeded and returned `(0.000000, 0.000000)` error against
the host palette.  `src/kernels/kv_bc5_tmu_parity.cpp` passes on the V100:

- hardware TMU gather vs exact host encode/decode: max error `0.000e+00`
- decode attention (`step`, `batch`, `slots`, `rows`) vs FP16 pools of the same decoded values: relative
  error `~3.2e-04` (FP16 rounding only)
- CUDA Graph replay vs eager: relative error `0.000e+00`

It applies to models whose QSA `head_dim` is a multiple of 128 — the core `qwen4exp` engine used by
Qwen4-35B-A3B (`q4_lite` geometry, head_dim 256) and Qwen3.8-Flash-Next (default geometry, head_dim 256).
Muse-Glimmer's head_dim is 208 (not a multiple of 128) and its native glimmer engine has its own KV kernels;
it is not enabled there without padding 208→256 and a separate engine port.  The other native engines
(qwen35, inkling2, nemochonk) also have separate KV caches.

## Measured on the V100 (Qwen4-35B-A3B UD-Q4_K_XL, q4_lite, 65,536 context)

One Tesla V100-PCIE-16GB, CUDA 12.6, 256k-capable build with `-DSTRATA_GEOMETRY=q4_lite`,
`--max-context 65536`, `--prefill 8192`, `--spec 4`, suffix/lookup drafts disabled for a fixed-output test,
`--vram-reserve-mib 512`, expert cache auto.

| KV | expert slots in VRAM | prompt 2,091 tok: PP / TG tok/s | prompt 8,211 tok: PP / TG tok/s |
| --- | ---: | ---: | ---: |
| `int8` | 5,810 | not run on fixed prompt | not run on fixed prompt |
| `q4_0` | 5,960 | 466.0 / 74.8 | 1,395.1 / 75.9 |
| `bc5_tmu` | 5,977 | 467.2 / 68.5 | 1,391.5 / 71.9 |

- Prefill is unchanged within noise (BC5 reads slightly less KV and the kernel uses the texture units).
- Decode in this test is 5–8% lower for `bc5_tmu` than `q4_0`, while expert-cache hit rate was 94.8–95.9%
  for `bc5_tmu` vs 96.1–96.6% for `q4_0`; the two formats produce different greedy tokens, so routed experts
  and cache misses differ.  Attention is a small fraction of this 35B MoE decode; this is not an isolated
  attention-kernel result.
- Cold first-request numbers were `bc5_tmu` 43.2 / 65.7 tok/s vs `q4_0` 42.5 / 64.2 tok/s on the same two
  prompts.
- Needle retrieval of a code placed in the middle of 2,794- and 11,226-token prompts passed with
  `bc5_tmu`, `q4_0` and `int8` (`7391-alpha` returned).
- At 65,536 context the hardware BC5 textures use ~330 MiB for all 10 QSA layers; compared with `q4_0` this
  saves ~30 MiB (~17 expert slots), and compared with `int8` ~330 MiB (~167 slots).  `bc5_tmu` therefore mostly
  changes *where* decode work runs (idle texture units instead of ALU dequant) and halves `int8`'s KV footprint;
  needle retrieval and coherent generation passed, but no teacher-forced perplexity comparison against `q4_0` or
  FP16 was run here.

## Limitations / not done

- Resident only: `--kv-resident` is refused (exit 2), `--kv-grow` turns off, and the optional conversation
  cache / disk snapshot store refuses `bc5_tmu` (default off).  Live prompt checkpoints within a request work.
- CUDA only (no HIP texture-object path).
- No dedicated tensor-core prompt-attention kernel for mode 5 yet; prefill uses the chunked decode kernel
  (the `q4_lite` shape already takes that path on Volta because its 8-head GQA shape uses the FP32 kernel).
- Uses the existing `FWHT-256` rotation with one FP16 scale per 128-element half rather than ESE's randomized
  `FWHT-128` sign vectors; both are orthogonal, so quality is comparable in principle but was not perplexity-
  matched against ESE here.
- Muse-Glimmer (head_dim 208) is not covered.
