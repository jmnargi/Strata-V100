// include/strata/kernels/kv_bc5_tmu.hpp - hardware texture-unit (TMU) BC5_SNORM KV cache for the QSA layers.
//
// `--kv bc5_tmu` stores each 128-rotated-coordinate block as one FP16 max-abs scale plus four 16-byte
// BC5_SNORM hardware texture blocks (66 B / 128 values = 4.125 bits/element, 3.88x smaller than FP16 and
// smaller than INT8's 1056 B/cell/layer).  Decoding happens in the SM's texture units: FlashAttention samples
// the persistent cudaArray through cudaResViewFormatSignedBlockCompressed5 and tex2D<float2>, with no ALU
// dequantization.
//
// Layout matches the QSA paged pools, so the page table is unchanged:
//   row              = (page * n_head_kv + kv_head) * page_size + (cell % page_size)
//   block            = row * blocks_per_head + (head_dim_block)      // blocks_per_head = head_dim / 128
//   scale[block]     = FP16 max-abs over the 128 rotated values
//   BC5 subblock s   = elements [block*128 + s*32, +32): R = 0..15, G = 16..31
// The texture array is a uint4 array (one uint4 = one 16-byte BC5 block) viewed as SignedBlockCompressed5,
// so its uint4 index is block * 4 + s.  Only CUDA exposes this block-compressed view + surface path; on HIP the
// create call fails with an error string.
#pragma once

#include "strata/kernels/qsa.hpp"

#include <cstdint>
#include <string>

namespace strata::kernels {

inline constexpr int QK_BC5_TMU = 128;
inline constexpr int BC5_TMU_SUBBLOCKS = 4;
inline constexpr int BC5_TMU_BLOCK_BYTES = 66;   // 2 B FP16 scale + 64 B BC5_SNORM blocks

/// One layer's K and V texture pools (owned by the QSA state; the scale arrays are carved from the state arena).
struct Bc5TmuPools {
    int device = -1;
    int64_t rows = 0;
    int blocks_per_head = 0;
    int64_t n_blocks = 0;
    void* k_array = nullptr;        ///< cudaArray_t (uint4 elements)
    void* v_array = nullptr;
    uint64_t k_surface = 0;         ///< cudaSurfaceObject_t
    uint64_t v_surface = 0;
    uint64_t k_texture = 0;         ///< cudaTextureObject_t
    uint64_t v_texture = 0;
    uint16_t* k_scale = nullptr;    ///< [n_blocks] FP16 bits, linear VRAM (state arena)
    uint16_t* v_scale = nullptr;
    uint32_t width_shift = 0;       ///< texture base width in uint4 elements is 1 << width_shift
    uint32_t width_mask = 0;
    uint32_t width_u4 = 0;
    uint32_t height_u4 = 0;
};

inline int kv_bc5_tmu_blocks_per_head(int head_dim) { return head_dim / QK_BC5_TMU; }
inline uint64_t kv_bc5_tmu_bytes_per_head(int head_dim) {
    return (uint64_t) kv_bc5_tmu_blocks_per_head(head_dim) * BC5_TMU_BLOCK_BYTES;
}
inline uint64_t kv_bc5_tmu_bytes_per_cell(const QsaShapes& s) {
    return (uint64_t) s.n_head_kv * kv_bc5_tmu_bytes_per_head((int) s.head_dim) * 2;
}

/// Create K/V texture arrays, surfaces and BC5_SNORM texture views for `rows` pool rows.  The linear scale
/// arrays are owned by the caller (state arena) and stored in `p`.  False + `err` on failure/missing TMU support.
bool kv_bc5_tmu_create(Bc5TmuPools& p, int64_t rows, int blocks_per_head, uint16_t* k_scale,
                       uint16_t* v_scale, std::string& err);
void kv_bc5_tmu_destroy(Bc5TmuPools& p);

/// Zero every texture block (BC5 zero block) and scale.  Safe on any stream; CUDA-graph capturable.
void kv_bc5_tmu_clear(const Bc5TmuPools& p, void* stream);

/// Append one already-rotated cell (position in step[kStepPos]).
void kv_bc5_tmu_append_step(const Bc5TmuPools& p, const int32_t* page_table, const int32_t* step,
                            const float* kcur, const float* vcur, const QsaShapes& s, void* stream);

/// Append `n_steps` already-rotated window cells; every cell's position comes from its own step record.
void kv_bc5_tmu_append_batch(const Bc5TmuPools& p, const int32_t* page_table, const int32_t* steps,
                             const float* kcur, const float* vcur, int64_t n_steps, const QsaShapes& s,
                             void* stream);

/// The prompt path: T consecutive already-rotated cells from pos0, K/V [T, n_head_kv, head_dim].
void kv_bc5_tmu_append_prompt(const Bc5TmuPools& p, const int32_t* page_table, int64_t pos0, int64_t T,
                              const float* K, const float* V, const QsaShapes& s, void* stream);

/// Gather step[kStepWidth] selected cells into FP16 scratch [id][kv_head][head_dim] (still rotated), for the
/// non-fast-attention/fallback readers.
void kv_bc5_tmu_gather_step(const Bc5TmuPools& p, const int32_t* page_table, const int32_t* ids,
                            const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                            uint16_t* v_scratch, void* stream);

}  // namespace strata::kernels
