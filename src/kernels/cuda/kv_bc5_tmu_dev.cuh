// src/kernels/cuda/kv_bc5_tmu_dev.cuh - device helpers shared by kv_bc5_tmu.cu and the BC5 decode attention kernel.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace strata::kernels {

// One BC5 block (base uint4 element `u4`) viewed as SignedBlockCompressed5: each base element expands to a
// 4x4 texel block; texel (tx, ty) is sampled at its centre.
__device__ __forceinline__ float2 bc5_tmu_sample(cudaTextureObject_t tex, int64_t u4, uint32_t width_shift,
                                                 uint32_t width_mask, int tx, int ty) {
    const uint32_t u = (uint32_t) u4;
    const float fx = (float) (((u & width_mask) << 2) + (uint32_t) tx) + 0.5f;
    const float fy = (float) (((u >> width_shift) << 2) + (uint32_t) ty) + 0.5f;
    return tex2D<float2>(tex, fx, fy);
}

}  // namespace strata::kernels
