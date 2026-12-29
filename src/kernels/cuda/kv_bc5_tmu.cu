// src/kernels/cuda/kv_bc5_tmu.cu - hardware TMU BC5_SNORM KV cache (see include/strata/kernels/kv_bc5_tmu.hpp).
//
// CUDA exposes block-compressed resource views (cudaResViewFormatSignedBlockCompressed5) on a uint4 cudaArray:
// each base uint4 element becomes a 4x4 BC5_SNORM texel block, and tex2D<float2> returns the two hardware-decoded
// channels.  The encoder mirrors the NVIDIA palette (checked bit-exact on V100 sm_70 as well as Turing/Ampere);
// the pointer layout and encoding order are those of ESE's tmu-kv implementation (MIT).
#include "strata/kernels/kv_bc5_tmu.hpp"
#include "strata/kernels/f16_bits.hpp"

#if !defined(__HIPCC__)

#include "kv_bc5_tmu_dev.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_bc5_tmu: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ int bc4_expand15(int e) {
    if (e == -128) e = -127;
    const int s = (e < 0);
    const int m = s ? -e : e;
    const int r = (m << 8) + (m << 1) + (m >> 6);
    return s ? -r : r;
}

// The 8-point BC5_SNORM palette in the e0 > e1 (8-value) mode, verified 0.000000 error against V100 hardware
// (same 36/72/144 fixed-point weights as Turing/Ampere).  Our encoder always orders e0 > e1.
__device__ __forceinline__ void bc5_palette_hw(int e0, int e1, float pal[8]) {
    if (e0 == -128) e0 = -127;
    if (e1 == -128) e1 = -127;
    const int a = bc4_expand15(e0);
    const int c = bc4_expand15(e1);
    const int d = e0 - e1;
    pal[0] = a / 32767.0f;
    pal[1] = c / 32767.0f;
    pal[2] = (a - d * 36) / 32767.0f;
    pal[3] = (a - d * 72) / 32767.0f;
    pal[4] = (c + d * 144) / 32767.0f;
    pal[5] = (a - d * 144) / 32767.0f;
    pal[6] = (c + d * 72) / 32767.0f;
    pal[7] = (c + d * 36) / 32767.0f;
}

__global__ void __launch_bounds__(256) bc5_fill_kernel(cudaSurfaceObject_t surf, uint32_t width_u4,
                                                       uint32_t height_u4, uint4 fill) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width_u4 && y < height_u4) surf2Dwrite(fill, surf, (int) (x * sizeof(uint4)), (int) y);
}

enum Bc5AppendMode { kBc5Step = 0, kBc5Batch = 1, kBc5Prompt = 2 };

// One 128-thread block encodes one 128-element rotated block: warp w (0..3) owns BC5 subblock w;
// lanes 0..15 are its R channel (values w*32 + 0..15), lanes 16..31 the G channel (w*32 + 16..31).
template <int MODE>
__global__ void __launch_bounds__(128) bc5_append_kernel(
        cudaSurfaceObject_t k_surf, cudaSurfaceObject_t v_surf,
        uint16_t* __restrict__ k_scales, uint16_t* __restrict__ v_scales,
        const int32_t* __restrict__ table,
        const int32_t* __restrict__ steps,
        const float* __restrict__ kcur, const float* __restrict__ vcur,
        int64_t pos0, int64_t n_cells, int n_head_kv, int head_dim, int page_size,
        int blocks_per_head, uint32_t width_shift, uint32_t width_mask) {
    int64_t item = blockIdx.x;
    const int blk  = (int) (item % blocks_per_head); item /= blocks_per_head;
    const int h    = (int) (item % n_head_kv);       item /= n_head_kv;
    const int plane = (int) (item & 1);              item >>= 1;
    const int64_t t = item;
    if (t >= n_cells) return;

    int64_t pos;
    if constexpr (MODE == kBc5Prompt) {
        pos = pos0 + t;
    } else if constexpr (MODE == kBc5Batch) {
        pos = (int64_t) __ldg(steps + (size_t) t * kStepCount + kStepPos);
    } else {
        pos = (int64_t) __ldg(steps + kStepPos);
    }
    const int64_t page = (int64_t) __ldg(table + pos / page_size);
    if (page < 0) return;
    const int64_t row = (page * n_head_kv + h) * page_size + (pos % page_size);
    const int64_t block_idx = row * blocks_per_head + blk;

    const int tid    = threadIdx.x;      // 0..127
    const int warp_id = tid >> 5;        // 0..3 == BC5 sub-block
    const int lane    = tid & 31;
    const int lane16  = tid & 15;

    const float* src = plane ? vcur : kcur;
    const float x = src[((size_t) t * n_head_kv + h) * head_dim + blk * QK_BC5_TMU + tid];

    __shared__ float s_wmax[4];
    __shared__ uint16_t s_scale_bits;
    __shared__ float s_inv_scale;

    float wmax = fabsf(x);
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, mask));
    if (lane == 0) s_wmax[warp_id] = wmax;
    __syncthreads();

    if (tid == 0) {
        const float amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        if (amax > 0.0f && isfinite(amax)) {
            const uint16_t bits = f16_from_f32(amax);
            const float sc = f32_from_f16(bits);
            s_scale_bits = bits;
            s_inv_scale = sc > 0.0f ? (1.0f / sc) : 0.0f;
        } else {
            s_scale_bits = 0u;
            s_inv_scale = 0.0f;
        }
    }
    __syncthreads();

    const float inv_scale = s_inv_scale;
    uint32_t lo32, hi32;
    if (inv_scale == 0.0f) {
        // BC5 zero block: e0=1, e1=0, every 3-bit index = 1 -> decodes to exact 0.
        lo32 = 0x92490001u;
        hi32 = 0x24924924u;
    } else {
        const float nv = fmaxf(-1.0f, fminf(1.0f, x * inv_scale));
        float vmin = nv, vmax = nv;
#pragma unroll
        for (int mask = 8; mask >= 1; mask >>= 1) {
            vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, mask));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, mask));
        }
        int e0 = max(-127, min(127, (int) llroundf(vmax * 127.0f)));
        int e1 = max(-127, min(127, (int) llroundf(vmin * 127.0f)));
        if (e0 <= e1) {
            if (e0 < 127) e0 = e1 + 1;
            else          e1 = e0 - 1;
        }
        float pal[8];
        bc5_palette_hw(e0, e1, pal);
        float best_d = 1.0e30f;
        int best_k = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float dist = fabsf(nv - pal[k]);
            if (dist < best_d) { best_d = dist; best_k = k; }
        }
        const uint64_t my_bits = (uint64_t) (best_k & 7) << (16 + 3 * lane16);
        lo32 = (uint32_t) my_bits;
        hi32 = (uint32_t) (my_bits >> 32);
#pragma unroll
        for (int mask = 8; mask >= 1; mask >>= 1) {
            lo32 |= __shfl_xor_sync(0xffffffffu, lo32, mask);
            hi32 |= __shfl_xor_sync(0xffffffffu, hi32, mask);
        }
        lo32 |= (uint32_t) (uint8_t) (int8_t) e0 | ((uint32_t) (uint8_t) (int8_t) e1 << 8);
    }

    const uint32_t g_lo32 = __shfl_sync(0xffffffffu, lo32, 16);
    const uint32_t g_hi32 = __shfl_sync(0xffffffffu, hi32, 16);
    if (lane == 0) {
        const uint4 u4 = make_uint4(lo32, hi32, g_lo32, g_hi32);
        const int64_t u4_idx = block_idx * BC5_TMU_SUBBLOCKS + warp_id;
        const int bx = (int) (u4_idx & width_mask);
        const int by = (int) (u4_idx >> width_shift);
        cudaSurfaceObject_t surf = plane ? v_surf : k_surf;
        surf2Dwrite(u4, surf, bx * (int) sizeof(uint4), by);
        if (warp_id == 0) {
            uint16_t* scales = plane ? v_scales : k_scales;
            scales[block_idx] = s_scale_bits;
        }
    }
}

__global__ void __launch_bounds__(256) bc5_gather_kernel(
        cudaTextureObject_t k_tex, cudaTextureObject_t v_tex,
        const uint16_t* __restrict__ k_scales, const uint16_t* __restrict__ v_scales,
        const int32_t* __restrict__ table, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
        int n_head_kv, int head_dim, int page_size, int blocks_per_head,
        uint32_t width_shift, uint32_t width_mask,
        uint16_t* __restrict__ k_out, uint16_t* __restrict__ v_out) {
    const int id = (int) blockIdx.x;
    const int n_ids = __ldg(step + kStepWidth);
    if (id >= n_ids) return;
    const int h = (int) blockIdx.y;
    const int plane = (int) blockIdx.z;      // 0 = K, 1 = V
    const int t = threadIdx.x;               // natural rotated dimension 0..head_dim-1
    const int blk = t / QK_BC5_TMU;
    const int rem = t % QK_BC5_TMU;
    const int sub = rem / 32;
    const int lane = rem & 31;
    const int ti = lane & 15;
    const int tx = ti & 3;
    const int ty = ti >> 2;
    uint16_t* out = (plane ? v_out : k_out) + ((size_t) id * n_head_kv + h) * head_dim + t;

    const int cell = __ldg(ids + id);
    const int64_t page = (int64_t) __ldg(table + cell / page_size);
    if (page < 0) {
        *out = 0;
        return;
    }
    const int64_t row = (page * n_head_kv + h) * page_size + (cell % page_size);
    const int64_t block_idx = row * blocks_per_head + blk;
    const cudaTextureObject_t tex = plane ? v_tex : k_tex;
    const uint16_t* scales = plane ? v_scales : k_scales;
    const float sc = f32_from_f16(scales[block_idx]);
    const int64_t u4 = block_idx * BC5_TMU_SUBBLOCKS + sub;
    float2 v2 = make_float2(0.0f, 0.0f);
    if (lane < 16) v2 = bc5_tmu_sample(tex, u4, width_shift, width_mask, tx, ty);
    // All lanes must execute the shuffle (mask 0xffffffff): lanes 0..15 carry the G channel for lanes 16..31.
    const float gy = __shfl_sync(0xffffffffu, v2.y, lane & 15);
    const float val = (lane < 16) ? v2.x : gy;
    *out = f16_from_f32(val * sc);
}

bool create_one(void*& arr_out, uint64_t& surf_out, uint64_t& tex_out, uint32_t width_u4, uint32_t height_u4,
                std::string& err, const char* what) {
    const cudaChannelFormatDesc ch = cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindUnsigned);
    cudaArray_t arr = nullptr;
    cudaError_t e = cudaMallocArray(&arr, &ch, width_u4, height_u4, cudaArraySurfaceLoadStore);
    if (e != cudaSuccess) {
        err = std::string("bc5_tmu: cudaMallocArray for ") + what + " failed: " + cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    }
    cudaResourceDesc res = {};
    res.resType = cudaResourceTypeArray;
    res.res.array.array = arr;
    cudaSurfaceObject_t surf = 0;
    e = cudaCreateSurfaceObject(&surf, &res);
    if (e != cudaSuccess) {
        err = std::string("bc5_tmu: cudaCreateSurfaceObject for ") + what + " failed: " + cudaGetErrorString(e);
        (void) cudaGetLastError();
        cudaFreeArray(arr);
        return false;
    }
    cudaTextureDesc tdesc = {};
    tdesc.addressMode[0] = cudaAddressModeClamp;
    tdesc.addressMode[1] = cudaAddressModeClamp;
    tdesc.filterMode = cudaFilterModePoint;
    tdesc.readMode = cudaReadModeElementType;
    tdesc.normalizedCoords = 0;
    cudaResourceViewDesc vdesc = {};
    vdesc.format = cudaResViewFormatSignedBlockCompressed5;
    vdesc.width = (size_t) width_u4 * 4u;
    vdesc.height = (size_t) height_u4 * 4u;
    cudaTextureObject_t tex = 0;
    e = cudaCreateTextureObject(&tex, &res, &tdesc, &vdesc);
    if (e != cudaSuccess) {
        err = std::string("bc5_tmu: cudaCreateTextureObject(BC5_SNORM) for ") + what + " failed: " +
              cudaGetErrorString(e);
        (void) cudaGetLastError();
        cudaDestroySurfaceObject(surf);
        cudaFreeArray(arr);
        return false;
    }
    arr_out = (void*) arr;
    surf_out = (uint64_t) surf;
    tex_out = (uint64_t) tex;
    return true;
}

}  // namespace

bool kv_bc5_tmu_create(Bc5TmuPools& p, int64_t rows, int blocks_per_head, uint16_t* k_scale,
                       uint16_t* v_scale, std::string& err) {
    p = Bc5TmuPools{};
    if (rows <= 0 || blocks_per_head <= 0) {
        err = "bc5_tmu: invalid pool geometry";
        return false;
    }
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "bc5_tmu: no active CUDA device";
        return false;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "bc5_tmu: cudaGetDeviceProperties failed";
        return false;
    }
    const int64_t n_blocks = rows * (int64_t) blocks_per_head;
    if (n_blocks <= 0 || n_blocks > (INT64_MAX / BC5_TMU_SUBBLOCKS)) {
        err = "bc5_tmu: pool size overflow";
        return false;
    }
    const int64_t n_u4 = n_blocks * BC5_TMU_SUBBLOCKS;
    uint32_t shift = 6;   // 64 uint4 = 1 KiB rows
    if (n_u4 > 8388608LL) shift = 13;
    else if (n_u4 > 1048576LL) shift = 12;
    else if (n_u4 > 65536LL) shift = 10;
    else if (n_u4 > 1024LL) shift = 8;
    while (shift < 14 && ((n_u4 + ((int64_t) 1 << shift) - 1) >> shift) > 16384LL) ++shift;
    const uint32_t width_u4 = 1u << shift;
    const uint32_t height_u4 = (uint32_t) ((n_u4 + width_u4 - 1) / width_u4);
    if ((int64_t) width_u4 * 4 > (int64_t) prop.maxTexture2D[0] ||
        (int64_t) height_u4 * 4 > (int64_t) prop.maxTexture2D[1]) {
        err = "bc5_tmu: texture dimensions exceed this device's limit";
        return false;
    }

    p.device = device;
    p.rows = rows;
    p.blocks_per_head = blocks_per_head;
    p.n_blocks = n_blocks;
    p.k_scale = k_scale;
    p.v_scale = v_scale;
    p.width_shift = shift;
    p.width_mask = width_u4 - 1u;
    p.width_u4 = width_u4;
    p.height_u4 = height_u4;

    if (!create_one(p.k_array, p.k_surface, p.k_texture, width_u4, height_u4, err, "K")) {
        p = Bc5TmuPools{};
        return false;
    }
    if (!create_one(p.v_array, p.v_surface, p.v_texture, width_u4, height_u4, err, "V")) {
        cudaDestroyTextureObject((cudaTextureObject_t) p.k_texture);
        cudaDestroySurfaceObject((cudaSurfaceObject_t) p.k_surface);
        cudaFreeArray((cudaArray_t) p.k_array);
        p = Bc5TmuPools{};
        return false;
    }
    return true;
}

void kv_bc5_tmu_destroy(Bc5TmuPools& p) {
    if (p.k_texture == 0 && p.v_texture == 0 && p.k_array == nullptr && p.v_array == nullptr) {
        p = Bc5TmuPools{};
        return;
    }
    int prev = -1;
    const bool had_dev = cudaGetDevice(&prev) == cudaSuccess;
    if (!had_dev) (void) cudaGetLastError();
    if (p.device >= 0) cudaSetDevice(p.device);
    if (p.k_texture) cudaDestroyTextureObject((cudaTextureObject_t) p.k_texture);
    if (p.v_texture) cudaDestroyTextureObject((cudaTextureObject_t) p.v_texture);
    if (p.k_surface) cudaDestroySurfaceObject((cudaSurfaceObject_t) p.k_surface);
    if (p.v_surface) cudaDestroySurfaceObject((cudaSurfaceObject_t) p.v_surface);
    if (p.k_array) cudaFreeArray((cudaArray_t) p.k_array);
    if (p.v_array) cudaFreeArray((cudaArray_t) p.v_array);
    (void) cudaGetLastError();
    if (had_dev && prev >= 0 && prev != p.device) cudaSetDevice(prev);
    p = Bc5TmuPools{};
}

void kv_bc5_tmu_clear(const Bc5TmuPools& p, void* stream) {
    if (p.k_texture == 0 || p.v_texture == 0) return;
    const uint4 zero = make_uint4(0x92490001u, 0x24924924u, 0x92490001u, 0x24924924u);
    const dim3 block(16, 16);
    const dim3 grid((p.width_u4 + 15u) / 16u, (p.height_u4 + 15u) / 16u);
    cudaStream_t cs = (cudaStream_t) stream;
    bc5_fill_kernel<<<grid, block, 0, cs>>>((cudaSurfaceObject_t) p.k_surface, p.width_u4, p.height_u4, zero);
    bc5_fill_kernel<<<grid, block, 0, cs>>>((cudaSurfaceObject_t) p.v_surface, p.width_u4, p.height_u4, zero);
    if (p.k_scale != nullptr && p.n_blocks > 0)
        cudaMemsetAsync(p.k_scale, 0, (size_t) p.n_blocks * sizeof(uint16_t), cs);
    if (p.v_scale != nullptr && p.n_blocks > 0)
        cudaMemsetAsync(p.v_scale, 0, (size_t) p.n_blocks * sizeof(uint16_t), cs);
    check("clear");
}

void kv_bc5_tmu_append_step(const Bc5TmuPools& p, const int32_t* page_table, const int32_t* step,
                            const float* kcur, const float* vcur, const QsaShapes& s, void* stream) {
    if (p.blocks_per_head * QK_BC5_TMU != (int) s.head_dim || p.k_surface == 0) {
        std::fprintf(stderr, "kv_bc5_tmu_append_step: invalid pools/geometry\n");
        std::exit(1);
    }
    const int64_t total = (int64_t) 2 * s.n_head_kv * p.blocks_per_head;
    bc5_append_kernel<kBc5Step><<<(unsigned) total, 128, 0, (cudaStream_t) stream>>>(
        (cudaSurfaceObject_t) p.k_surface, (cudaSurfaceObject_t) p.v_surface, p.k_scale, p.v_scale,
        page_table, step, kcur, vcur, 0, 1, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        p.blocks_per_head, p.width_shift, p.width_mask);
    check("append_step");
}

void kv_bc5_tmu_append_batch(const Bc5TmuPools& p, const int32_t* page_table, const int32_t* steps,
                             const float* kcur, const float* vcur, int64_t n_steps, const QsaShapes& s,
                             void* stream) {
    if (n_steps <= 0) return;
    if (p.blocks_per_head * QK_BC5_TMU != (int) s.head_dim || p.k_surface == 0) {
        std::fprintf(stderr, "kv_bc5_tmu_append_batch: invalid pools/geometry\n");
        std::exit(1);
    }
    const int64_t total = n_steps * 2 * s.n_head_kv * p.blocks_per_head;
    if (total > 0x7fffffffLL) {
        std::fprintf(stderr, "kv_bc5_tmu_append_batch: window too large\n");
        std::exit(1);
    }
    bc5_append_kernel<kBc5Batch><<<(unsigned) total, 128, 0, (cudaStream_t) stream>>>(
        (cudaSurfaceObject_t) p.k_surface, (cudaSurfaceObject_t) p.v_surface, p.k_scale, p.v_scale,
        page_table, steps, kcur, vcur, 0, n_steps, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        p.blocks_per_head, p.width_shift, p.width_mask);
    check("append_batch");
}

void kv_bc5_tmu_append_prompt(const Bc5TmuPools& p, const int32_t* page_table, int64_t pos0, int64_t T,
                              const float* K, const float* V, const QsaShapes& s, void* stream) {
    if (T <= 0) return;
    if (p.blocks_per_head * QK_BC5_TMU != (int) s.head_dim || p.k_surface == 0) {
        std::fprintf(stderr, "kv_bc5_tmu_append_prompt: invalid pools/geometry\n");
        std::exit(1);
    }
    const int64_t total = T * 2 * s.n_head_kv * p.blocks_per_head;
    if (total > 0x7fffffffLL) {
        std::fprintf(stderr, "kv_bc5_tmu_append_prompt: prompt chunk too large\n");
        std::exit(1);
    }
    bc5_append_kernel<kBc5Prompt><<<(unsigned) total, 128, 0, (cudaStream_t) stream>>>(
        (cudaSurfaceObject_t) p.k_surface, (cudaSurfaceObject_t) p.v_surface, p.k_scale, p.v_scale,
        page_table, nullptr, K, V, pos0, T, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        p.blocks_per_head, p.width_shift, p.width_mask);
    check("append_prompt");
}

void kv_bc5_tmu_gather_step(const Bc5TmuPools& p, const int32_t* page_table, const int32_t* ids,
                            const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                            uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    if (p.blocks_per_head * QK_BC5_TMU != (int) s.head_dim || p.k_texture == 0) {
        std::fprintf(stderr, "kv_bc5_tmu_gather_step: invalid pools/geometry\n");
        std::exit(1);
    }
    const dim3 grid((unsigned) max_ids, (unsigned) s.n_head_kv, 2u);
    bc5_gather_kernel<<<grid, (unsigned) s.head_dim, 0, (cudaStream_t) stream>>>(
        (cudaTextureObject_t) p.k_texture, (cudaTextureObject_t) p.v_texture, p.k_scale, p.v_scale,
        page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, p.blocks_per_head,
        p.width_shift, p.width_mask, k_scratch, v_scratch);
    check("gather_step");
}

}  // namespace strata::kernels

#else  // __HIPCC__: no CUDA block-compressed texture object path

namespace strata::kernels {
bool kv_bc5_tmu_create(Bc5TmuPools& p, int64_t, int, uint16_t*, uint16_t*, std::string& err) {
    p = Bc5TmuPools{};
    err = "bc5_tmu requires CUDA hardware texture units (not available on the HIP backend)";
    return false;
}
void kv_bc5_tmu_destroy(Bc5TmuPools& p) { p = Bc5TmuPools{}; }
void kv_bc5_tmu_clear(const Bc5TmuPools&, void*) {}
void kv_bc5_tmu_append_step(const Bc5TmuPools&, const int32_t*, const int32_t*, const float*, const float*,
                            const QsaShapes&, void*) {}
void kv_bc5_tmu_append_batch(const Bc5TmuPools&, const int32_t*, const int32_t*, const float*, const float*,
                             int64_t, const QsaShapes&, void*) {}
void kv_bc5_tmu_append_prompt(const Bc5TmuPools&, const int32_t*, int64_t, int64_t, const float*, const float*,
                              const QsaShapes&, void*) {}
void kv_bc5_tmu_gather_step(const Bc5TmuPools&, const int32_t*, const int32_t*, const int32_t*, int64_t,
                            const QsaShapes&, uint16_t*, uint16_t*, void*) {}
}  // namespace strata::kernels
#endif
