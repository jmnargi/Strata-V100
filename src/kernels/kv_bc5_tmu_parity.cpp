// src/kernels/kv_bc5_tmu_parity.cpp - parity tests for `--kv bc5_tmu` (hardware texture-unit BC5_SNORM KV).
//
// 1. Hardware TMU decode (tex2D<float2> via cudaResViewFormatSignedBlockCompressed5) vs the exact CPU encoder /
//    hardware-palette decoder, through a paged pool with a non-identity page table.
// 2. Step, batch and prompt appends all produce the same pool; gather returns the exact rotated values.
// 3. The bc5_tmu decode-attention readers (step, batch, slots, rows) agree with the FP16 readers over the same
//    hardware-decoded K/V values (FP16 rounding only), proving lane permutation, scale folding and GQA head mapping.
// 4. The bc5_tmu attention is CUDA-graph capturable and replays the same result.
//
// Synthetic, GPU, no model.  Exits 77 when there is no CUDA device (ctest SKIP_RETURN_CODE).
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_bc5_tmu.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}

template <typename T>
std::vector<T> fetch(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return h;
}

// -------- exact CPU reference encoder/decoder, matching the device and V100 hardware palette (e0 > e1) --------
int expand15(int e) {
    if (e == -128) e = -127;
    const int s = e < 0;
    const int m = s ? -e : e;
    const int r = (m << 8) + (m << 1) + (m >> 6);
    return s ? -r : r;
}

void palette_hw(int e0, int e1, float pal[8]) {
    if (e0 == -128) e0 = -127;
    if (e1 == -128) e1 = -127;
    const int a = expand15(e0), c = expand15(e1);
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

// Encode 128 rotated values into one BC5_TMU block (2 B scale + 4 x 16 B BC5_SNORM).
void encode_block_host(const float x[128], uint8_t out[64], uint16_t& scale_bits) {
    float amax = 0.0f;
    for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(x[i]));
    if (!(amax > 0.0f) || !std::isfinite(amax)) {
        scale_bits = 0;
        for (int sub = 0; sub < 4; ++sub) {
            std::memset(out + sub * 16, 0, 16);
            // BC5 zero block (e0=1, e1=0, every 3-bit index=1) in both channels.
            const uint64_t z = 0x2492492492490001ull;   // bytes: 01 00 49 92 24 49 92 24
            std::memcpy(out + sub * 16 + 0, &z, 8);
            std::memcpy(out + sub * 16 + 8, &z, 8);
        }
        return;
    }
    scale_bits = k::f16_from_f32(amax);
    const float sc = k::f32_from_f16(scale_bits);
    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    for (int sub = 0; sub < 4; ++sub) {
        uint64_t ch[2] = {0, 0};
        for (int c = 0; c < 2; ++c) {
            float nv[16];
            float vmin = 1.0f, vmax = -1.0f;
            for (int i = 0; i < 16; ++i) {
                nv[i] = std::max(-1.0f, std::min(1.0f, x[sub * 32 + c * 16 + i] * inv));
                vmin = std::min(vmin, nv[i]);
                vmax = std::max(vmax, nv[i]);
            }
            int e0 = (int) std::llround(vmax * 127.0f);
            int e1 = (int) std::llround(vmin * 127.0f);
            e0 = std::max(-127, std::min(127, e0));
            e1 = std::max(-127, std::min(127, e1));
            if (e0 <= e1) {
                if (e0 < 127) e0 = e1 + 1;
                else e1 = e0 - 1;
            }
            float pal[8];
            palette_hw(e0, e1, pal);
            uint64_t bits = (uint64_t) (uint8_t) (int8_t) e0 | ((uint64_t) (uint8_t) (int8_t) e1 << 8);
            for (int i = 0; i < 16; ++i) {
                float best_d = 1e30f;
                int best_k = 0;
                for (int kk = 0; kk < 8; ++kk) {
                    const float d = std::fabs(nv[i] - pal[kk]);
                    if (d < best_d) { best_d = d; best_k = kk; }
                }
                bits |= (uint64_t) (best_k & 7) << (16 + 3 * i);
            }
            ch[c] = bits;
        }
        std::memcpy(out + sub * 16 + 0, &ch[0], 8);
        std::memcpy(out + sub * 16 + 8, &ch[1], 8);
    }
}

// Decode exactly as the V100 TMU does for an 8-value (e0 > e1) block, scaled by the stored FP16 scale.
void decode_block_bytes_host(const uint8_t in[64], uint16_t scale_bits, float out[128]) {
    const float sc = k::f32_from_f16(scale_bits);
    for (int sub = 0; sub < 4; ++sub) {
        for (int c = 0; c < 2; ++c) {
            const uint8_t* p = in + sub * 16 + c * 8;
            const uint64_t bits = (uint64_t) p[0] | ((uint64_t) p[1] << 8) | ((uint64_t) p[2] << 16) |
                                  ((uint64_t) p[3] << 24) | ((uint64_t) p[4] << 32) | ((uint64_t) p[5] << 40) |
                                  ((uint64_t) p[6] << 48) | ((uint64_t) p[7] << 56);
            int e0 = (int) p[0]; if (e0 >= 128) e0 -= 256;
            int e1 = (int) p[1]; if (e1 >= 128) e1 -= 256;
            float pal[8];
            palette_hw(e0, e1, pal);
            for (int i = 0; i < 16; ++i) {
                const int kk = (int) ((bits >> (16 + 3 * i)) & 7);
                out[sub * 32 + c * 16 + i] = sc * pal[kk];
            }
        }
    }
}

// max|a - b| / max|b| and the absolute maximum difference, for attention outputs of different magnitude.
float rel_err(const std::vector<float>& a, const std::vector<float>& b, float& max_abs) {
    float mx = 0.0f, md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        md = std::max(md, std::fabs(a[i] - b[i]));
        mx = std::max(mx, std::fabs(b[i]));
    }
    max_abs = md;
    return mx > 0.0f ? md / mx : md;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("kv_bc5_tmu_parity: no CUDA device (skipped)\n");
        return 77;
    }
    std::printf("=== Running kv_bc5_tmu_parity ===\n");
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    k::QsaShapes s = k::qsa_real_shapes();
    s.page_size = 8;
    const int H = (int) s.n_head_kv;
    const int D = (int) s.head_dim;
    const int P = (int) s.page_size;
    const int pages = 4;
    const int cells = pages * P;   // 32
    const int bph = D / k::QK_BC5_TMU;
    if (bph <= 0 || bph * k::QK_BC5_TMU != D) {
        std::fprintf(stderr, "FAIL: geometry head_dim %d is not a multiple of %d\n", D, k::QK_BC5_TMU);
        return 1;
    }
    const int rows = pages * H * P;

    // Non-identity page table: logical page p maps to physical page table[p].
    std::vector<int32_t> table_h(pages);
    for (int i = 0; i < pages; ++i) table_h[i] = (i * 3 + 1) % pages;
    int32_t* d_table = dalloc<int32_t>(pages);
    ck(cudaMemcpy(d_table, table_h.data(), pages * sizeof(int32_t), cudaMemcpyHostToDevice), "table H2D");

    uint16_t* d_ks = dalloc<uint16_t>((size_t) rows * bph);
    uint16_t* d_vs = dalloc<uint16_t>((size_t) rows * bph);
    k::Bc5TmuPools pools;
    std::string err;
    if (!k::kv_bc5_tmu_create(pools, rows, bph, d_ks, d_vs, err)) {
        std::fprintf(stderr, "FAIL: kv_bc5_tmu_create: %s\n", err.c_str());
        return 1;
    }
    std::printf("[setup] BC5_SNORM texture pools created: rows=%d blocks=%lld (4.125 b/e)\n", rows,
                (long long) (rows * bph));
    k::kv_bc5_tmu_clear(pools, nullptr);
    ck(cudaDeviceSynchronize(), "clear");

    // Host data for every logical cell/head: rotated K and V.
    std::vector<float> K((size_t) cells * H * D), V((size_t) cells * H * D);
    for (auto& x : K) x = nd(rng);
    for (auto& x : V) x = nd(rng);

    // Append via all three entry points: positions 0..7 step, 8..15 batch, 16..31 prompt.
    std::vector<int32_t> step_h(k::kStepCount, 0);
    int32_t* d_step = dalloc<int32_t>(k::kStepCount);
    int32_t* d_steps = dalloc<int32_t>(8 * k::kStepCount);
    float* d_kcur = dalloc<float>((size_t) 8 * H * D);
    float* d_vcur = dalloc<float>((size_t) 8 * H * D);
    for (int pos = 0; pos < 8; ++pos) {
        step_h[k::kStepPos] = pos;
        step_h[k::kStepWidth] = 1;
        ck(cudaMemcpy(d_step, step_h.data(), step_h.size() * 4, cudaMemcpyHostToDevice), "step H2D");
        ck(cudaMemcpy(d_kcur, K.data() + (size_t) pos * H * D, (size_t) H * D * 4, cudaMemcpyHostToDevice), "Kcur");
        ck(cudaMemcpy(d_vcur, V.data() + (size_t) pos * H * D, (size_t) H * D * 4, cudaMemcpyHostToDevice), "Vcur");
        k::kv_bc5_tmu_append_step(pools, d_table, d_step, d_kcur, d_vcur, s, nullptr);
    }
    {
        std::vector<int32_t> steps_h(8 * k::kStepCount, 0);
        for (int t = 0; t < 8; ++t) {
            steps_h[t * k::kStepCount + k::kStepPos] = 8 + t;
            steps_h[t * k::kStepCount + k::kStepWidth] = 1;
        }
        ck(cudaMemcpy(d_steps, steps_h.data(), steps_h.size() * 4, cudaMemcpyHostToDevice), "steps H2D");
        ck(cudaMemcpy(d_kcur, K.data() + (size_t) 8 * H * D, (size_t) 8 * H * D * 4, cudaMemcpyHostToDevice), "Kbatch");
        ck(cudaMemcpy(d_vcur, V.data() + (size_t) 8 * H * D, (size_t) 8 * H * D * 4, cudaMemcpyHostToDevice), "Vbatch");
        k::kv_bc5_tmu_append_batch(pools, d_table, d_steps, d_kcur, d_vcur, 8, s, nullptr);
    }
    {
        float* d_kp = dalloc<float>((size_t) 16 * H * D);
        float* d_vp = dalloc<float>((size_t) 16 * H * D);
        ck(cudaMemcpy(d_kp, K.data() + (size_t) 16 * H * D, (size_t) 16 * H * D * 4, cudaMemcpyHostToDevice), "Kprompt");
        ck(cudaMemcpy(d_vp, V.data() + (size_t) 16 * H * D, (size_t) 16 * H * D * 4, cudaMemcpyHostToDevice), "Vprompt");
        k::kv_bc5_tmu_append_prompt(pools, d_table, 16, 16, d_kp, d_vp, s, nullptr);
        ck(cudaFree(d_kp), "free kp");
        ck(cudaFree(d_vp), "free vp");
    }
    ck(cudaDeviceSynchronize(), "appends");

    // [1] Gather every cell back through the hardware TMU and compare with the exact host encode+decode.
    std::printf("[1/4] Hardware TMU decode + paged layout vs exact host BC5 reference...\n");
    const int32_t* d_ids = dalloc<int32_t>(cells);
    std::vector<int32_t> ids_h(cells);
    for (int i = 0; i < cells; ++i) ids_h[i] = i;
    ck(cudaMemcpy((void*) d_ids, ids_h.data(), cells * 4, cudaMemcpyHostToDevice), "ids H2D");
    step_h[k::kStepPos] = 0;
    step_h[k::kStepWidth] = cells;
    ck(cudaMemcpy(d_step, step_h.data(), step_h.size() * 4, cudaMemcpyHostToDevice), "step width H2D");
    uint16_t* d_kout = dalloc<uint16_t>((size_t) cells * H * D);
    uint16_t* d_vout = dalloc<uint16_t>((size_t) cells * H * D);
    k::kv_bc5_tmu_gather_step(pools, d_table, d_ids, d_step, cells, s, d_kout, d_vout, nullptr);
    ck(cudaDeviceSynchronize(), "gather all");
    const std::vector<uint16_t> kout = fetch(d_kout, (size_t) cells * H * D);
    const std::vector<uint16_t> vout = fetch(d_vout, (size_t) cells * H * D);

    float max_err = 0.0f, max_qerr = 0.0f;
    for (int pos = 0; pos < cells; ++pos) {
        for (int h = 0; h < H; ++h) {
            for (int blk = 0; blk < bph; ++blk) {
                float refk[128], dec[128], orig[128];
                std::memcpy(orig, K.data() + ((size_t) pos * H + h) * D + blk * 128, 128 * 4);
                uint8_t ob[64];
                uint16_t sb = 0;
                encode_block_host(orig, ob, sb);
                decode_block_bytes_host(ob, sb, refk);
                for (int i = 0; i < 128; ++i) {
                    const float g = k::f32_from_f16(kout[((size_t) pos * H + h) * D + blk * 128 + i]);
                    const float r = k::f32_from_f16(k::f16_from_f32(refk[i]));
                    const float d = std::fabs(g - r);
                    max_err = std::max(max_err, d);
                    max_qerr = std::max(max_qerr, std::fabs(refk[i] - orig[i]));
                }
                const float* vorig = V.data() + ((size_t) pos * H + h) * D + blk * 128;
                encode_block_host(vorig, ob, sb);
                decode_block_bytes_host(ob, sb, dec);
                for (int i = 0; i < 128; ++i) {
                    const float g = k::f32_from_f16(vout[((size_t) pos * H + h) * D + blk * 128 + i]);
                    const float r = k::f32_from_f16(k::f16_from_f32(dec[i]));
                    const float d = std::fabs(g - r);
                    max_err = std::max(max_err, d);
                    max_qerr = std::max(max_qerr, std::fabs(dec[i] - vorig[i]));
                }
            }
        }
    }
    if (max_err > 2e-4f) {
        std::fprintf(stderr, "FAIL: hardware TMU gathered values deviate from host reference (max err %e)\n", max_err);
        ++g_fail;
    } else {
        std::printf("  -> hardware TMU gather matches host encode/decode (max err %.3e, quant err %.3e, OK)\n",
                    max_err, max_qerr);
    }

    // [2] Build FP16 pools holding the gathered (rotated) values for the comparison readers.
    std::printf("[2/4] Building FP16 reference pools from the hardware-decoded values...\n");
    std::vector<uint16_t> f16k_h((size_t) rows * D, 0), f16v_h((size_t) rows * D, 0);
    for (int pos = 0; pos < cells; ++pos) {
        const int page = table_h[pos / P];
        for (int h = 0; h < H; ++h) {
            const int row = (page * H + h) * P + (pos % P);
            std::memcpy(f16k_h.data() + (size_t) row * D, kout.data() + ((size_t) pos * H + h) * D, (size_t) D * 2);
            std::memcpy(f16v_h.data() + (size_t) row * D, vout.data() + ((size_t) pos * H + h) * D, (size_t) D * 2);
        }
    }
    uint16_t* d_f16k = dalloc<uint16_t>((size_t) rows * D);
    uint16_t* d_f16v = dalloc<uint16_t>((size_t) rows * D);
    ck(cudaMemcpy(d_f16k, f16k_h.data(), f16k_h.size() * 2, cudaMemcpyHostToDevice), "f16 K");
    ck(cudaMemcpy(d_f16v, f16v_h.data(), f16v_h.size() * 2, cudaMemcpyHostToDevice), "f16 V");
    k::QsaAttnPools p_bc5;
    p_bc5.page_table = d_table;
    p_bc5.k_bc5_tex = pools.k_texture;
    p_bc5.v_bc5_tex = pools.v_texture;
    p_bc5.k_bc5_scale = d_ks;
    p_bc5.v_bc5_scale = d_vs;
    p_bc5.bc5_width_shift = pools.width_shift;
    p_bc5.bc5_width_mask = pools.width_mask;
    k::QsaAttnPools p_f16;
    p_f16.page_table = d_table;
    p_f16.k_pool = d_f16k;
    p_f16.v_pool = d_f16v;

    // [3] Decode attention readers: bc5_tmu vs FP16 pools of the same rotated values.
    std::printf("[3/4] Attention readers (step, batch, slots, rows) vs FP16 pools...\n");
    const int n_q = 3;
    const int cap = 16;
    std::vector<float> q_h((size_t) n_q * s.n_head * D);
    for (auto& x : q_h) x = nd(rng);
    std::vector<int32_t> sel_h((size_t) n_q * cap, 0);
    std::vector<int32_t> st_h((size_t) n_q * k::kStepCount, 0);
    for (int z = 0; z < n_q; ++z) {
        // Sorted selection with a varying width (top-k returns ascending ids).
        const int width = 10 + z;
        for (int i = 0; i < width; ++i) sel_h[(size_t) z * cap + i] = (i * 3 + z) % cells;
        std::sort(sel_h.begin() + (size_t) z * cap, sel_h.begin() + (size_t) z * cap + width);
        st_h[(size_t) z * k::kStepCount + k::kStepWidth] = width;
        st_h[(size_t) z * k::kStepCount + k::kStepPos] = width - 1;
    }
    float* d_q = dalloc<float>(q_h.size());
    int32_t* d_sel = dalloc<int32_t>(sel_h.size());
    int32_t* d_st = dalloc<int32_t>(st_h.size());
    ck(cudaMemcpy(d_q, q_h.data(), q_h.size() * 4, cudaMemcpyHostToDevice), "q H2D");
    ck(cudaMemcpy(d_sel, sel_h.data(), sel_h.size() * 4, cudaMemcpyHostToDevice), "sel H2D");
    ck(cudaMemcpy(d_st, st_h.data(), st_h.size() * 4, cudaMemcpyHostToDevice), "st H2D");
    const uint64_t scratch_floats = k::qsa_decode_attn_scratch_floats(cap, s);
    float* d_scr = dalloc<float>((size_t) scratch_floats * n_q);
    float* d_att_bc5 = dalloc<float>((size_t) n_q * s.n_head * D);
    float* d_att_f16 = dalloc<float>((size_t) n_q * s.n_head * D);

    // Step (one query).
    k::qsa_decode_attn_step(d_q, p_bc5, d_sel, d_st, cap, s, d_scr, d_att_bc5, nullptr);
    k::qsa_decode_attn_step(d_q, p_f16, d_sel, d_st, cap, s, d_scr, d_att_f16, nullptr);
    ck(cudaDeviceSynchronize(), "step attn");
    {
        const std::vector<float> a = fetch(d_att_bc5, (size_t) s.n_head * D);
        const std::vector<float> b = fetch(d_att_f16, (size_t) s.n_head * D);
        float md = 0;
        const float re = rel_err(a, b, md);
        std::printf("  step: rel %.3e abs %.3e\n", re, md);
        if (!(re < 5e-3f) || !std::isfinite(re)) { std::fprintf(stderr, "FAIL: step attention mismatch\n"); ++g_fail; }
    }
    // Batch (n_q queries).
    k::qsa_decode_attn_batch(d_q, p_bc5, d_sel, d_st, cap, s, d_scr, d_att_bc5, n_q, nullptr);
    k::qsa_decode_attn_batch(d_q, p_f16, d_sel, d_st, cap, s, d_scr, d_att_f16, n_q, nullptr);
    ck(cudaDeviceSynchronize(), "batch attn");
    std::vector<float> att_bc5_batch, att_f16_batch;
    {
        att_bc5_batch = fetch(d_att_bc5, (size_t) n_q * s.n_head * D);
        att_f16_batch = fetch(d_att_f16, (size_t) n_q * s.n_head * D);
        float md = 0;
        const float re = rel_err(att_bc5_batch, att_f16_batch, md);
        std::printf("  batch: rel %.3e abs %.3e\n", re, md);
        if (!(re < 5e-3f) || !std::isfinite(re)) { std::fprintf(stderr, "FAIL: batch attention mismatch\n"); ++g_fail; }
    }
    // Slots (two queries, own pools - same pool copied twice).
    {
        k::QsaAttnSlotPools sl_bc5, sl_f16;
        for (int z = 0; z < 2; ++z) { sl_bc5.p[z] = p_bc5; sl_f16.p[z] = p_f16; }
        float* d_att_slots = dalloc<float>((size_t) 2 * s.n_head * D);
        if (!k::qsa_decode_attn_slots(d_q, sl_bc5, d_sel, d_st, cap, s, d_scr, d_att_slots, 2, nullptr)) {
            std::fprintf(stderr, "FAIL: slots dispatcher refused bc5_tmu\n");
            ++g_fail;
        }
        ck(cudaDeviceSynchronize(), "slots attn");
        const std::vector<float> a = fetch(d_att_slots, (size_t) 2 * s.n_head * D);
        float md = 0;
        const float re = rel_err(a, std::vector<float>(att_f16_batch.begin(), att_f16_batch.begin() + (size_t) 2 * s.n_head * D), md);
        std::printf("  slots: rel %.3e abs %.3e\n", re, md);
        if (!(re < 5e-3f) || !std::isfinite(re)) { std::fprintf(stderr, "FAIL: slots attention mismatch\n"); ++g_fail; }
        ck(cudaFree(d_att_slots), "free slots");
    }
    // Batch rows (two queries, own rows).
    {
        k::QsaAttnPoolsRows rw_bc5, rw_f16;
        rw_bc5.n = 2; rw_f16.n = 2;
        for (int z = 0; z < 2; ++z) { rw_bc5.p[z] = p_bc5; rw_f16.p[z] = p_f16; }
        float* d_att_rows = dalloc<float>((size_t) 2 * s.n_head * D);
        k::qsa_decode_attn_batch_rows(d_q, rw_bc5, d_sel, d_st, cap, s, d_scr, d_att_rows, 2, nullptr);
        ck(cudaDeviceSynchronize(), "rows attn");
        const std::vector<float> a = fetch(d_att_rows, (size_t) 2 * s.n_head * D);
        float md = 0;
        const float re = rel_err(a, std::vector<float>(att_f16_batch.begin(), att_f16_batch.begin() + (size_t) 2 * s.n_head * D), md);
        std::printf("  rows: rel %.3e abs %.3e\n", re, md);
        if (!(re < 5e-3f) || !std::isfinite(re)) { std::fprintf(stderr, "FAIL: rows attention mismatch\n"); ++g_fail; }
        ck(cudaFree(d_att_rows), "free rows");
    }

    // [4] CUDA Graph capture/replay of the bc5_tmu attention step.
    std::printf("[4/4] CUDA Graph capture/replay...\n");
    {
        cudaStream_t gs = nullptr;
        ck(cudaStreamCreate(&gs), "stream create");
        float* d_att_g = dalloc<float>((size_t) s.n_head * D);
        ck(cudaMemsetAsync(d_att_g, 0, (size_t) s.n_head * D * 4, gs), "zero");
        cudaGraph_t graph = nullptr;
        ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal), "begin capture");
        k::qsa_decode_attn_step(d_q, p_bc5, d_sel, d_st, cap, s, d_scr, d_att_g, gs);
        ck(cudaStreamEndCapture(gs, &graph), "end capture");
        cudaGraphExec_t exec = nullptr;
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
        ck(cudaGraphLaunch(exec, gs), "launch graph");
        ck(cudaStreamSynchronize(gs), "sync graph");
        const std::vector<float> a = fetch(d_att_g, (size_t) s.n_head * D);
        float md = 0;
        const float re = rel_err(a, std::vector<float>(att_bc5_batch.begin(), att_bc5_batch.begin() + (size_t) s.n_head * D), md);
        std::printf("  graph replay vs eager: rel %.3e abs %.3e\n", re, md);
        if (!(re < 1e-6f) || !std::isfinite(re)) { std::fprintf(stderr, "FAIL: graph replay mismatch\n"); ++g_fail; }
        ck(cudaGraphExecDestroy(exec), "destroy exec");
        ck(cudaGraphDestroy(graph), "destroy graph");
        ck(cudaStreamDestroy(gs), "destroy stream");
        ck(cudaFree(d_att_g), "free graph att");
    }

    k::kv_bc5_tmu_destroy(pools);
    std::printf("=== %s ===\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
