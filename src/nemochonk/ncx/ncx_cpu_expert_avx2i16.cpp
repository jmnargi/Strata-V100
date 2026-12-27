// ncx_cpu_expert_avx2i16.cpp - AVX2 int16-activation row kernels for CPUs without AVX-512/VNNI.
// Activations are quantised per 64-block to int16 (~1e-5 relative error, 256x finer than the int8
// path) and weights are decoded to int16 in registers; vpmaddwd accumulates 16 products per
// instruction. Same QAct layout as ncx_cpu_expert_avx2q.cpp with int16_t entries:
//   S2_E8P: 8 (idx,sign) pairs -> 8 u64 table rows of magnitudes 0..4; sign applied to activations
//   S3_K:   q in 0..7 -> (2q - 7) with half the superblock scale (bias absorbed into weights)
//   MXFP4:  32 E2M1 nibbles -> interleaved int16 LUT (-12..12), even/odd halves
#include "ncx_cpu_expert_impl.hpp"

#include <immintrin.h>

namespace ncx::cpux {

namespace {

inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

inline float sb_eff(const uint8_t* sb, int j) {
    const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(sb[0] | (sb[1] << 8))));
    return D * ((float)sb[2 + j] * (1.0f / 255.0f));
}

inline __m256i pair128(__m128i lo8, __m128i hi8) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_cvtepu8_epi16(lo8)),
                                   _mm_cvtepu8_epi16(hi8), 1);
}

inline __m128i signs8(uint8_t sb, __m128i bits) {
    return _mm_cmpeq_epi8(_mm_and_si128(_mm_set1_epi8((char)sb), bits), bits);
}
inline __m256i pair128_s(__m128i lo8, __m128i hi8) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_cvtepi8_epi16(lo8)),
                                   _mm_cvtepi8_epi16(hi8), 1);
}

inline __m256i e8p_half_dp(__m256i m8, __m256i s8, const int16_t* xq) {
    const __m256i mL = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(m8));
    const __m256i mH = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(m8, 1));
    const __m256i sL = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(s8));
    const __m256i sH = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(s8, 1));
    const __m256i xL = _mm256_loadu_si256((const __m256i*)(xq + 0));
    const __m256i xH = _mm256_loadu_si256((const __m256i*)(xq + 16));
    return _mm256_add_epi32(
        _mm256_madd_epi16(mL, _mm256_sub_epi16(_mm256_xor_si256(xL, sL), sL)),
        _mm256_madd_epi16(mH, _mm256_sub_epi16(_mm256_xor_si256(xH, sH), sH)));
}

inline float row_e8p_i16(const Tables& T, const uint8_t* rowp, int nsb, const int16_t* xq, const float* d) {
    const uint64_t* t64 = reinterpret_cast<const uint64_t*>(T.e8p_raw);
    const __m256i bits = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    const __m256i shA = _mm256_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3,
                                         5, 5, 5, 5, 5, 5, 5, 5, 7, 7, 7, 7, 7, 7, 7, 7);
    const __m256i shB = _mm256_setr_epi8(9, 9, 9, 9, 9, 9, 9, 9, 11, 11, 11, 11, 11, 11, 11, 11,
                                         13, 13, 13, 13, 13, 13, 13, 13, 15, 15, 15, 15, 15, 15, 15, 15);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = rowp + (size_t)s * 70;
        for (int j = 0; j < 4; ++j) {
            const uint8_t* q = sb + 6 + 16 * j;
            uint64_t w0, w1;
            std::memcpy(&w0, q, 8);
            std::memcpy(&w1, q + 8, 8);
            const __m256i mA = _mm256_setr_epi64x((long long)t64[w0 & 0xFF], (long long)t64[(w0 >> 16) & 0xFF],
                                                  (long long)t64[(w0 >> 32) & 0xFF], (long long)t64[(w0 >> 48) & 0xFF]);
            const __m256i mB = _mm256_setr_epi64x((long long)t64[w1 & 0xFF], (long long)t64[(w1 >> 16) & 0xFF],
                                                  (long long)t64[(w1 >> 32) & 0xFF], (long long)t64[(w1 >> 48) & 0xFF]);
            const __m256i p = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)q));
            const __m256i sA = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(p, shA), bits), bits);
            const __m256i sB = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(p, shB), bits), bits);
            const int sub = 4 * s + j;
            const __m256i dp = _mm256_add_epi32(e8p_half_dp(mA, sA, xq + 64 * sub),
                                                e8p_half_dp(mB, sB, xq + 64 * sub + 32));
            const __m256 sc = _mm256_set1_ps(sb_eff(sb, j) * d[sub]);
            if (j & 1) acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), sc, acc1);
            else acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), sc, acc0);
        }
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

inline __m256i s3_w16(__m128i q) {
    return _mm256_sub_epi16(_mm256_slli_epi16(_mm256_cvtepu8_epi16(q), 1), _mm256_set1_epi16(7));
}

inline float row_s3_i16(const uint8_t* rowp, int nsb, const int16_t* xq, const float* d) {
    const __m128i m3 = _mm_set1_epi8(3), m4 = _mm_set1_epi8(4), m15 = _mm_set1_epi8(15);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = rowp + (size_t)s * 102;
        for (int j = 0; j < 4; ++j) {
            const __m128i L = _mm_loadu_si128((const __m128i*)(sb + 6 + 16 * j));
            const __m128i H = _mm_loadl_epi64((const __m128i*)(sb + 70 + 8 * j));
            const __m128i N = _mm_unpacklo_epi8(_mm_and_si128(H, m15), _mm_and_si128(_mm_srli_epi16(H, 4), m15));
            const __m128i q0 = _mm_or_si128(_mm_and_si128(L, m3), _mm_and_si128(_mm_slli_epi16(N, 2), m4));
            const __m128i q1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(L, 2), m3), _mm_and_si128(_mm_slli_epi16(N, 1), m4));
            const __m128i q2 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(L, 4), m3), _mm_and_si128(N, m4));
            const __m128i q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(L, 6), m3), _mm_and_si128(_mm_srli_epi16(N, 1), m4));
            const __m256i qa = _mm256_set_m128i(q1, q0), qb = _mm256_set_m128i(q3, q2);
            const __m256i wa0 = s3_w16(_mm256_castsi256_si128(qa));
            const __m256i wa1 = s3_w16(_mm256_extracti128_si256(qa, 1));
            const __m256i wb0 = s3_w16(_mm256_castsi256_si128(qb));
            const __m256i wb1 = s3_w16(_mm256_extracti128_si256(qb, 1));
            const int sub = 4 * s + j;
            const __m256i dp = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_madd_epi16(wa0, _mm256_loadu_si256((const __m256i*)(xq + 64 * sub))),
                                 _mm256_madd_epi16(wa1, _mm256_loadu_si256((const __m256i*)(xq + 64 * sub + 16)))),
                _mm256_add_epi32(_mm256_madd_epi16(wb0, _mm256_loadu_si256((const __m256i*)(xq + 64 * sub + 32))),
                                 _mm256_madd_epi16(wb1, _mm256_loadu_si256((const __m256i*)(xq + 64 * sub + 48)))));
            const __m256 sc = _mm256_set1_ps(0.5f * sb_eff(sb, j) * d[sub]);
            if (j & 1) acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), sc, acc1);
            else acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), sc, acc0);
        }
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

inline float row_mx_i16(const Tables& T, const uint8_t* w, const uint8_t* sc, int K, const int16_t* xq, const float* d) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m15 = _mm_set1_epi8(15);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int c = 0; c < (K >> 5); ++c) {
        const __m128i raw = _mm_loadu_si128((const __m128i*)(w + 16 * c));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m15));                      // even elements
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m15));  // odd elements
        // qmx holds even elements in the first 16 int16 lanes, odd elements in the last 16 (same as W).
        const __m256i wl = pair128_s(lo, _mm_srli_si128(lo, 8));
        const __m256i wh = pair128_s(hi, _mm_srli_si128(hi, 8));
        const __m256i dp = _mm256_add_epi32(
            _mm256_madd_epi16(wl, _mm256_loadu_si256((const __m256i*)(xq + 32 * c))),
            _mm256_madd_epi16(wh, _mm256_loadu_si256((const __m256i*)(xq + 32 * c + 16))));
        const __m256 s = _mm256_set1_ps(T.mx_half[sc[c]] * d[c >> 1]);
        if (c & 1) acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), s, acc1);
        else acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), s, acc0);
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

}  // namespace

void rows_dot_q16_avx2(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                       const QAct& q, float* out) {
    const int16_t* qn = reinterpret_cast<const int16_t*>(q.qn);
    if (code == DC_MX && (K & 63) == 0) {
        const size_t rb = (size_t)(K >> 1), sbn = (size_t)(K >> 5);
        const uint8_t* scb = base + (size_t)rows * rb;
        for (int i = 0; i < nrows; ++i) {
            const int r = r0 + i;
            out[i] = row_mx_i16(T, base + (size_t)r * rb, scb + (size_t)r * sbn, K, reinterpret_cast<const int16_t*>(q.qmx), q.d);
        }
        return;
    }
    if ((code == DC_E8P || code == DC_S3) && (K & 255) == 0) {
        const int nsb = K >> 8;
        const size_t rowb = (size_t)nsb * (size_t)sb_bytes(code);
        for (int i = 0; i < nrows; ++i) {
            const uint8_t* rowp = base + (size_t)(r0 + i) * rowb;
            out[i] = code == DC_E8P ? row_e8p_i16(T, rowp, nsb, qn, q.d)
                                    : row_s3_i16(rowp, nsb, reinterpret_cast<const int16_t*>(q.qs3), q.d);
        }
        return;
    }
    rows_dot_avx2(T, code, base, rows, K, r0, nrows, x, out);
}

}  // namespace ncx::cpux
