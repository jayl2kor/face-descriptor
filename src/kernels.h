#pragma once
#include <algorithm>
#include <cstddef>
#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace fd::kernels {
#if defined(__AVX2__) && defined(__FMA__)
using V = __m256;
inline V loadv(const float* p) {
    return _mm256_loadu_ps(p);
}
inline void storev(float* p, V v) {
    _mm256_storeu_ps(p, v);
}
inline V dup(float x) {
    return _mm256_set1_ps(x);
}
inline V madd(V a, V b, V c) {
    return _mm256_fmadd_ps(a, b, c);
}
inline V vmax(V a, V b) {
    return _mm256_max_ps(a, b);
}
inline V vmin(V a, V b) {
    return _mm256_min_ps(a, b);
}
constexpr const char* backend_name = "AVX2+FMA";
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
using V = float32x4_t;
inline V loadv(const float* p) {
    return vld1q_f32(p);
}
inline void storev(float* p, V v) {
    vst1q_f32(p, v);
}
inline V dup(float x) {
    return vdupq_n_f32(x);
}
inline V madd(V a, V b, V c) {
    return vmlaq_f32(c, a, b);
}
inline V vmax(V a, V b) {
    return vmaxq_f32(a, b);
}
inline V vmin(V a, V b) {
    return vminq_f32(a, b);
}
constexpr const char* backend_name = "NEON";
#elif defined(__SSE2__)
using V = __m128;
inline V loadv(const float* p) {
    return _mm_loadu_ps(p);
}
inline void storev(float* p, V v) {
    _mm_storeu_ps(p, v);
}
inline V dup(float x) {
    return _mm_set1_ps(x);
}
inline V madd(V a, V b, V c) {
    return _mm_add_ps(_mm_mul_ps(a, b), c);
}
inline V vmax(V a, V b) {
    return _mm_max_ps(a, b);
}
inline V vmin(V a, V b) {
    return _mm_min_ps(a, b);
}
constexpr const char* backend_name = "SSE2";
#else
using V = float;
inline V loadv(const float* p) {
    return *p;
}
inline void storev(float* p, V v) {
    *p = v;
}
inline V dup(float x) {
    return x;
}
inline V madd(V a, V b, V c) {
    return a * b + c;
}
inline V vmax(V a, V b) {
    return std::max(a, b);
}
inline V vmin(V a, V b) {
    return std::min(a, b);
}
constexpr const char* backend_name = "scalar";
#endif

constexpr int lanes = sizeof(V) / sizeof(float);
constexpr int groups = 16 / lanes;

// Four spatial positions share each weight vector in L1. No im2col buffer.
template <int I, int O, int P, bool residual>
inline void project(const float* src, float* dst, const float* bias, const float* weights) {
    constexpr int step = O == 8 ? 8 : 16;
    constexpr int groups = step / lanes;
    V sums[P][groups];
    for (int p = 0; p < P; ++p)
        for (int k = 0; k < groups; ++k)
            sums[p][k] = loadv(bias + k * lanes);
    for (int i = 0; i < I; ++i) {
        V w[groups];
        for (int k = 0; k < groups; ++k)
            w[k] = loadv(weights + step * i + k * lanes);
        for (int p = 0; p < P; ++p) {
            V s = dup(src[p * I + i]);
            for (int k = 0; k < groups; ++k)
                sums[p][k] = madd(s, w[k], sums[p][k]);
        }
    }
    for (int p = 0; p < P; ++p)
        for (int k = 0; k < groups; ++k) {
            float* d = dst + p * O + k * lanes;
            if constexpr (residual)
                sums[p][k] = madd(loadv(d), dup(1), sums[p][k]);
            storev(d, sums[p][k]);
        }
}

template <int I, int O, bool residual = false>
void pointwise(const float* src, float* dst, size_t pixels, const float*& m) {
    constexpr int step = O == 8 ? 8 : 16;
    const float* b = m;
    m += O;
    for (int c = 0; c < O; c += step) {
        size_t p = 0;
        for (; p < (pixels & ~size_t(3)); p += 4)
            project<I, O, 4, residual>(src + p * I, dst + p * O + c, b + c, m);
        for (; p < pixels; ++p)
            project<I, O, 1, residual>(src + p * I, dst + p * O + c, b + c, m);
        m += step * I;
    }
}

template <int C, bool relu> void spatial(const float* src, float* dst, int w, int h, const float*& m) {
    const float* bias = m;
    const float* kernel = m + C;
    m += 10 * C;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float* center = src + (y * w + x) * C;
            for (int c = 0; c < C; c += lanes) {
                V v = loadv(bias + c);
                if (x > 0 && y > 0 && x + 1 < w && y + 1 < h) {
                    for (int k = 0; k < 9; ++k)
                        v = madd(loadv(center + ((k / 3 - 1) * w + k % 3 - 1) * C + c),
                                 loadv(kernel + k * C + c), v);
                } else {
                    for (int dy = -(y > 0); dy <= (y + 1 < h); ++dy)
                        for (int dx = -(x > 0); dx <= (x + 1 < w); ++dx)
                            v = madd(loadv(center + (dy * w + dx) * C + c),
                                     loadv(kernel + ((dy + 1) * 3 + dx + 1) * C + c), v);
                }
                storev(dst + c, relu ? vmax(v, dup(0)) : v);
            }
            dst += C;
        }
    }
}

} // namespace fd::kernels
