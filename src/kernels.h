#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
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

inline V residual_add(V a, V b) {
    return madd(a, dup(1), b);
}
#if defined(FD_COMPILE_FP16)
#include "neon_half.h"
#endif
template <class T> using Vector = decltype(loadv(static_cast<const T*>(nullptr)));
template <class T> constexpr int vector_width = sizeof(Vector<T>) / sizeof(T);

// 3x3 stride-two input convolution. The caller clips missing taps at padded
// borders and moves the filter origin to the first valid row and column.
template <int P, bool relu, int channels = 3, class T>
inline void stem_stride2(const T* pixels, int pitch, T* out, const T* b, const T* m, int rows,
                         int taps) {
    using V = Vector<T>;
    constexpr int lanes = vector_width<T>;
    constexpr int groups = 16 / lanes;
    V sum[P][groups];
    for (int p = 0; p < P; ++p)
        for (int k = 0; k < groups; ++k)
            sum[p][k] = loadv(b + k * lanes);
    for (int dy = 0; dy < rows; ++dy) {
        const T* s = pixels + dy * pitch;
        int first = 0;
#if defined(FD_COMPILE_FP16)
        // RGB windows advance by six channels. Load eight of the nine taps
        // together and use lane FMAs in the original accumulation order.
        if constexpr (channels == 3 && P >= 3 && std::is_same_v<T, uint16_t>) {
            if (taps == 9) {
                accumulate<8, 6>(s, m + dy * 9 * 16, sum);
                first = 8;
            }
        }
#endif
        for (int i = first; i < taps; ++i) {
            V w[groups];
            for (int k = 0; k < groups; ++k)
                w[k] = loadv(m + (dy * 3 * channels + i) * 16 + k * lanes);
            for (int p = 0; p < P; ++p) {
                V v = dup(s[p * 2 * channels + i]);
                for (int k = 0; k < groups; ++k)
                    sum[p][k] = madd(v, w[k], sum[p][k]);
            }
        }
    }
    for (int p = 0; p < P; ++p)
        for (int k = 0; k < groups; ++k)
            storev(out + p * 16 + k * lanes, relu ? vmax(sum[p][k], dup(T{})) : sum[p][k]);
}

// Keep four input channels in one register on arm64. Each lane multiplies
// one packed filter in the same order as the scalar-channel path.
template <int I, int pitch, int P, int groups>
inline void accumulate(const float* src, const float* weights, V (&sums)[P][groups]) {
    constexpr int step = groups * lanes;
#if defined(__aarch64__) && defined(__ARM_NEON)
    static_assert(I % 4 == 0);
    for (int i = 0; i < I; i += 4) {
        V input[P];
        for (int p = 0; p < P; ++p)
            input[p] = loadv(src + p * pitch + i);
        auto apply = [&](auto lane) {
            for (int k = 0; k < groups; ++k) {
                V filter = loadv(weights + (i + lane) * step + k * lanes);
                for (int p = 0; p < P; ++p)
                    sums[p][k] = vfmaq_laneq_f32(sums[p][k], filter, input[p], decltype(lane)::value);
            }
        };
        apply(std::integral_constant<int, 0>{});
        apply(std::integral_constant<int, 1>{});
        apply(std::integral_constant<int, 2>{});
        apply(std::integral_constant<int, 3>{});
    }
#else
    for (int i = 0; i < I; ++i) {
        V w[groups];
        for (int k = 0; k < groups; ++k)
            w[k] = loadv(weights + step * i + k * lanes);
        for (int p = 0; p < P; ++p) {
            V s = dup(src[p * pitch + i]);
            for (int k = 0; k < groups; ++k)
                sums[p][k] = madd(s, w[k], sums[p][k]);
        }
    }
#endif
}

// Adjacent spatial positions share each weight vector in L1. No im2col buffer.
template <int I, int O, int P, bool residual, bool activate, class T>
inline void project(const T* src, T* dst, const T* bias, const T* weights,
                    [[maybe_unused]] const T* slopes) {
    using V = Vector<T>;
    constexpr int lanes = vector_width<T>;
    constexpr int step = O == 8 ? 8 : 16;
    constexpr int groups = step / lanes;
    V sums[P][groups];
    for (int p = 0; p < P; ++p)
        for (int k = 0; k < groups; ++k)
            sums[p][k] = loadv(bias + k * lanes);
    accumulate<I, I>(src, weights, sums);
    for (int p = 0; p < P; ++p)
        for (int k = 0; k < groups; ++k) {
            T* d = dst + p * O + k * lanes;
            if constexpr (residual)
                sums[p][k] = residual_add(loadv(d), sums[p][k]);
            V value = sums[p][k];
            if constexpr (activate)
                value = madd(vmin(dup(T{}), value), loadv(slopes + k * lanes), vmax(dup(T{}), value));
            storev(d, value);
        }
}

template <int I, int O, bool residual = false, bool activate = false, class T>
void pointwise(const T* src, T* dst, int pixels, const T*& m) {
    constexpr int lanes = vector_width<T>;
    constexpr int step = O == 8 ? 8 : 16;
    const T* b = m;
    m += O;
    for (int c = 0; c < O; c += step) {
        const T* slopes = activate ? b + O + I * O + c : nullptr;
        int p = 0;
        if constexpr ((I == 96 || I == 128) && O >= 16 && std::is_same_v<T, uint16_t>) {
            if constexpr (I == 96 && O == 96) {
                if (pixels == 25) {
                    project<I, O, 9, residual, activate>(src, dst + c, b + c, m, slopes);
                    p = 9;
                }
            }
            if (pixels == 9 || pixels == 36) {
                for (; p < pixels; p += 9)
                    project<I, O, 9, residual, activate>(src + p * I, dst + p * O + c, b + c, m, slopes);
                m += step * I;
                continue;
            }
        }
        if constexpr (O == 8 && lanes == 8)
            for (; p + 12 <= pixels; p += 12)
                project<I, O, 12, residual, activate>(src + p * I, dst + p * O + c, b + c, m, slopes);
        if constexpr (O == 8 && lanes >= 4)
            for (; p + 8 <= pixels; p += 8)
                project<I, O, 8, residual, activate>(src + p * I, dst + p * O + c, b + c, m, slopes);
        // ARM64 FP16 has register space for eight positions by two vectors.
        // Six positions leave room for broadcasts in the AVX register file.
        if constexpr (I >= 16 && O >= 16 && lanes == 8) {
            constexpr int tile = std::is_same_v<T, uint16_t> ? 8 : 6;
            // Finish eight remaining pixels as two groups of four. A
            // six-pixel group would read every filter twice more for the tail.
            int end = pixels - (pixels - p) % tile;
            if constexpr (tile == 6)
                if (pixels - end == 2 && end >= tile)
                    end -= tile;
            for (; p < end; p += tile)
                project<I, O, tile, residual, activate>(src + p * I, dst + p * O + c, b + c, m, slopes);
        }
        // The last 3x3 feature map has only nine locations. Consume its
        // three-pixel tail together instead of rereading the weights.
        if constexpr ((I == 96 || I == 128) && O >= 16 && lanes == 8 && std::is_same_v<T, float>) {
            if (pixels - p == 3) {
                project<I, O, 3, residual, activate>(src + p * I, dst + p * O + c, b + c, m, slopes);
                p += 3;
            }
        }
        const int tail = (pixels - p) % 4;
        for (; p < pixels - tail; p += 4)
            project<I, O, 4, residual, activate>(src + p * I, dst + p * O + c, b + c, m, slopes);
        for (int t = 0; t < tail; ++t)
            project<I, O, 1, residual, activate>(src + (p + t) * I, dst + (p + t) * O + c, b + c, m,
                                                 slopes);
        m += step * I;
    }
    if constexpr (activate)
        m += O;
}

// Three rows have C zeros on both sides. Width is a multiple of four.
template <int C, bool relu, class T>
inline void spatial_row(const T* const rows[3], T* dst, int w, const T* dw) {
    using V = Vector<T>;
    constexpr int lanes = vector_width<T>;
    for (int x = 0; x < w; x += 4)
        for (int j = 0; j < C; j += lanes) {
            V acc[4];
            for (auto& sum : acc)
                sum = loadv(dw + j);
            for (int k = 0; k < 9; ++k) {
                const V filter = loadv(dw + (k + 1) * C + j);
                const T* p = rows[k / 3] + (x + k % 3) * C + j;
                for (int t = 0; t < 4; ++t)
                    acc[t] = madd(loadv(p + t * C), filter, acc[t]);
            }
            for (int t = 0; t < 4; ++t)
                storev(dst + (x + t) * C + j, relu ? vmax(acc[t], dup(T{})) : acc[t]);
        }
}

// The producer fills each interior row before any overlapping output
// is written. The same border handling serves projections and plain copies.
template <int C, bool relu, class Fill, class T>
inline void stream_spatial(T* ring, T* dst, int w, int h, const T* dw, Fill fill,
                           const T* before = nullptr, const T* after = nullptr) {
    const int pitch = (w + 2) * C;
    T* rows[] = {ring, ring + pitch, ring + 2 * pitch};
    std::fill_n(ring, 3 * pitch, 0.f);
    if (before)
        std::copy_n(before, w * C, rows[0] + C);
    fill(0, rows[1] + C);
    for (int y = 0; y < h; ++y) {
        if (y + 1 < h)
            fill(y + 1, rows[2] + C);
        else if (after)
            std::copy_n(after, w * C, rows[2] + C);
        else
            std::fill_n(rows[2] + C, w * C, 0.f);
        spatial_row<C, relu>(rows, dst + y * w * C, w, dw);
        std::swap(rows[0], rows[1]);
        std::swap(rows[1], rows[2]);
    }
}

template <int C, bool relu, class T>
void spatial(const T* src, T* dst, int w, int h, const T*& m, int first = 0, int end = -1) {
    using V = Vector<T>;
    constexpr int lanes = vector_width<T>;
    const T* bias = m;
    const T* kernel = m + C;
    m += 10 * C;
    dst += first * w * C;
    for (int y = first; y < (end < 0 ? h : end); ++y) {
        for (int x = 0; x < w; ++x) {
            const T* center = src + (y * w + x) * C;
            if (x > 0 && y > 0 && x + 4 < w && y + 1 < h) {
                for (int c = 0; c < C; c += lanes) {
                    V v[4];
                    for (auto& a : v)
                        a = loadv(bias + c);
                    for (int k = 0; k < 9; ++k) {
                        const T* p = center + ((k / 3 - 1) * w + k % 3 - 1) * C + c;
                        V weight = loadv(kernel + k * C + c);
                        for (int t = 0; t < 4; ++t)
                            v[t] = madd(loadv(p + t * C), weight, v[t]);
                    }
                    for (int t = 0; t < 4; ++t)
                        storev(dst + t * C + c, relu ? vmax(v[t], dup(T{})) : v[t]);
                }
                x += 3;
                dst += 4 * C;
                continue;
            }
            for (int c = 0; c < C; c += lanes) {
                V v = loadv(bias + c);
                if (x > 0 && y > 0 && x + 1 < w && y + 1 < h) {
                    for (int k = 0; k < 9; ++k)
                        v = madd(loadv(center + ((k / 3 - 1) * w + k % 3 - 1) * C + c),
                                 loadv(kernel + k * C + c), v);
                } else {
                    // On small maps most positions touch an edge. Keep the
                    // row's three taps explicit so the centre is unconditional.
                    for (int dy = -(y > 0); dy <= (y + 1 < h); ++dy) {
                        const T* row = center + dy * w * C + c;
                        const T* filter = kernel + ((dy + 1) * 3 + 1) * C + c;
                        if (x > 0)
                            v = madd(loadv(row - C), loadv(filter - C), v);
                        v = madd(loadv(row), loadv(filter), v);
                        if (x + 1 < w)
                            v = madd(loadv(row + C), loadv(filter + C), v);
                    }
                }
                storev(dst + c, relu ? vmax(v, dup(T{})) : v);
            }
            dst += C;
        }
    }
}

} // namespace fd::kernels
