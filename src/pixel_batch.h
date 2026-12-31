#pragma once
#include "fdsdk.h"
#include <climits>
#include <cstring>

// Work across output pixels, retaining integer BT.601 rounding and the
// saturation of each source pixel before bilinear interpolation.
#if (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 9)) &&                                     \
    (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__) && (defined(__SSE4_1__) || defined(__ARM_NEON))
#define FD_VECTOR_PIXELS 1
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace fd::pixel_batch {
#if defined(__AVX2__)
constexpr int width = 8;
#else
constexpr int width = 4;
#endif
using I = int __attribute__((vector_size(width * 4)));
using U = unsigned __attribute__((vector_size(width * 4)));
using F = float __attribute__((vector_size(width * 4)));

inline bool supported(const fd_image& im) {
    // The scalar fallback uses ptrdiff_t for unusually large plane offsets.
    if (im.strides[0] > INT_MAX / im.height)
        return false;
    if (im.format < FD_NV12)
        return true;
    if (im.strides[1] > INT_MAX / (im.height / 2))
        return false;
    return im.format != FD_I420 || im.strides[2] <= INT_MAX / (im.height / 2);
}

inline U gather(const uint8_t* row, I offsets) {
#if defined(__AVX2__)
    return (U)_mm256_i32gather_epi32(reinterpret_cast<const int*>(row), (__m256i)offsets, 1);
#else
    U result;
    for (int p = 0; p < width; ++p) {
        unsigned value;
        std::memcpy(&value, row + offsets[p], sizeof(value));
        result[p] = value;
    }
    return result;
#endif
}

inline I min_index(I index, int upper) {
    return index > upper ? I{} + upper : index;
}
inline F clamp(F coord, float upper) {
    coord = coord < 0.f ? F{} : coord;
    return coord > upper ? F{} + upper : coord;
}
inline F channel(I value) {
    value >>= 8;
    value = value < 0 ? I{} : value;
    value = value > 255 ? I{} + 255 : value;
    return __builtin_convertvector(value, F);
}
struct Colors {
    F r, g, b;
};
template <bool vu> inline Colors rgb(U y, U uv) {
    // Fold the input offsets into the integer bias, with the same
    // limited-range BT.601 saturation before bilinear interpolation.
    const I lum = (I)(y & 255u);
    const I yy = (lum < 16 ? I{} + 16 : lum) * 298 + (128 - 16 * 298);
    const I cb = (I)((uv >> (vu ? 8 : 0)) & 255u);
    const I cr = (I)((uv >> (vu ? 0 : 8)) & 255u);
    return {channel(yy + 409 * cr - 409 * 128), channel(yy - 100 * cb - 208 * cr + (100 + 208) * 128),
            channel(yy + 516 * cb - 516 * 128)};
}
inline Colors mix(Colors a, Colors b, F f) {
    return {a.r + (b.r - a.r) * f, a.g + (b.g - a.g) * f, a.b + (b.b - a.b) * f};
}

// pos is the left neighbor. The right neighbor may share a chroma pair.
// Slide each 4-byte load left at the right edge, never into padding or a new row.
struct Columns {
    I y, uv;
    U shift, left, right;
    Columns() = default;
    Columns(I pos, int w) {
        y = min_index(pos, w - 4);
        uv = y & ~1;
        shift = (U)((pos - y) * 8);
        left = (U)(((pos & ~1) - uv) * 8);
        right = (U)((((pos + 1) & ~1) - uv) * 8);
    }
    template <bool vu>
    Colors sample(const uint8_t* luma, const uint8_t* chroma, I yoff, I uvoff, F fx) const {
        const U yy = gather(luma, y + yoff) >> shift;
        const U cc = gather(chroma, uv + uvoff);
        return mix(rgb<vu>(yy, cc >> left), rgb<vu>(yy >> 8, cc >> right), fx);
    }
};

inline void store(float* dst, F a, F b, F c) {
#if defined(__ARM_NEON)
    float32x4x3_t triplets = {{a, b, c}};
    vst3q_f32(dst, triplets);
#else
    for (int i = 0; i < width; ++i) {
        dst[3 * i] = a[i];
        dst[3 * i + 1] = b[i];
        dst[3 * i + 2] = c[i];
    }
#endif
}

template <int format> inline Colors packed(U word) {
    constexpr bool rgb_order = format == FD_RGB || format == FD_RGBA;
    const auto first = __builtin_convertvector(word & 255u, F);
    const auto green = __builtin_convertvector((word >> 8) & 255u, F);
    const auto last = __builtin_convertvector((word >> 16) & 255u, F);
    return rgb_order ? Colors{first, green, last} : Colors{last, green, first};
}

template <int format> inline Colors sample_row(const fd_image& im, I i, I j, F fx) {
    const I yoff = j * im.strides[0];
    if constexpr (format < FD_NV12) {
        constexpr int bytes = format < FD_BGRA ? 3 : 4;
        const I x = i * bytes;
        const I right = min_index(x + bytes, im.width * bytes - 4);
        const U a = gather(im.planes[0], yoff + x);
        const U b = gather(im.planes[0], yoff + right) >> (U)((x + bytes - right) * 8);
        return mix(packed<format>(a), packed<format>(b), fx);
    } else if constexpr (format == FD_I420) {
        const I x = min_index(i, im.width - 4);
        const I c = min_index(i >> 1, im.width / 2 - 4);
        const U left = (U)(((i >> 1) - c) * 8), right = (U)((((i + 1) >> 1) - c) * 8);
        const U yy = gather(im.planes[0], yoff + x) >> (U)((i - x) * 8);
        const U cb = gather(im.planes[1], (j >> 1) * im.strides[1] + c);
        const U cr = gather(im.planes[2], (j >> 1) * im.strides[2] + c);
        const U uv0 = ((cb >> left) & 255u) | ((cr >> left) << 8);
        const U uv1 = ((cb >> right) & 255u) | ((cr >> right) << 8);
        return mix(rgb<false>(yy, uv0), rgb<false>(yy >> 8, uv1), fx);
    } else {
        return Columns(i, im.width)
            .sample<format == FD_NV21>(im.planes[0], im.planes[1], yoff, (j >> 1) * im.strides[1], fx);
    }
}

template <int format> inline void crop_group(const fd_image& im, F u, F v, float* dst) {
    u = clamp(u - 0.5f, float(im.width - 1));
    v = clamp(v - 0.5f, float(im.height - 1));
    // At the last column, use a horizontal weight of one. Both neighboring
    // colors are still exact integers at this point.
    const I i = min_index(__builtin_convertvector(u, I), im.width - 2);
    const I j = __builtin_convertvector(v, I);
    const F fx = u - __builtin_convertvector(i, F), fy = v - __builtin_convertvector(j, F);
    const auto a = sample_row<format>(im, i, j, fx);
    const auto b = sample_row<format>(im, i, min_index(j + 1, im.height - 1), fx);
    auto result = mix(a, b, fy);
    store(dst, result.r * (1.f / 255), result.g * (1.f / 255), result.b * (1.f / 255));
}
} // namespace fd::pixel_batch
#else
#define FD_VECTOR_PIXELS 0
#endif
