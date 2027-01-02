#include "arm_features.h"
#include "attention.h"
#include "model_io.h"
#include "pixel_batch.h"

#if defined(__AVX2__) && defined(__GNUC__) && !defined(__F16C__)
#include <cpuid.h>
#endif
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>
#include <system_error>

namespace fd::mesh {
constexpr size_t params = 754951;
constexpr size_t head_offset = hot_count + 3 * last_stage_count;
static_assert(head_offset + 567 * 513 == params);
constexpr float degrees = 57.295779513f;

bool unpack(fd::ModelReader& model, float* hot, uint16_t* half, uint16_t* tail, size_t weights,
            size_t count) {
    const auto finite = [](uint16_t x) { return (x & 0x7c00) != 0x7c00; };
    if (half) {
        if (!model.read(half, weights * sizeof(*half)) || !std::all_of(half, half + weights, finite))
            return false;
    } else if (!model.half(hot, weights))
        return false;
    return model.read(tail, count * sizeof(*tail)) && model.complete() &&
           std::all_of(tail, tail + count, finite);
}

#if defined(__AVX2__) && defined(__GNUC__) && !defined(__F16C__)
static bool has_f16c() {
    static const bool enabled = [] {
        unsigned a, b, c, d;
        return __get_cpuid(1, &a, &b, &c, &d) && (c & bit_F16C);
    }();
    return enabled;
}

__attribute__((target("f16c"))) void widen_f16c(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; i += 8)
        storev(dst + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
}
#endif

void widen(const uint16_t* src, float* dst, size_t n) {
    size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; i + 4 <= n; i += 4)
        vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src + i))));
#elif defined(__AVX2__) && defined(__F16C__)
    for (; i + 8 <= n; i += 8)
        storev(dst + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
#elif defined(__AVX2__) && defined(__GNUC__)
    if (has_f16c()) {
        i = n & ~size_t(7);
        widen_f16c(src, dst, i);
    }
#endif
    // Decode finite values exactly, including signed zero and subnormals.
    for (; i < n; ++i) {
        const uint32_t mag = src[i] & 0x7fff;
        uint32_t bits = (mag << 13) + (112u << 23);
        float v;
        std::memcpy(&v, &bits, sizeof(v));
        if (mag < 1024)
            v = float(mag) * 0x1p-24f;
        dst[i] = (src[i] & 0x8000) ? -v : v;
    }
}

// GCC otherwise vectorizes across rows and has to transpose each dot product.
// Keep the existing 16 independent, separately rounded sums and reduction order.
#if defined(__AVX2__) && defined(__FMA__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
float dense(const float* features, const float* w, float bias) {
#if defined(__AVX2__) && defined(__FMA__) && defined(__clang__)
#pragma clang fp contract(off)
#endif
    float acc[16] = {};
#if defined(__AVX2__) && defined(__FMA__) && defined(__GNUC__)
    __m256 a = _mm256_setzero_ps(), b = a;
    for (int k = 0; k < 512; k += 16) {
        a = _mm256_add_ps(a, _mm256_mul_ps(loadv(features + k), loadv(w + k)));
        b = _mm256_add_ps(b, _mm256_mul_ps(loadv(features + k + 8), loadv(w + k + 8)));
    }
    storev(acc, a);
    storev(acc + 8, b);
#else
    for (int k = 0; k < 512; k += 16)
        for (int i = 0; i < 16; ++i)
            acc[i] += features[k + i] * w[k + i];
#endif
    for (float v : acc)
        bias += v;
    return bias;
}

#if FD_VECTOR_PIXELS
template <int format>
void crop_pixels(const fd_image& im, const Roi& roi, float* dst, int begin, int end) {
    using namespace fd::pixel_batch;
    F index{};
    for (int i = 0; i < width; ++i)
        index[i] = i - (roi.side * 0.5f - 0.5f);
    for (int y = begin; y < end; ++y) {
        const float v = y - (roi.side * 0.5f - 0.5f);
        for (int x = 0; x < roi.side; x += width, dst += 3 * width) {
            const F u = index + float(x);
            crop_group<format>(im, roi.cx + roi.scale * (u * roi.cosine - v * roi.sine),
                               roi.cy + roi.scale * (u * roi.sine + v * roi.cosine), dst);
        }
    }
}
#endif

void crop(const fd_image& source, const Roi& roi, float* dst, int begin, int end) {
    fd_image im = source;
#if FD_VECTOR_PIXELS
    if (fd::pixel_batch::supported(im)) {
        switch (im.format) {
        case FD_BGR:
            return crop_pixels<FD_BGR>(im, roi, dst, begin, end);
        case FD_RGB:
            return crop_pixels<FD_RGB>(im, roi, dst, begin, end);
        case FD_BGRA:
            return crop_pixels<FD_BGRA>(im, roi, dst, begin, end);
        case FD_RGBA:
            return crop_pixels<FD_RGBA>(im, roi, dst, begin, end);
        case FD_NV12:
            return crop_pixels<FD_NV12>(im, roi, dst, begin, end);
        case FD_NV21:
            return crop_pixels<FD_NV21>(im, roi, dst, begin, end);
        case FD_I420:
            return crop_pixels<FD_I420>(im, roi, dst, begin, end);
        }
    }
#endif
    // The eye vector already includes sensor orientation.
    im.rotation = 0;
    for (int y = begin; y < end; ++y) {
        for (int x = 0; x < roi.side; ++x, dst += 3) {
            float u, v;
            roi.project(x + 0.5f, y + 0.5f, u, v);
            u = std::clamp(u - 0.5f, 0.f, float(im.width - 1));
            v = std::clamp(v - 0.5f, 0.f, float(im.height - 1));
            int i = int(u), j = int(v), i1 = std::min(i + 1, im.width - 1),
                j1 = std::min(j + 1, im.height - 1);
            float l[3], r[3], a[3], b[3];
            fd::sample_pixel(im, i, j, l);
            fd::sample_pixel(im, i1, j, r);
            fd::sample_pixel(im, i, j1, a);
            fd::sample_pixel(im, i1, j1, b);
            for (int c = 0; c < 3; ++c) {
                float top = l[c] + (r[c] - l[c]) * (u - i), bottom = a[c] + (b[c] - a[c]) * (u - i);
                dst[2 - c] = (top + (bottom - top) * (v - j)) * (1.f / 255);
            }
        }
    }
}

namespace attention {
#if (defined(__aarch64__) && defined(__ARM_NEON)) ||                                                    \
    (defined(__AVX2__) && defined(__FMA__) && (defined(__GNUC__) || defined(__F16C__)))
#if defined(__AVX2__) && !defined(__F16C__)
__attribute__((target("f16c")))
#endif
static int
packed_dot(const float* input, const uint16_t* weights, float* output, int rows, int n) {
    // Consume binary16 weights directly and reuse each input vector for two
    // outputs. Preserve the 16 FP32 partial sums and their reduction order.
    constexpr int groups = 16 / lanes;
    const int stride = n + 1;
    int row = 0;
    for (; row + 2 <= rows; row += 2, weights += 2 * stride) {
        V acc[2][groups]{};
        for (int i = 0; i < n; i += 16) {
            for (int g = 0; g < groups; ++g) {
                const int k = i + g * lanes;
                const V x = loadv(input + k);
                for (int r = 0; r < 2; ++r) {
                    const auto* w = weights + r * stride + 1 + k;
#if defined(__aarch64__)
                    const V v = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w)));
#else
                    const V v = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w)));
#endif
                    acc[r][g] = madd(x, v, acc[r][g]);
                }
            }
        }
        for (int r = 0; r < 2; ++r) {
            float partial[16];
            for (int g = 0; g < groups; ++g)
                storev(partial + g * lanes, acc[r][g]);
#if defined(__aarch64__)
            __fp16 bias;
            std::memcpy(&bias, weights + r * stride, sizeof(bias));
            float sum = bias;
#else
            float sum = _cvtsh_ss(weights[r * stride]);
#endif
            for (float v : partial)
                sum += v;
            output[row + r] = sum;
        }
    }
    return row;
}

int regress_pairs(const float* input, const uint16_t* weights, float* output, int rows, int n) {
#if defined(__AVX2__) && !defined(__F16C__)
    if (!has_f16c())
        return 0;
#endif
    return packed_dot(input, weights, output, rows, n);
}
#else
int regress_pairs(const float*, const uint16_t*, float*, int, int) {
    return 0;
}
#endif

#if FD_VECTOR_PIXELS
// A single gather supplies both Y neighbours. When the entire rotated
// square fits, the rightmost four-byte fetch stays within the same row.
template <int format, bool interior = false>
void luma_pixels(const fd_image& im, const Roi& roi, float* dst, int begin, int end, int side) {
    using namespace fd::pixel_batch;
    F index{};
    for (int i = 0; i < width; ++i)
        index[i] = i - (side - 1) * .5f;
    for (int y = begin; y < end; ++y) {
        const float v = y - (side - 1) * .5f;
        for (int x = 0; x < side; x += width, dst += width) {
            const F u = index + float(x);
            F px = roi.cx + roi.scale * (u * roi.cosine - v * roi.sine) - 0.5f;
            F py = roi.cy + roi.scale * (u * roi.sine + v * roi.cosine) - 0.5f;
            if constexpr (!interior) {
                px = clamp(px, float(im.width - 1));
                py = clamp(py, float(im.height - 1));
            }
            I i = __builtin_convertvector(px, I);
            if constexpr (!interior)
                i = min_index(i, im.width - 2);
            const I j = __builtin_convertvector(py, I);
            const F fx = px - __builtin_convertvector(i, F), fy = py - __builtin_convertvector(j, F);
            auto sample = [&](I row) {
                const I off = row * im.strides[0];
                F a, b;
                if constexpr (format == FD_NV12) {
                    const I start = interior ? i : min_index(i, im.width - 4);
                    const U pair = gather(im.planes[0], off + start) >> (U)((i - start) * 8);
                    a = __builtin_convertvector(pair & 255u, F);
                    b = __builtin_convertvector((pair >> 8) & 255u, F);
                } else {
                    constexpr int bytes = format < FD_BGRA ? 3 : 4;
                    auto value = [](U p) {
                        constexpr bool rgb = format == FD_RGB || format == FD_RGBA;
                        U sum = (p & 255u) * (rgb ? 77u : 29u) + ((p >> 8) & 255u) * 150u +
                                ((p >> 16) & 255u) * (rgb ? 29u : 77u);
                        return __builtin_convertvector(sum, F);
                    };
                    const I left = i * bytes;
                    const I right = interior || bytes == 4
                                        ? left + bytes
                                        : min_index(left + bytes, bytes * im.width - 4);
                    a = value(gather(im.planes[0], off + left));
                    b = value(gather(im.planes[0], off + right) >> (U)((left + bytes - right) * 8));
                }
                return a + (b - a) * fx;
            };
            const F a = sample(j), b = sample(interior ? j + 1 : min_index(j + 1, im.height - 1));
            F value = a + (b - a) * fy;
            if constexpr (format == FD_NV12)
                value = clamp((value - 16.f) * (1.f / 219), 1.f);
            else
                value *= 1.f / (255 * 256);
            std::memcpy(dst, &value, sizeof(value));
        }
    }
}
#endif

void crop_luma(const fd_image& im, const Roi& roi, float* dst, int begin, int end, int side) {
#if FD_VECTOR_PIXELS
    if (fd::pixel_batch::supported(im)) {
        const float radius = (side - 1) * .5f * roi.scale * (std::abs(roi.cosine) + std::abs(roi.sine));
        if (roi.cx >= radius + 1 && roi.cy >= radius + 1 && roi.cx + radius <= im.width - 4 &&
            roi.cy + radius <= im.height - 2) {
            if (im.format >= FD_NV12)
                return luma_pixels<FD_NV12, true>(im, roi, dst, begin, end, side);
            if (im.format == FD_RGBA)
                return luma_pixels<FD_RGBA, true>(im, roi, dst, begin, end, side);
        }
        switch (im.format) {
        case FD_RGBA:
            return luma_pixels<FD_RGBA>(im, roi, dst, begin, end, side);
        case FD_BGRA:
            return luma_pixels<FD_BGRA>(im, roi, dst, begin, end, side);
        case FD_RGB:
            return luma_pixels<FD_RGB>(im, roi, dst, begin, end, side);
        case FD_BGR:
            return luma_pixels<FD_BGR>(im, roi, dst, begin, end, side);
        default:
            return luma_pixels<FD_NV12>(im, roi, dst, begin, end, side);
        }
    }
#endif
    const bool yuv = im.format >= FD_NV12;
    const int bytes = yuv ? 1 : (im.format < FD_BGRA ? 3 : 4);
    const bool rgb = im.format == FD_RGBA || im.format == FD_RGB;
    auto sample = [&](int i, int j) -> float {
        const auto* p = im.planes[0] + ptrdiff_t(j) * im.strides[0] + i * bytes;
        if (yuv)
            return p[0];
        return p[rgb ? 0 : 2] * 77 + p[1] * 150 + p[rgb ? 2 : 0] * 29;
    };
    for (int y = begin; y < end; ++y)
        for (int x = 0; x < side; ++x) {
            float u, v;
            const float offset = (192 - side) / 2 + .5f;
            roi.project(x + offset, y + offset, u, v);
            u = std::clamp(u - .5f, 0.f, float(im.width - 1));
            v = std::clamp(v - .5f, 0.f, float(im.height - 1));
            const int i = std::min(int(u), im.width - 2), j = int(v), k = std::min(j + 1, im.height - 1);
            auto row = [&](int r) {
                float a = sample(i, r);
                return a + (sample(i + 1, r) - a) * (u - i);
            };
            float a = row(j), value = a + (row(k) - a) * (v - j);
            *dst++ =
                yuv ? std::clamp((value - 16.f) * (1.f / 219), 0.f, 1.f) : value * (1.f / (255 * 256));
        }
}
} // namespace attention

struct Vec3 {
    float x, y, z;
    Vec3 cross(Vec3 b) const { return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x}; }
    bool normalize() {
        float n = std::sqrt(x * x + y * y + z * z);
        if (!(n > 1e-4f))
            return false;
        x /= n;
        y /= n;
        z /= n;
        return true;
    }
};

void pose(const Roi& roi, const float* z, fd_landmark_result& out) {
    const float* p = out.points;
    auto axis = [&](int l, int r, int d) {
        return Vec3{p[2 * r] - p[2 * l], p[2 * r + 1] - p[2 * l + 1], (z[d + 1] - z[d]) * roi.scale};
    };
    Vec3 eyes = axis(45, 57, 0), cheeks = axis(1, 21, 2), vertical = axis(23, 11, 4);
    if (!eyes.normalize() || !cheeks.normalize() || !vertical.normalize())
        return;
    Vec3 right{eyes.x + cheeks.x, eyes.y + cheeks.y, eyes.z + cheeks.z};
    if (!right.normalize())
        return;
    Vec3 normal = right.cross(vertical);
    if (!normal.normalize())
        return;
    vertical = normal.cross(right);
    out.yaw = std::asin(std::clamp(-right.z, -1.f, 1.f)) * degrees;
    out.pitch = std::atan2(vertical.z, normal.z) * degrees;
    out.roll = std::atan2(right.y, right.x) * degrees;
    out.pose_valid = 1;
}

// The compact model uses twelve shared ReLU features on a 15x11 eye grid.
// Fold contrast normalization into the first layer after accumulation.
static void iris_residual(const uint8_t* values, int total, const float* weights, float* iris, float ux,
                          float uy) {
    constexpr int n = attention::iris_pixels, hidden = attention::iris_hidden;
    const float mean = float(total) / n;
    float z[hidden]{}, energy = 0;
    for (int i = 0; i < n; ++i) {
        const float sample = values[i] - mean;
        energy += sample * sample;
        for (int k = 0; k < hidden; ++k)
            z[k] += sample * weights[i * hidden + k];
    }
    const float contrast = std::sqrt(energy / n);
    const float gain = 1.f / (contrast + 9.f);
    const float* bias = weights + n * hidden;
    const float* head = bias + hidden;
    float dx = head[2 * hidden], dy = head[2 * hidden + 1];
    for (int k = 0; k < hidden; ++k) {
        const float feature = std::max(0.f, z[k] * gain + bias[k]);
        dx += feature * head[2 * k];
        dy += feature * head[2 * k + 1];
    }
    // Suppress offsets on nearly uniform patches. A grid interval is
    // 4% of the eye width, with at most two intervals in either direction.
    const float confidence = std::min(1.f, contrast * .125f);
    const float u = std::clamp(dx, -2.f, 2.f) * confidence;
    const float v = std::clamp(dy, -2.f, 2.f) * confidence;
    iris[0] += u * ux - v * uy;
    iris[1] += u * uy + v * ux;
}

// Recenter each Lite iris on details lost during downsampling.
// The small sampling grid follows the eye corners in the original image.
template <bool learned, bool compact = false>
static void refine_irises(const fd_image& im, float* points, [[maybe_unused]] const uint16_t* filter) {
    constexpr int rx = learned ? attention::iris_radius_x : 4, ry = attention::iris_radius_y;
    constexpr int n = (2 * rx + 1) * (2 * ry + 1);
    constexpr int size = compact ? attention::iris_mlp : 2 * n;
    [[maybe_unused]] float weights[size];
    if constexpr (learned)
        widen(filter, weights, size);
    const int step = im.format < FD_BGRA ? 3 : im.format < FD_NV12 ? 4 : 1;
    for (int eye = 0; eye < 2; ++eye) {
        const float* lid = points + 2 * (45 + 8 * eye);
        float* iris = points + 2 * (104 + eye);
        const float ux = .04f * (lid[8] - lid[0]), uy = .04f * (lid[9] - lid[1]);
        const float margin = std::max(rx, ry) * (std::abs(ux) + std::abs(uy)) + 1;
        if (!(ux * ux + uy * uy >= .1f && iris[0] >= margin && iris[1] >= margin &&
              iris[0] + margin < im.width && iris[1] + margin < im.height))
            continue;
        uint8_t values[n];
        int total = 0, k = 0;
        for (int j = -ry; j <= ry; ++j) {
            const float cx = iris[0] - j * uy, cy = iris[1] + j * ux;
            for (int i = -rx; i <= rx; ++i) {
                const int x = int(cx + i * ux), y = int(cy + i * uy);
                const auto* p = im.planes[0] + ptrdiff_t(y) * im.strides[0] + x * step;
                values[k] = p[step > 1];
                total += values[k++];
            }
        }
        if constexpr (compact) {
            iris_residual(values, total, weights, iris, ux, uy);
            continue;
        } else if constexpr (learned) {
            // A shared pair of linear filters predicts offsets in eye-width
            // units. Center and damp the contrast before applying either axis.
            const float level = float(total) / n + 8.f;
            float dark[n], sum = 0;
            for (int i = 0; i < n; ++i) {
                dark[i] = std::max(0.f, level - values[i]);
                sum += dark[i];
            }
            const float mean = sum / n;
            float energy = 0, dx = 0, dy = 0;
            for (int i = 0; i < n; ++i) {
                const float v = dark[i] - mean;
                energy += v * v;
                dx += weights[i] * v;
                dy += weights[n + i] * v;
            }
            // Bound the correction to two grid intervals in each direction.
            const float scale = 25.f / (std::sqrt(energy / n) + 9.f);
            const float u = std::clamp(dx * scale, -2.f, 2.f);
            const float v = std::clamp(dy * scale, -2.f, 2.f);
            iris[0] += u * ux - v * uy;
            iris[1] += u * uy + v * ux;
            continue;
        }
        // Uniform neighborhoods give a zero correction. The positive floor
        // in the denominator damps noisy changes in low contrast.
        const int level = total / n + 20;
        int sum = n * 2, dx = 0, dy = 0;
        k = 0;
        for (int j = -ry; j <= ry; ++j)
            for (int i = -rx; i <= rx; ++i) {
                const int w = std::max(0, level - values[k++]);
                sum += w;
                dx += i * w;
                dy += j * w;
            }
        const float u = float(dx) / sum, v = .5f * dy / sum;
        iris[0] += u * ux - v * uy;
        iris[1] += u * uy + v * ux;
    }
}
} // namespace fd::mesh

using namespace fd::mesh;
struct fd_mesh {
    std::unique_ptr<float[]> weights;
    std::unique_ptr<uint16_t[]> half;
    std::unique_ptr<uint16_t[]> tail;
    bool compact = false, mono = false, close_up = false, lite = false;
    bool programmed = false, lite64 = false;
    size_t weights_count() const {
        if (lite64)
            return attention::lite64_features;
        if (programmed)
            return attention::lite_features - attention::programmed_removed;
        return lite       ? attention::lite_features
               : close_up ? attention::near_features
               : mono     ? attention::mono_features
               : compact  ? attention::features
                          : hot_count;
    }
    size_t tail_count() const {
        if (lite64)
            return attention::lite64_outputs;
        if (programmed)
            return attention::programmed_outputs;
        return close_up  ? attention::near_outputs
               : mono    ? attention::mono_outputs
               : compact ? attention::outputs
                         : params - hot_count;
    }
    std::shared_ptr<fd::Arena> arena;
    std::unique_ptr<fd::Workers> pool;
    ~fd_mesh() {
        if (arena && pool && arena->pair == pool.get())
            arena->pair = nullptr;
    }

    size_t workspace_size() const {
        if (lite64)
            return attention::lite64_workspace / (half ? 2 : 1);
        return workspace_floats;
    }

    float* workspace(int index = 0) const { return arena->begin() + index * workspace_size(); }

    void float_features(const fd_image& image, const Roi& roi, float* a, fd::Workers* pair) const {
        Features<float>::run(image, roi, a, weights.get(), pair);
        // At 8x8 and below the input fits in 16x16x128 floats. Use the
        // released part of the plane for just one stage's coefficients.
        constexpr size_t small_plane = 16 * 16 * 128;
        constexpr size_t offset = small_plane + 8 * 8 * 64;
        static_assert(offset + last_stage_count <= workspace_floats);
        const uint16_t* src = tail.get();
        for (int side : {8, 4, 2}) {
            widen(src, a + offset, last_stage_count);
            const float* m = a + offset;
            Features<float>::stage<128, 128>(a, a + small_plane, side, 5, m);
            assert(m == a + offset + last_stage_count);
            src += last_stage_count;
        }
        assert(src == tail.get() + head_offset - hot_count);
    }

    void forward(const fd_image& image, const Roi& roi, int count, fd_landmark_result& out, float* a,
                 bool split) const {
        auto* pair = split ? pool.get() : nullptr;
#ifdef FD_ARM_FP16
        if (half)
            half_features(image, roi, a, half.get(), tail.get(), pair);
        else
#endif
            float_features(image, roi, a, pair);
        // Keep the presence, landmark and pose regressions in FP32.
        const uint16_t* src = tail.get() + head_offset - hot_count;
        widen(src, a + 512, 513 + 566);
        const float* m = a + 512;
        out.presence = 1.f / (1.f + std::exp(-dense(a, m + 1, m[0])));
        if (!(out.presence >= 0.5f))
            return;
        m += 513;
        const uint16_t* matrix = src + 513 + 566;
        float* rows = a + 2048;
        for (int start = 0; start < count; start += 8) {
            const int n = std::min(8, count - start);
            widen(matrix + start * 1024, rows, n * 1024);
            for (int j = 0; j < n; ++j) {
                const int i = start + j;
                float x = dense(a, rows + j * 1024, m[i * 2]);
                float y = dense(a, rows + j * 1024 + 512, m[i * 2 + 1]);
                roi.project(x, y, out.points[i * 2], out.points[i * 2 + 1]);
            }
        }
        widen(matrix + 560 * 512, rows, 6 * 512);
        float z[6];
        for (int i = 0; i < 6; ++i)
            z[i] = dense(a, rows + i * 512, m[560 + i]);
        out.count = count;
        pose(roi, z, out);
    }

    void evaluate(const fd_image& image, const fd_face& f, int count, fd_landmark_result& out,
                  float* scratch, bool single = false) const {
        const float angle = std::atan2(f.points[3] - f.points[1], f.points[2] - f.points[0]);
        const int side = compact ? 192 : 256;
        Roi roi{f.x + f.width / 2, f.y + f.height / 2, 1.5f * std::max(f.width, f.height) / side,
                std::cos(angle),   std::sin(angle),    side};
        // The programmed model was calibrated on tighter face windows.
        // Keep the original 192px coordinate frame for pose and projection.
        if (programmed)
            roi.scale *= .88f;
        const bool split = single && pool && pool->pair();
        if (compact) {
            auto* pair = split ? pool.get() : nullptr;
            auto infer = [&] {
#ifdef FD_ARM_FP16
                if (half)
                    return attention::run_half(image, roi, out, scratch, half.get(), tail.get(), pair,
                                               mono, fd_mesh_input_size(this), programmed);
#endif
                if (lite64)
                    return attention::Network<float, attention::lite64_side>::run(
                        image, roi, out, scratch, weights.get(), tail.get(), pair, true, true);
                if (lite)
                    return attention::Network<float, attention::lite_side>::run(
                        image, roi, out, scratch, weights.get(), tail.get(), pair, true, programmed);
                if (close_up)
                    return attention::Network<float, attention::near_side>::run(
                        image, roi, out, scratch, weights.get(), tail.get(), pair, true);
                attention::Network<float>::run(image, roi, out, scratch, weights.get(), tail.get(), pair,
                                               mono);
            };
            infer();
            // Retry once, keeping the same presence threshold. A small
            // detection may contain too much background. For a close-up
            // with unreliable eye alignment, the eye-to-mouth axis gives
            // a second roll estimate with an alternate crop.
            if (!out.count && (close_up || roi.scale < 1.f)) {
                const float span = std::max(f.width, f.height);
                if (close_up && roi.scale >= 1.f) {
                    const auto* p = f.points;
                    const float dx = (p[6] + p[8] - p[0] - p[2]) * .5f;
                    const float dy = (p[7] + p[9] - p[1] - p[3]) * .5f;
                    const float length = std::hypot(dx, dy);
                    if (length > .1f * span && length < span) {
                        roi.cosine = dy / length;
                        roi.sine = -dx / length;
                    }
                    roi.scale = 1.35f * span / side;
                } else {
                    roi.scale = 1.15f * span / side;
                }
                infer();
            }
            if (lite && out.count == 106) {
                if (lite64)
                    refine_irises<true, true>(image, out.points, tail.get() + attention::iris_filter);
                else if (programmed)
                    refine_irises<true>(image, out.points, tail.get() + attention::iris_filter);
                else
                    refine_irises<false>(image, out.points, nullptr);
            }
            return;
        }
        forward(image, roi, count, out, scratch, split);
    }
};

namespace {
bool valid_face(const fd_face& f, const fd_image& im) {
    return f.x >= 0 && f.y >= 0 && f.width > 0 && f.height > 0 && f.x + f.width <= im.width + 1 &&
           f.y + f.height <= im.height + 1 && std::isfinite(f.points[3] - f.points[1]) &&
           std::isfinite(f.points[2] - f.points[0]);
}
bool valid_count(int count) {
    return count == 106 || count == 240 || count == 280;
}
} // namespace

extern "C" {
int fd_mesh_create(const char* path, fd_mesh** out) {
    return fd_mesh_create_workers(path, 1, out);
}
static int create_mesh(fd_engine* engine, const char* path, int workers, fd_mesh** out) {
    if (!out)
        return FD_INVALID;
    *out = nullptr;
    if (!path || workers < 1 || workers > FD_CAPACITY)
        return FD_INVALID;
    try {
        std::unique_ptr<fd_mesh> mesh(new fd_mesh);
        fd::ModelReader model(path);
        mesh->lite64 = model.type("FDSL0306");
        mesh->programmed = mesh->lite64 || model.type("FDSL0206");
        mesh->lite = mesh->programmed || model.type("FDSL0106");
        mesh->close_up = mesh->lite || model.type("FDNA0106");
        mesh->mono = mesh->close_up || model.type("FDWY0106");
        mesh->compact = mesh->mono || model.type("FDMA0106");
        if (!mesh->compact && !model.type("FDM20002"))
            return FD_MODEL_ERROR;
        mesh->tail.reset(new uint16_t[mesh->tail_count()]);
        if (fd::use_half())
            mesh->half.reset(new uint16_t[mesh->weights_count()]);
        else
            mesh->weights.reset(new float[mesh->weights_count()]);
        if (!unpack(model, mesh->weights.get(), mesh->half.get(), mesh->tail.get(),
                    mesh->weights_count(), mesh->tail_count()))
            return FD_MODEL_ERROR;
        if (mesh->mono) {
            const auto* end = mesh->tail.get() + mesh->tail_count();
            if (std::any_of(end - attention::face_rows, end,
                            [](uint16_t row) { return row >= attention::unique_rows; }))
                return FD_MODEL_ERROR;
        }
        const size_t needed = mesh->workspace_size() * workers;
        mesh->arena =
            engine ? fd::share_arena(engine, needed, workers == 2) : std::make_shared<fd::Arena>();
        if (!mesh->arena)
            return FD_INVALID;
        if (!engine)
            mesh->arena->reserve(needed);
        if (workers > 1) {
            mesh->pool.reset(new fd::Workers);
            mesh->pool->start(workers - 1);
            if (engine && workers == 2)
                mesh->arena->pair = mesh->pool.get();
        }
        *out = mesh.release();
        return FD_OK;
    } catch (const std::bad_alloc&) {
        return FD_NO_MEMORY;
    } catch (const std::system_error&) {
        return FD_NO_MEMORY;
    }
}
int fd_mesh_create_workers(const char* path, int workers, fd_mesh** out) {
    return create_mesh(nullptr, path, workers, out);
}
int fd_mesh_create_for_engine(fd_engine* engine, const char* path, int workers, fd_mesh** out) {
    if (!engine) {
        if (out)
            *out = nullptr;
        return FD_INVALID;
    }
    return create_mesh(engine, path, workers, out);
}
void fd_mesh_destroy(fd_mesh* mesh) {
    delete mesh;
}
int fd_mesh_input_size(const fd_mesh* mesh) {
    if (mesh && mesh->lite64)
        return attention::lite64_side;
    if (mesh && mesh->lite)
        return attention::lite_side;
    return mesh ? (mesh->close_up ? attention::near_side : mesh->compact ? 192 : 256) : 0;
}
const char* fd_mesh_model_name(const fd_mesh* mesh) {
    if (!mesh)
        return "none";
    return mesh->lite64     ? "LITE_64"
           : mesh->lite     ? "LITE_80"
           : mesh->close_up ? "NEAR_112"
           : mesh->mono     ? "WSP_192"
           : mesh->compact  ? "FAST_192"
                            : "STANDARD_256";
}
size_t fd_mesh_memory_bytes(const fd_mesh* mesh) {
    if (!mesh)
        return 0;
    const auto* p = mesh->pool.get();
    const size_t hot = mesh->weights_count() * (mesh->half ? sizeof(uint16_t) : sizeof(float));
    return sizeof(fd_mesh) + hot + mesh->tail_count() * sizeof(uint16_t) + mesh->arena->bytes() +
           (p ? p->bytes() : 0);
}
int fd_landmarks(fd_mesh* mesh, const fd_image* im, const fd_face* f, int count,
                 fd_landmark_result* out) {
    if (!out)
        return FD_INVALID;
    *out = {};
    if (!mesh || !im || !f || !fd::valid_image(*im) || !valid_count(count) ||
        (mesh->compact && count != 106) || !valid_face(*f, *im))
        return FD_INVALID;
    mesh->evaluate(*im, *f, count, *out, mesh->workspace(), true);
    return FD_OK;
}
int fd_landmarks_batch(fd_mesh* mesh, const fd_image* im, const fd_face* faces, int n, int count,
                       fd_landmark_result* out) {
    if (n < 0 || n > FD_CAPACITY || (n && !out))
        return FD_INVALID;
    if (n)
        std::fill_n(out, n, fd_landmark_result{});
    if (!mesh || !im || !fd::valid_image(*im) || !valid_count(count) ||
        (mesh->compact && count != 106) || (n && !faces))
        return FD_INVALID;
    for (int i = 0; i < n; ++i)
        if (faces[i].source == FD_PREDICTED || !valid_face(faces[i], *im))
            return FD_INVALID;
    if (mesh->pool && n > 1) {
        std::atomic<int> next{0};
        mesh->pool->run([&](int lane) {
            float* work = mesh->workspace(lane);
            for (;;) {
                const int i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= n)
                    return;
                mesh->evaluate(*im, faces[i], count, out[i], work);
            }
        });
    } else
        for (int i = 0; i < n; ++i)
            mesh->evaluate(*im, faces[i], count, out[i], mesh->workspace(), n == 1);
    return FD_OK;
}
}
