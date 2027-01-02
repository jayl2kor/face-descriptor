#include "attention.h"
#include "pipeline.h"
#include "pixel_batch.h"
#include <cstdio>
#include <vector>

namespace {
template <int N, int rows> bool regression() {
    // Dyadic coefficients and inputs give an exact independent scalar
    // reference, including the odd final row of the face head.
    constexpr uint16_t half[] = {0x0000, 0x3c00, 0xb800, 0x3800, 0xc000};
    constexpr float value[] = {0.f, 1.f, -.5f, .5f, -2.f};
    float input[N], actual[rows], expected[rows]{};
    std::vector<uint16_t> weights(rows * (N + 1));
    for (int k = 0; k < N; ++k)
        input[k] = float(k % 17 - 8) / 8;
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k <= N; ++k) {
            const int i = (r + k * (1 + r % 4)) % 5;
            weights[r * (N + 1) + k] = half[i];
            expected[r] += value[i] * (k ? input[k - 1] : 1.f);
        }
    }
    fd::mesh::attention::Network<float>::regress<N>(input, weights.data(), actual, rows);
    return std::equal(actual, actual + rows, expected);
}

// Reference reads one pixel at a time, including odd chroma boundaries.
void reference(const fd_image& im, float u, float v, float* bgr) {
    const int w = im.rotation % 180 ? im.height : im.width;
    const int h = im.rotation % 180 ? im.width : im.height;
    u = std::clamp(u, 0.f, float(w - 1));
    v = std::clamp(v, 0.f, float(h - 1));
    const int x = int(u), y = int(v);
    const int right = std::min(x + 1, w - 1), bottom = std::min(y + 1, h - 1);
    float a[3], b[3], c[3], d[3];
    fd::sample_pixel(im, x, y, a);
    fd::sample_pixel(im, right, y, b);
    fd::sample_pixel(im, x, bottom, c);
    fd::sample_pixel(im, right, bottom, d);
    for (int k = 0; k < 3; ++k) {
        const float top = a[k] + (b[k] - a[k]) * (u - x), low = c[k] + (d[k] - c[k]) * (u - x);
        bgr[k] = top + (low - top) * (v - y);
    }
}

template <int format> bool verify(int pad) {
    constexpr int w = 134, h = 142;
    constexpr int bytes = format < FD_BGRA ? 3 : format < FD_NV12 ? 4 : 1;
    int stride = bytes * w + pad, chroma = (format == FD_I420 ? w / 2 : w) + pad;
    // Leave no trailing padding after the last active row.
    std::vector<uint8_t> y(stride * h - pad), u(chroma * (h / 2) - pad), v(u.size());
    unsigned seed = 17;
    for (auto* plane : {&y, &u, &v})
        for (auto& item : *plane) {
            seed = seed * 1664525u + 1013904223u;
            item = static_cast<uint8_t>(seed >> 24);
        }
    fd_image im{{y.data(), u.data(), v.data()}, {stride, chroma, chroma}, w, h, format, 0};
    for (int rotation : {0, 90, 180, 270}) {
        im.rotation = rotation;
        const int rw = rotation % 180 ? h : w, rh = rotation % 180 ? w : h;
        for (const int edge : {96, 128, 160, 224, 320, 480}) {
            const auto t = fd::Transform::make({0, 0, rw, rh}, edge, false);
            std::vector<float> image(t.width * t.height * 3, -1.f);
            fd::preprocess(im, t, image.data());
            auto window = t;
            window.height /= 2;
            std::vector<float> halves(image.size(), -1.f);
            fd::preprocess(im, window, halves.data());
            window.top -= window.height;
            fd::preprocess(im, window, halves.data() + halves.size() / 2);
            if (image != halves)
                return false;
            for (int y = 0; y < t.height; ++y)
                for (int x = 0; x < t.width; ++x)
                    if (x < t.left || x >= t.left + t.scaled_w || y < t.top || y >= t.top + t.scaled_h)
                        for (int k = 0; k < 3; ++k)
                            if (image[(y * t.width + x) * 3 + k] != 0.f)
                                return false;
            for (int j = 0; j < t.scaled_h; ++j) {
                for (int i = 0; i < t.scaled_w; ++i) {
                    float bgr[3];
                    reference(im, (i + .5f) * rw / t.scaled_w - .5f, (j + .5f) * rh / t.scaled_h - .5f,
                              bgr);
                    const float* pixel = image.data() + ((j + t.top) * t.width + t.left + i) * 3;
                    for (int k = 0; k < 3; ++k)
                        if (std::abs(pixel[k] - bgr[k]) > 0.0001f)
                            return false;
                }
            }
        }
    }
    im.rotation = 0;
#if FD_VECTOR_PIXELS
    using namespace fd::pixel_batch;
    const float coords[8] = {-20.f, .5f, 1.125f, 2.625f, w - 3.25f, w - 1.75f, w - .5f, w + 10.f};
    for (int j = 0; j < 8; ++j) {
        for (int i = 0; i < 8; i += width) {
            F x{}, row{};
            float output[3 * width];
            for (int p = 0; p < width; ++p) {
                x[p] = coords[i + p];
                row[p] = coords[j] + (j >= 4 ? h - w : 0);
            }
            crop_group<format>(im, x, row, output);
            for (int p = 0; p < width; ++p) {
                float bgr[3];
                reference(im, x[p] - .5f, row[p] - .5f, bgr);
                for (int k = 0; k < 3; ++k)
                    if (std::abs(output[p * 3 + k] - bgr[2 - k] * (1.f / 255)) > 1e-6f)
                        return false;
            }
        }
    }
    im.strides[0] = INT_MAX;
    if (supported(im))
        return false;
#endif
    return true;
}
} // namespace

int main() {
    if (!regression<48, 5>() || !regression<128, 2>() || !regression<288, 5>() ||
        !regression<2048, 2>()) {
        std::fprintf(stderr, "Packed regression differs from the scalar result\n");
        return 1;
    }
    for (int pad : {0, 13}) {
        if (!verify<FD_BGR>(pad) || !verify<FD_RGB>(pad) || !verify<FD_BGRA>(pad) ||
            !verify<FD_RGBA>(pad) || !verify<FD_NV12>(pad) || !verify<FD_NV21>(pad) ||
            !verify<FD_I420>(pad)) {
            std::fprintf(stderr, "Pixel conversion differs from scalar interpolation (pad %d)\n", pad);
            return 1;
        }
    }
    return 0;
}
