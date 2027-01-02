#include "attention.h"
#include "yunet_layers.h"

namespace fd {
void narrow(const float* src, uint16_t* dst, size_t n) {
    assert(n % 8 == 0);
    for (size_t i = 0; i < n; i += 8) {
        const auto a = vcvt_f16_f32(vld1q_f32(src + i));
        const auto b = vcvt_f16_f32(vld1q_f32(src + i + 4));
        storev(dst + i, vcombine_f16(a, b));
    }
}

static void expand(const uint16_t* src, float* dst, size_t n) {
    assert(n % 8 == 0);
    for (size_t i = 0; i < n; i += 8) {
        const auto f = loadv(src + i);
        vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(f)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(f)));
    }
}

Heads half_scan(const uint16_t* weights, float* memory, int w, int h) {
    const int n = w * h;
    auto* a = reinterpret_cast<uint16_t*>(memory);
    narrow(memory + n, a + n, n);
    const auto* scores = DetectorLayers<uint16_t>::scan(a, weights, w, h);
    expand(scores, memory + n, n / 4);
    return {{memory + n, nullptr, nullptr}};
}

static Heads decode_planes(float* memory, int n) {
    // Decode and NMS stay in FP32. Write past the three live half planes.
    const auto* a = reinterpret_cast<const uint16_t*>(memory);
    float* out = memory + n;
    expand(a, out, n / 4);
    expand(a + n, out + n / 4, n / 16);
    expand(a + n + n / 4, out + n / 4 + n / 16, n / 64);
    return {{out, out + n / 4, out + n / 4 + n / 16}};
}

Heads half_detector_serial(RemainingRows& input, const uint16_t* weights, float* memory,
                           [[maybe_unused]] size_t capacity) {
    using Layers = DetectorLayers<uint16_t>;
    const int w = input.window.width, h = input.window.height, n = w * h;
    auto* a = reinterpret_cast<uint16_t*>(memory);
    // Place conversion scratch after the half image. The shared mesh
    // arena can usually hold a full RGB input at the 96px preset.
    const int rgb_size = 3 * n;
    float* rgb = memory + rgb_size / 2;
    const size_t available = capacity - rgb_size / 2;
    const int bands = available >= size_t(rgb_size) ? 1 : available >= size_t(rgb_size / 2) ? 2 : 4;
    assert(size_t(rgb_size / 2 + rgb_size / bands) <= capacity);
    auto part = input;
    part.window.height = h / bands;
    input.elapsed_ms = 0;
    for (int i = 0; i < bands; ++i) {
        part.load(rgb);
        input.elapsed_ms += part.elapsed_ms;
        narrow(rgb, a + i * (rgb_size / bands), rgb_size / bands);
        part.window.top -= part.window.height;
    }
    const auto* m = Layers::backbone(a, weights, w, h, nullptr);
    Layers::pyramid(a, m, w, h);
    return decode_planes(memory, n);
}

Heads half_detector(RemainingRows& input, const uint16_t* weights, float* memory, size_t stride,
                    Workers& workers) {
    using Layers = DetectorLayers<uint16_t>;
    const int w = input.window.width, h = input.window.height;
    const int height = h / 2 + halo;
    const int n = w * h;
    double prep[2]{};
    PairBarrier barrier;
    auto* a = reinterpret_cast<uint16_t*>(memory);
    workers.run([&](int lane) {
        auto part = input;
        part.window.height = height / 4;
        part.window.top -= lane * (h / 2 - halo);
        auto* start = memory + lane * stride;
        auto* pixels = reinterpret_cast<uint16_t*>(start);
        // Expand only a quarter of the input at a time. The converted band
        // and temporary RGB rows fit in the original float workspace.
        float* rgb = start + w * height * 3 / 2;
        const int quarter = w * height * 3 / 4;
        assert(rgb + quarter <= start + stride);
        for (int i = 0; i < 4; ++i) {
            part.load(rgb);
            prep[lane] += part.elapsed_ms;
            narrow(rgb, pixels + i * quarter, quarter);
            part.window.top -= height / 4;
        }
        const auto* next = Layers::stem(pixels, weights, w, height, nullptr);
        Layers::finish_bands(a, stride * 2, next, w, h, {lane, &barrier});
    });
    input.elapsed_ms = std::max(prep[0], prep[1]);
    return decode_planes(memory, n);
}
} // namespace fd

namespace fd::mesh {
void crop(const fd_image& im, const Roi& roi, uint16_t* dst, int begin, int end) {
    // Preserve the input sampling and BT.601 rounding of the float path.
    const int row = roi.side * 3;
    alignas(64) float pixels[3 * 256 * 3];
    assert(end - begin <= 3);
    crop(im, roi, pixels, begin, end);
    narrow(pixels, dst, (end - begin) * row);
}

void half_features(const fd_image& im, const Roi& roi, float* work, const uint16_t* weights,
                   const uint16_t* tail, Workers* pair) {
    // Run the small stages directly from the stored half coefficients.
    // Only the 2x2x128 vector feeding the dense output heads needs expanding.
    constexpr size_t output = 2 * 2 * 128;
    static_assert(output * 2 <= workspace_floats);
    auto* a = reinterpret_cast<uint16_t*>(work + output);
    Features<uint16_t>::run(im, roi, a, weights, pair);
    const uint16_t* m = tail;
    for (int side : {8, 4, 2})
        Features<uint16_t>::stage<128, 128>(a, a + 16 * 16 * 128, side, 5, m);
    assert(m == tail + 3 * last_stage_count);
    expand(a, work, output);
}

void attention::crop_luma(const fd_image& im, const Roi& roi, uint16_t* dst, int begin, int end,
                          int side) {
    alignas(64) float pixels[luma_side * 3];
    assert(end - begin <= 3);
    crop_luma(im, roi, pixels, begin, end, side);
    narrow(pixels, dst, (end - begin) * side);
}

void attention::run_half(const fd_image& im, const Roi& roi, fd_landmark_result& out, float* work,
                         const uint16_t* weights, const uint16_t* tail, Workers* pair, bool mono,
                         int input_size, bool programmed) {
    if (input_size == lite64_side)
        return Network<uint16_t, lite64_side>::run(im, roi, out, reinterpret_cast<uint16_t*>(work),
                                                   weights, tail, pair, true, true);
    if (input_size == lite_side)
        return Network<uint16_t, lite_side>::run(im, roi, out, reinterpret_cast<uint16_t*>(work),
                                                 weights, tail, pair, true, programmed);
    if (input_size == near_side)
        return Network<uint16_t, near_side>::run(im, roi, out, reinterpret_cast<uint16_t*>(work),
                                                 weights, tail, pair, true);
    Network<uint16_t>::run(im, roi, out, reinterpret_cast<uint16_t*>(work), weights, tail, pair, mono);
}
} // namespace fd::mesh
