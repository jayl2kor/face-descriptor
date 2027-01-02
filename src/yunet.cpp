#include "yunet.h"
#include "model_io.h"
#include "pipeline.h"
#include "scan_weights.h"
#include "workers.h"

#include "arm_features.h"
#include "yunet_layers.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace fd {
using namespace kernels;
namespace {
size_t arena_size(int w, int h, bool split) {
    const size_t n = size_t(w) * h;
    // With a split input, the RGB row crossing the seam and the stem
    // scratch both fit in the later, wider pooling ring. The last levels
    // need 1 + 1/4 + 1/16 planes plus one temporary plane.
    const size_t pooled = 2 * n + 4 * (w / 4 + 2) * 64;
    const size_t stem = 3 * n + (4 * (w / 2 + 2) + w / 2) * 16;
    return std::max(pooled, split ? 2 * n + n / 4 + n / 16 : stem);
}

} // namespace

const char* YuNet::backend() {
    return use_half() ? "NEON+FP16" : backend_name;
}

bool YuNet::load(const char* path, bool video_scan) {
    if (!path)
        return false;
    static_assert(sizeof(scan_weights) == scan_count * sizeof(uint16_t));
    video_scan_ = video_scan;
    if (video_scan && !use_half()) {
        scan_.reset(new float[scan_count]);
        if (!ModelReader::decode_half(scan_weights, scan_.get(), scan_count))
            return false;
    }
    model_.reset(new float[count]);
    ModelReader model(path);
    if (model.type("FDYN0002")) {
        if (!model.read(model_.get(), sizeof(float) * count))
            return false;
    } else if (model.type("FDYNH002")) {
        if (!model.half(model_.get(), count))
            return false;
    } else if (model.type("FDYNQ002")) {
        static_assert(count % 16 == 0);
        for (size_t i = 0; i < count; i += 16) {
            float scale;
            int8_t block[16];
            if (!model.read(&scale, 4) || !model.read(block, 16) || !(scale >= 0))
                return false;
            for (int j = 0; j < 16; ++j)
                model_[i + j] = block[j] * scale;
        }
    } else
        return false;
    return model.complete() && std::all_of(model_.get(), model_.get() + count, [](float v) {
               return std::isfinite(v) && std::abs(v) < 65536;
           });
}

float* YuNet::prepare(int w, int h, bool split) {
    arena_->reserve(arena_size(w, h, split));
    return arena_->begin();
}

namespace {
size_t band_size(int w, int h) {
    const size_t n = size_t(w) * h;
    const size_t rows = n + halo * w + 5 * (w / 4 + 2) * 64;
    return std::max({arena_size(w, h / 2 + halo, true), rows, 37 * n / 32});
}
} // namespace

std::shared_ptr<Arena> YuNet::share(int edge, size_t minimum, bool paired) {
    if (arena_.use_count() != 1)
        return {};
    // Reserve for both orientations of a 16:9 sensor on the first call.
    const int short_edge = ((edge * 9 + 15) / 16 + 31) & ~31;
#ifdef FD_ARM_FP16
    if (edge <= 480 && use_half() && !half_) {
        half_.reset(new uint16_t[count]);
        narrow(model_.get(), half_.get(), count);
    }
#endif
    if (paired && edge <= 480)
        minimum =
            std::max(minimum, 2 * std::max(band_size(edge, short_edge), band_size(short_edge, edge)));
    arena_->reserve(std::max(minimum, arena_size(edge, short_edge, split_input(edge, short_edge))));
    return arena_;
}

Heads YuNet::forward(int w, int h, RemainingRows* remaining) {
    assert(w % 32 == 0 && h % 32 == 0 && arena_size(w, h, remaining != nullptr) <= arena_->capacity);
    auto* a = arena_->begin();
    const float* m = DetectorLayers<float>::backbone(a, model_.get(), w, h, remaining);
    DetectorLayers<float>::pyramid(a, m, w, h);
    assert(m == model_.get() + count);
    return {{a, a + w * h, a + w * h + w * h / 4}};
}

Heads YuNet::infer(RemainingRows& input) {
    const int w = input.window.width, h = input.window.height;
    if (w * h == 48 * 80) {
        assert(video_scan_);
        auto* a = prepare(w, h);
        input.load_scan(a + w * h);
#ifdef FD_ARM_FP16
        if (use_half())
            return half_scan(scan_weights, a, w, h);
#endif
        return {{DetectorLayers<float>::scan(a, scan_.get(), w, h), nullptr, nullptr}};
    }
    const size_t stride = band_size(w, h);
    if (!arena_->pair || h < 128 || w > 480 || h > 480 || 2 * stride > arena_->capacity) {
        const bool split = split_input(w, h);
        auto* pixels = prepare(w, h, split);
#ifdef FD_ARM_FP16
        if (half_ && arena_.use_count() > 1 && w <= 480 && h <= 480)
            return half_detector_serial(input, half_.get(), pixels, arena_->capacity);
#endif
        if (split)
            input.window.height /= 2;
        input.load(pixels);
        if (!split)
            return forward(w, h);
        const double first = input.elapsed_ms;
        input.window.top -= input.window.height;
        auto result = forward(w, h, &input);
        input.elapsed_ms += first;
        return result;
    }
    auto* a = arena_->begin();
#ifdef FD_ARM_FP16
    if (half_)
        return half_detector(input, half_.get(), a, stride, *arena_->pair);
#endif
    double prep[2];
    PairBarrier barrier;
    arena_->pair->run([&](int lane) {
        auto part = input;
        const int height = h / 2 + halo;
        part.window.height = height / 2;
        part.window.top -= lane * (h / 2 - halo);
        float* start = a + lane * stride;
        part.load(start);
        prep[lane] = part.elapsed_ms;
        part.window.top -= height / 2;
        const auto* next = DetectorLayers<float>::stem(start, model_.get(), w, height, &part);
        prep[lane] += part.elapsed_ms;
        DetectorLayers<float>::finish_bands(a, stride, next, w, h, {lane, &barrier});
        assert(next == model_.get() + count);
    });
    input.elapsed_ms = std::max(prep[0], prep[1]);
    return {{a, a + w * h, a + w * h + w * h / 4}};
}
} // namespace fd
