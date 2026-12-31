#include "yunet.h"
#include "model_io.h"
#include "pipeline.h"

#include "kernels.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace fd {
using namespace kernels;
namespace {
void stem_row(const float* src, float* dst, int w, int y, const float* m) {
    const int top = (y == 0);
    const float* row = src + (y - 1 + top) * w * 3;
    const float* filter = m + 16 + top * 9 * 16;
    rgb_stride2<1, true>(row, w * 3, dst, m, filter + 3 * 16, 3 - top, 6);
    int x = 2;
    dst += 16;
    for (; x + 8 <= w; x += 8, dst += 4 * 16)
        rgb_stride2<4, true>(row + (x - 1) * 3, w * 3, dst, m, filter, 3 - top, 9);
    for (; x < w; x += 2, dst += 16)
        rgb_stride2<1, true>(row + (x - 1) * 3, w * 3, dst, m, filter, 3 - top, 9);
}

// Four padded rows suffice for a pair of adjacent depthwise rows. Pool directly
// from registers so neither full-resolution intermediate needs to be retained.
template <int C, class Fill>
void pooled_block(float* dst, float* ring, int w, int h, const float* dw, Fill fill) {
    int pitch = (w + 2) * C;
    float* row[] = {ring, ring + pitch, ring + 2 * pitch, ring + 3 * pitch};
    std::fill_n(ring, 4 * pitch, 0.f);
    fill(0, row[1] + C);
    for (int y = 0; y < h; y += 2) {
        fill(y + 1, row[2] + C);
        if (y + 2 < h)
            fill(y + 2, row[3] + C);
        else
            std::fill_n(row[3] + C, w * C, 0.f);
        for (int x = 0; x < w; x += 2, dst += C) {
            for (int c = 0; c < C; c += lanes) {
                V a = loadv(dw + c), b = a, d = a, e = a;
                for (int k = 0; k < 9; ++k) {
                    const V v = loadv(dw + (k + 1) * C + c);
                    const int p = (x + k % 3) * C + c;
                    const float* top = row[k / 3] + p;
                    const float* bot = row[k / 3 + 1] + p;
                    a = madd(loadv(top), v, a);
                    b = madd(loadv(top + C), v, b);
                    d = madd(loadv(bot), v, d);
                    e = madd(loadv(bot + C), v, e);
                }
                storev(dst + c, vmax(dup(0), vmax(vmax(a, b), vmax(d, e))));
            }
        }
        std::swap(row[0], row[2]);
        std::swap(row[1], row[3]);
    }
}

size_t arena_size(int w, int h, bool split) {
    const size_t n = size_t(w) * h;
    // With a split input, the RGB row crossing the seam and the stem
    // scratch both fit in the later, wider pooling ring. The last levels
    // need 1 + 1/4 + 1/16 planes plus one temporary plane.
    const size_t pooled = 2 * n + 4 * (w / 4 + 2) * 64;
    const size_t stem = 3 * n + (4 * (w / 2 + 2) + w / 2) * 16;
    return std::max(pooled, split ? 2 * n + n / 4 + n / 16 : stem);
}

// Read through y+1 before writing y. For 16 -> 32 the input starts
// one 16-channel plane above the output, so writes never catch unread rows.
template <int I, int O>
void stream_block(const float* src, float* dst, float* ring, int w, int h, const float*& m) {
    const float* dw = m + (I + 1) * O;
    stream_spatial<O, true>(ring, dst, w, h, dw, [&](int y, float* row) {
        const float* p = m;
        pointwise<I, O>(src + y * w * I, row, w, p);
    });
    m = dw + 10 * O;
}

template <int I, int O> void block(float* data, float* temp, int w, int h, const float*& m) {
    pointwise<I, O>(data, temp, w * h, m);
    spatial<O, true>(temp, data, w, h, m);
}

template <int C> void pool(const float* src, float* dst, int w, int h) {
    for (int y = 0; y < h; y += 2)
        for (int x = 0; x < w; x += 2) {
            const float* a = src + (y * w + x) * C;
            const float* b = a + w * C;
            for (int c = 0; c < C; c += lanes) {
                V upper = vmax(loadv(a + c), loadv(a + c + C));
                V lower = vmax(loadv(b + c), loadv(b + c + C));
                storev(dst + c, vmax(upper, lower));
            }
            dst += C;
        }
}

void add_nearest(const float* low, float* high, int w, int h) {
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const float* p = low + ((y / 2) * (w / 2) + x / 2) * 64;
            for (int c = 0; c < 64; ++c)
                high[c] += p[c];
            high += 64;
        }
}
} // namespace

const char* YuNet::backend() {
    return backend_name;
}

bool YuNet::load(const char* path) {
    if (!path)
        return false;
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

std::shared_ptr<Arena> YuNet::share(int edge, size_t minimum) {
    if (arena_.use_count() != 1)
        return {};
    // Reserve for both orientations of a 16:9 sensor on the first call.
    const int short_edge = ((edge * 9 + 15) / 16 + 31) & ~31;
    arena_->reserve(std::max(minimum, arena_size(edge, short_edge, split_input(edge, short_edge))));
    return arena_;
}

Heads YuNet::forward(int w, int h, RemainingRows* remaining) {
    assert(w % 32 == 0 && h % 32 == 0 && arena_size(w, h, remaining != nullptr) <= arena_->capacity);
    const float* m = model_.get();
    const int n = w * h;
    float* a = arena_->begin();
    float* b = a + n + n / 4 + n / 16;
    float* ring = a + (remaining ? 2 * n + 3 * w : 3 * n);
    float* line = ring + 4 * (w / 2 + 2) * 16;
    const float* stem = m;
    m += 16 * 28;
    pooled_block<16>(a, ring, w / 2, h / 2, m + 17 * 16, [&](int y, float* row) {
        if (remaining && y >= h / 4) {
            // The first pooled half occupies n/2 floats. Keep the last RGB
            // row for the first 3x3 window that straddles the two halves.
            float* lower = a + n / 2;
            if (y == h / 4) {
                std::copy_n(a + (h / 2 - 1) * 3 * w, 3 * w, lower);
                remaining->load(lower + 3 * w);
            }
            stem_row(lower, line, w, 2 * y - h / 2 + 1, stem);
        } else
            stem_row(a, line, w, 2 * y, stem);
        const float* p = m;
        pointwise<16, 16>(line, row, w / 2, p);
    });
    m += (17 + 10) * 16;
    ring = a + 2 * n;
    stream_block<16, 16>(a, a + n, ring, w / 4, h / 4, m);
    stream_block<16, 32>(a + n, a, ring, w / 4, h / 4, m);
    stream_block<32, 32>(a, a, ring, w / 4, h / 4, m);
    pooled_block<64>(a, ring, w / 4, h / 4, m + 33 * 64, [&](int y, float* row) {
        const float* p = m;
        pointwise<32, 64>(a + y * (w / 4) * 32, row, w / 4, p);
    });
    m += (33 + 10) * 64;
    float* levels[] = {a, a + n, a + n + n / 4};
    for (int i = 0; i < 3; ++i) {
        const int width = w / (8 << i), height = h / (8 << i);
        if (i)
            pool<64>(levels[i - 1], levels[i], width * 2, height * 2);
        block<64, 64>(levels[i], b, width, height, m);
        block<64, 64>(levels[i], b, width, height, m);
    }
    for (int i = 2; i >= 0; --i) {
        const int width = w / (8 << i), height = h / (8 << i);
        if (i != 2)
            add_nearest(levels[i + 1], levels[i], width, height);
        block<64, 64>(levels[i], b, width, height, m);
    }
    for (int i = 0; i < 3; ++i) {
        const int width = w / (8 << i), height = h / (8 << i);
        pointwise<64, 16>(levels[i], b, width * height, m);
        spatial<16, false>(b, levels[i], width, height, m);
    }
    assert(m == model_.get() + count);
    return {{levels[0], levels[1], levels[2]}};
}
} // namespace fd
