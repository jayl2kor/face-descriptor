#pragma once
#include "kernels.h"
#include "pipeline.h"
#include "workers.h"
#include <cassert>

namespace fd {
using namespace kernels;
// The first stride-four output needs 3 pixels above and 2 below the seam.
constexpr int halo = 4;
template <class T> struct DetectorLayers {
    using V = Vector<T>;
    static constexpr int lanes = vector_width<T>;
    template <int channels = 3> static void stem_row(const T* src, T* dst, int w, int y, const T* m) {
        const int top = (y == 0);
        const T* row = src + (y - 1 + top) * w * channels;
        const T* filter = m + 16 + top * 3 * channels * 16;
        stem_stride2<1, true, channels>(row, w * channels, dst, m, filter + channels * 16, 3 - top,
                                        channels * 2);
        int x = 2;
        dst += 16;
        if constexpr (lanes == 8 && std::is_same_v<T, float>) {
            // Leave a multiple of four plus three outputs at the right edge.
            for (; x + 24 <= w; x += 24, dst += 12 * 16) {
                stem_stride2<6, true, channels>(row + (x - 1) * channels, w * channels, dst, m, filter,
                                                3 - top, channels * 3);
                stem_stride2<6, true, channels>(row + (x + 11) * channels, w * channels, dst + 6 * 16, m,
                                                filter, 3 - top, channels * 3);
            }
        }
        for (; x + 8 <= w; x += 8, dst += 4 * 16)
            stem_stride2<4, true, channels>(row + (x - 1) * channels, w * channels, dst, m, filter,
                                            3 - top, channels * 3);
        // A multiple-of-16 width leaves three outputs after the left border.
        assert(x + 6 == w);
        stem_stride2<3, true, channels>(row + (x - 1) * channels, w * channels, dst, m, filter, 3 - top,
                                        channels * 3);
    }

    // Four padded rows suffice for a pair of adjacent depthwise rows. Pool directly
    // from registers so neither full-resolution intermediate needs to be retained.
    template <int C, class Fill>
    static void pooled_block(T* dst, T* ring, int w, int h, const T* dw, Fill fill,
                             const T* before = nullptr, const T* after = nullptr) {
        int pitch = (w + 2) * C;
        T* row[] = {ring, ring + pitch, ring + 2 * pitch, ring + 3 * pitch};
        std::fill_n(ring, 4 * pitch, T{});
        if (before)
            std::copy_n(before, w * C, row[0] + C);
        fill(0, row[1] + C);
        for (int y = 0; y < h; y += 2) {
            fill(y + 1, row[2] + C);
            if (y + 2 < h)
                fill(y + 2, row[3] + C);
            else if (after)
                std::copy_n(after, w * C, row[3] + C);
            else
                std::fill_n(row[3] + C, w * C, T{});
            for (int x = 0; x < w; x += 2, dst += C) {
                for (int c = 0; c < C; c += lanes) {
                    V a = loadv(dw + c), b = a, d = a, e = a;
                    for (int k = 0; k < 9; ++k) {
                        const V v = loadv(dw + (k + 1) * C + c);
                        const int p = (x + k % 3) * C + c;
                        const T* top = row[k / 3] + p;
                        const T* bot = row[k / 3 + 1] + p;
                        a = madd(loadv(top), v, a);
                        b = madd(loadv(top + C), v, b);
                        d = madd(loadv(bot), v, d);
                        e = madd(loadv(bot + C), v, e);
                    }
                    storev(dst + c, vmax(dup(T{}), vmax(vmax(a, b), vmax(d, e))));
                }
            }
            std::swap(row[0], row[2]);
            std::swap(row[1], row[3]);
        }
    }

    // Read through y+1 before writing y. For 16 -> 32 the input starts
    // one 16-channel plane above the output, so writes never catch unread rows.
    template <int I, int O>
    static void stream_block(const T* src, T* dst, T* ring, int w, int h, const T*& m,
                             const T* before = nullptr, const T* after = nullptr) {
        const T* dw = m + (I + 1) * O;
        stream_spatial<O, true>(
            ring, dst, w, h, dw,
            [&](int y, T* row) {
                const T* p = m;
                pointwise<I, O>(src + y * w * I, row, w, p);
            },
            before, after);
        m = dw + 10 * O;
    }

    struct Band {
        int lane;
        PairBarrier* sync;
        int first(int h) const { return lane ? h / 2 : 0; }
        int end(int h) const { return sync && !lane ? h / 2 : h; }
        void wait() const {
            if (sync)
                sync->wait();
        }
        template <int O, bool relu> void block(T* data, T* temp, int w, int h, const T*& m) const {
            const int offset = first(h) * w;
            pointwise<64, O>(data + offset * 64, temp + offset * O, (end(h) - first(h)) * w, m);
            wait();
            spatial<O, relu>(temp, data, w, h, m, first(h), end(h));
            wait();
        }
    };

    template <int C> static void pool(const T* src, T* dst, int w, int h) {
        for (int y = 0; y < h; y += 2)
            for (int x = 0; x < w; x += 2) {
                const T* a = src + (y * w + x) * C;
                const T* b = a + w * C;
                for (int c = 0; c < C; c += lanes) {
                    V upper = vmax(loadv(a + c), loadv(a + c + C));
                    V lower = vmax(loadv(b + c), loadv(b + c + C));
                    storev(dst + c, vmax(upper, lower));
                }
                dst += C;
            }
    }

    static void add_nearest(const T* low, T* high, int w, int h, Band band) {
        high += band.first(h) * w * 64;
        for (int y = band.first(h); y < band.end(h); ++y)
            for (int x = 0; x < w; ++x) {
                const T* p = low + ((y / 2) * (w / 2) + x / 2) * 64;
                for (int c = 0; c < 64; c += lanes)
                    storev(high + c, residual_add(loadv(high + c), loadv(p + c)));
                high += 64;
            }
    }
    template <int channels = 3>
    static const T* stem(T* a, const T* m, int w, int h, RemainingRows* remaining) {
        const int n = w * h;
        T* ring = a + (channels == 1 ? 2 * n : remaining ? 2 * n + 3 * w : 3 * n);
        T* line = ring + 4 * (w / 2 + 2) * 16;
        const T* stem = m;
        m += 16 * (1 + channels * 9);
        pooled_block<16>(a, ring, w / 2, h / 2, m + 17 * 16, [&](int y, T* row) {
            if constexpr (channels == 1) {
                // Grayscale input starts just above the first output plane.
                stem_row<1>(a + n, line, w, 2 * y, stem);
            } else if (remaining && y >= h / 4) {
                // The first pooled half occupies n/2 floats. Keep the last RGB
                // row for the first 3x3 window that straddles the two halves.
                T* lower = a + n / 2;
                if (y == h / 4) {
                    std::copy_n(a + (h / 2 - 1) * 3 * w, 3 * w, lower);
                    if constexpr (std::is_same_v<T, float>)
                        remaining->load(lower + 3 * w);
                }
                stem_row(lower, line, w, 2 * y - h / 2 + 1, stem);
            } else
                stem_row(a, line, w, 2 * y, stem);
            const T* p = m;
            pointwise<16, 16>(line, row, w / 2, p);
        });
        return m + (17 + 10) * 16;
    }

    template <bool compact = false>
    static const T* backbone(T* a, const T* m, int w, int h, RemainingRows* remaining) {
        constexpr int input_channels = compact ? 1 : 3;
        m = stem<input_channels>(a, m, w, h, remaining);
        const int n = w * h;
        T* ring = a + 2 * n;
        stream_block<16, 16>(a, a + n, ring, w / 4, h / 4, m);
        stream_block<16, 32>(a + n, a, ring, w / 4, h / 4, m);
        stream_block<32, 32>(a, a, ring, w / 4, h / 4, m);
        constexpr int channels = compact ? 32 : 64;
        pooled_block<channels>(a, ring, w / 4, h / 4, m + 33 * channels, [&](int y, T* row) {
            const T* p = m;
            pointwise<32, channels>(a + y * (w / 4) * 32, row, w / 4, p);
        });
        return m + (33 + 10) * channels;
    }

    // One stride-eight head for nearby faces. Its 6x10 cells cover the
    // entire image, independently of previously measured boxes.
    static T* scan(T* a, const T* weights, int w, int h) {
        assert((w == 48 && h == 80) || (w == 80 && h == 48));
        const T* m = backbone<true>(a, weights, w, h, nullptr);
        const int cells = w * h / 64;
        T* temp = a + cells * 32;
        for (int i = 0; i < 3; ++i) {
            pointwise<32, 32>(a, temp, cells, m);
            spatial<32, true>(temp, a, w / 8, h / 8, m, 0, h / 8);
        }
        pointwise<32, 16>(a, temp, cells, m);
        assert(m == weights + scan_count);
        return temp;
    }

    static void pyramid(T* a, const T*& m, int w, int h, Band band = {0, nullptr}) {
        const int n = w * h;
        T* b = a + n + n / 4 + n / 16;
        T* levels[] = {a, a + n, a + n + n / 4};
        for (int i = 0; i < 3; ++i) {
            const int width = w / (8 << i), height = h / (8 << i);
            if (i) {
                const int offset = band.first(height) * width * 64;
                pool<64>(levels[i - 1] + offset * 4, levels[i] + offset, width * 2,
                         (band.end(height) - band.first(height)) * 2);
            }
            band.template block<64, true>(levels[i], b, width, height, m);
            band.template block<64, true>(levels[i], b, width, height, m);
        }
        for (int i = 2; i >= 0; --i) {
            const int width = w / (8 << i), height = h / (8 << i);
            if (i != 2)
                add_nearest(levels[i + 1], levels[i], width, height, band);
            band.template block<64, true>(levels[i], b, width, height, m);
        }
        for (int i = 0; i < 3; ++i) {
            const int width = w / (8 << i), height = h / (8 << i);
            band.template block<16, false>(levels[i], b, width, height, m);
        }
    }
    // Exchange a single projected neighbour per stage. Copy it before
    // either lane reuses its input as the output of a wider layer.
    template <int I, int O>
    static void exchange(const T* src, T* dst, const T* other, T* ring, int w, int h, const T*& m,
                         Band band) {
        const T* p = m;
        T* edge = ring + (O == 64 ? 4 : 3) * (w + 2) * O;
        band.wait();
        pointwise<I, O>(other + (band.lane ? (h - 1) * w * I : 0), edge, w, p);
        band.wait();
        const T* before = band.lane ? edge : nullptr;
        const T* after = band.lane ? nullptr : edge;
        if constexpr (O == 64) {
            pooled_block<64>(
                dst, ring, w, h, p,
                [&](int y, T* row) {
                    const T* q = m;
                    pointwise<I, O>(src + y * w * I, row, w, q);
                },
                before, after);
            m = p + 10 * O;
        } else
            stream_block<I, O>(src, dst, ring, w, h, m, before, after);
    }

    static void finish_bands(T* a, size_t stride, const T*& m, int w, int h, Band band) {
        const int half = w * h / 2;
        const int width = w / 4, rows = h / 8;
        T* local = a + band.lane * (stride + halo * w);
        const T* other = a + (1 - band.lane) * (stride + halo * w);
        T* ring = local + 2 * half;
        assert(size_t(2 * half + halo * w + 5 * (width + 2) * 64) <= stride);
        exchange<16, 16>(local, local + half, other, ring, width, rows, m, band);
        exchange<16, 32>(local + half, local, other + half, ring, width, rows, m, band);
        exchange<32, 32>(local, local, other, ring, width, rows, m, band);
        exchange<32, 64>(local, local, other, ring, width, rows, m, band);
        band.wait();
        if (band.lane)
            std::copy_n(local, half, a + half);
        band.wait();
        pyramid(a, m, w, h, band);
    }
};

#ifdef FD_ARM_FP16
Heads half_scan(const uint16_t* weights, float* memory, int w, int h);
void narrow(const float* src, uint16_t* dst, size_t n);
Heads half_detector_serial(RemainingRows& input, const uint16_t* weights, float* memory,
                           size_t capacity);
Heads half_detector(RemainingRows& input, const uint16_t* weights, float* memory, size_t stride,
                    Workers& workers);
#endif
} // namespace fd
