#pragma once
#include "kernels.h"
#include "pipeline.h"
#include "workers.h"
#include <cassert>

namespace fd::mesh {
using namespace fd::kernels;
constexpr size_t hot_count = 129232;
constexpr size_t last_stage_count = 111616;
constexpr size_t plane64 = 64 * 64 * 32;
constexpr size_t workspace_floats = plane64 + 32 * 32 * 32;

struct Roi {
    float cx, cy, scale, cosine, sine;
    int side = 256;
    void project(float u, float v, float& x, float& y) const {
        x = cx + scale * ((u - 0.5f * side) * cosine - (v - 0.5f * side) * sine);
        y = cy + scale * ((u - 0.5f * side) * sine + (v - 0.5f * side) * cosine);
    }
};

void crop(const fd_image& im, const Roi& roi, float* dst, int begin, int end);
#if defined(FD_COMPILE_FP16)
void crop(const fd_image& im, const Roi& roi, uint16_t* dst, int begin, int end);
#endif
#ifdef FD_ARM_FP16
void half_features(const fd_image& im, const Roi& roi, float* work, const uint16_t* weights,
                   const uint16_t* tail, Workers* pair);
#endif

template <class T> struct Features {
    using V = Vector<T>;
    static constexpr int lanes = vector_width<T>;
    static constexpr int groups = 16 / lanes;
    template <int C> static void prelu(T* a, int pixels, const T*& m) {
        for (int i = 0; i < pixels; ++i, a += C)
            for (int j = 0; j < C; j += lanes) {
                auto v = loadv(a + j);
                storev(a + j, madd(vmin(dup(T{}), v), loadv(m + j), vmax(dup(T{}), v)));
            }
        m += C;
    }

    // Process adjacent output pixels together to reuse each filter vector.
    // The skip projection reuses the input buffer, so write it after all reads.
    template <int I, int O, int P>
    static void down_row(T* a, T*& dst, T*& skip, int side, const T* b, const T* m, int start, int end) {
        constexpr int C = O / 2;
        for (int x = start; x < end; x += 2 * P, dst += C * P, skip += O * P) {
            const T* p = a + x * I;
            for (int o = 0; o < C; o += 16) {
                V sums[P][groups];
                for (int t = 0; t < P; ++t)
                    for (int k = 0; k < groups; ++k)
                        sums[t][k] = loadv(b + o + k * lanes);
                for (int dy = 0; dy < 2; ++dy) {
                    const T* r = p + dy * side * I;
                    const T* filter = m + o * 4 * I + dy * 2 * I * 16;
                    accumulate<2 * I, 2 * I>(r, filter, sums);
                }
                for (int t = 0; t < P; ++t)
                    for (int k = 0; k < groups; ++k) {
                        auto v = sums[t][k];
                        const T* slopes = m + 4 * I * C + o + k * lanes;
                        storev(dst + t * C + o + k * lanes,
                               madd(vmin(dup(T{}), v), loadv(slopes), vmax(dup(T{}), v)));
                    }
            }
            for (int t = 0; t < P; ++t) {
                const T* q = p + 2 * t * I;
                T* target = skip + t * O;
                for (int i = 0; i < I; i += lanes)
                    storev(target + i,
                           vmax(vmax(loadv(q + i), loadv(q + i + I)),
                                vmax(loadv(q + i + side * I), loadv(q + i + (side + 1) * I))));
                std::fill(target + I, target + O, T{});
            }
        }
    }

    template <int I, int O>
    static void down_strip(T* a, T*& dst, T*& skip, int side, const T* b, const T* m) {
        int x = 0;
        if constexpr (lanes == 8) {
            // A 24-column prefix is divisible by both 12 and 8, leaving
            // whole four-pixel groups for the remainder of a normal row.
            x = (side / 24) * 24;
            if (x)
                down_row<I, O, 6>(a, dst, skip, side, b, m, 0, x);
        }
        if (x < side) {
            if (side % 8 == 0)
                down_row<I, O, 4>(a, dst, skip, side, b, m, x, side);
            else
                down_row<I, O, 1>(a, dst, skip, side, b, m, x, side);
        }
    }

    template <int I, int O> static void down(T* a, T* dst, int side, const T*& m) {
        const T* b = m;
        m += O / 2;
        T* skip = a;
        for (int y = 0; y < side; y += 2) {
            down_strip<I, O>(a + y * side * I, dst, skip, side, b, m);
        }
        m += (4 * I + 1) * (O / 2);
    }

    template <int I, int O> static void stage(T* a, T* tmp, int side, int blocks, const T*& m) {
        const int pixels = side * side;
        for (int i = 0; i < blocks; ++i) {
            if (i == 0) {
                down<I, O>(a, tmp, 2 * side, m);
            } else
                pointwise<O, O / 2, false, true>(a, tmp, pixels, m);
            T* dw = a + pixels * O;
            if (side >= 4) {
                constexpr int c = O / 2;
                T* ring = dw + pixels * c;
                assert(ring + 3 * (side + 2) * c <= tmp);
                stream_spatial<c, false>(ring, dw, side, side, m, [&](int y, T* row) {
                    std::copy_n(tmp + y * side * c, side * c, row);
                });
                m += 10 * c;
            } else
                spatial<O / 2, false>(tmp, dw, side, side, m);
            pointwise<O / 2, O, true, true>(dw, a, pixels, m);
        }
    }

    // y is the projected input row. The depthwise layer can now emit y-1.
    // Slot zero initially holds the top border, and a final zero row flushes it.
    template <int C, int side> static void finish_row(T* ring, int y, T* line, T* dst, const T* dw) {
        constexpr int pitch = (side + 2) * C;
        const T* rows[] = {ring + ((y - 1) % 3) * pitch, ring + (y % 3) * pitch,
                           ring + ((y + 1) % 3) * pitch};
        spatial_row<C, false>(rows, line, side, dw);
        const T* expand = dw + 10 * C;
        pointwise<C, 2 * C, true, true>(line, dst, side, expand);
    }

    static void first_row(const T* pixels, T* dst, const T* m, int rows) {
        const T* b = m;
        m += 16;
        int x = 0;
        if constexpr (lanes == 8)
            for (; x + 12 < 256; x += 12)
                stem_stride2<6, false>(pixels + x * 3, 256 * 3, dst + x * 8, b, m, rows, 9);
        for (; x + 8 < 256; x += 8)
            stem_stride2<4, false>(pixels + x * 3, 256 * 3, dst + x * 8, b, m, rows, 9);
        for (; x < 256; x += 2)
            stem_stride2<1, false>(pixels + x * 3, 256 * 3, dst + x * 8, b, m, rows, x == 254 ? 6 : 9);
        m += 16 * 27;
        prelu<16>(dst, 128, m);
    }

    // The four 128x128 residual blocks each delay one row. Six skip rows
    // cover those four delays and one pair for the stride-two layer. Only
    // the resulting 64x64 feature map needs a full plane.
    static void stem_band(const fd_image& im, const Roi& roi, T* a, T* rgb, const T*& m, int first,
                          int end) {
        constexpr int rgb_pitch = 256 * 3, stride = 128 * 16;
        constexpr int pitch = (128 + 2) * 8, small_pitch = (64 + 2) * 16;
        constexpr int first_params = 16 * (1 + 27 + 1), block_params = (16 + 2 + 10) * 8 + (8 + 2) * 16;
        constexpr int down_params = (4 * 16 + 2) * 16;
        T* stem = rgb + 3 * rgb_pitch;
        T* rings = stem + 6 * stride;
        T* shrink = rings + 4 * 3 * pitch;
        T* line = shrink + 3 * small_pitch;
        static_assert(plane64 + 3 * rgb_pitch + 6 * stride + 12 * pitch + 3 * small_pitch + stride <=
                      workspace_floats);
        std::fill(rings, line, T{});
        const T* blocks = m + first_params;
        const T* lower = blocks + 4 * block_params;
        const T* dw = lower + down_params;

        // Each band needs one extra downsampled row and four preceding stem
        // rows. Keep their skip connections private at the interior boundary.
        const int first_down = std::max(0, first - 1);
        const int begin = std::max(0, first_down * 2 - 4);
        for (int tick = begin; tick < std::min(128, 2 * (end + 1)) + 4; ++tick) {
            if (tick < 128) {
                if (tick == begin)
                    crop(im, roi, rgb, 2 * tick, 2 * tick + 3);
                else {
                    std::copy_n(rgb + 2 * rgb_pitch, rgb_pitch, rgb);
                    crop(im, roi, rgb + rgb_pitch, 2 * tick + 1, std::min(2 * tick + 3, 256));
                }
                first_row(rgb, stem + (tick % 6) * stride, m, tick == 127 ? 2 : 3);
            }
            for (int j = 0; j < 4; ++j) {
                const int y = tick - j;
                if (y < (begin ? begin + j : 0) || y > 128)
                    continue;
                const T* p = blocks + j * block_params;
                T* ring = rings + j * 3 * pitch;
                T* dst = ring + ((y + 1) % 3) * pitch + 8;
                if (y < 128)
                    pointwise<16, 8, false, true>(stem + (y % 6) * stride, dst, 128, p);
                else {
                    std::fill_n(dst, 128 * 8, T{});
                    p += (16 + 2) * 8;
                }
                if (y > (begin ? begin + j : 0))
                    finish_row<8, 128>(ring, y, line, stem + ((y - 1) % 6) * stride, p);
            }
            const int row = tick - 4;
            if (row >= 2 * first_down + 1 && row % 2 == 1) {
                const int y = row / 2;
                T* dst = shrink + ((y + 1) % 3) * small_pitch + 16;
                T* skip = y >= first && y < end ? a + y * stride : line;
                down_strip<16, 32>(stem + ((row - 1) % 6) * stride, dst, skip, 128, lower, lower + 16);
                if (y > first)
                    finish_row<16, 64>(shrink, y, line, a + (y - 1) * stride, dw);
            }
        }
        if (end == 64) {
            std::fill_n(shrink + (65 % 3) * small_pitch + 16, 64 * 16, T{});
            finish_row<16, 64>(shrink, 64, line, a + 63 * stride, dw);
        }
        m = dw + 10 * 16 + (16 + 2) * 32;
    }

    static void stream64(const fd_image& im, const Roi& roi, T* a, const T*& m) {
        constexpr int stride = 64 * 32, small_pitch = (64 + 2) * 16;
        constexpr int residual_params = (32 + 2 + 10) * 16 + (16 + 2) * 32;
        stem_band(im, roi, a, a + plane64, m, 0, 64);
        T* shrink = a + plane64;
        T* line = shrink + 3 * small_pitch;
        for (int j = 0; j < 4; ++j) {
            std::fill_n(shrink, 3 * small_pitch, T{});
            for (int y = 0; y <= 64; ++y) {
                T* dst = shrink + ((y + 1) % 3) * small_pitch + 16;
                if (y < 64) {
                    const T* p = m;
                    pointwise<32, 16, false, true>(a + y * stride, dst, 64, p);
                } else
                    std::fill_n(dst, 64 * 16, T{});
                if (y > 0)
                    finish_row<16, 64>(shrink, y, line, a + (y - 1) * stride, m + (32 + 2) * 16);
            }
            m += residual_params;
        }
    }

    // One spatial band per lane. Both read the previous plane and write a
    // separate destination. A single halo row on each side supplies the 3x3 taps.
    struct Bands {
        T* src;
        T* dst;
        T* scratch;
        int lane;
        fd::PairBarrier& barrier;

        template <int I, int O, int side, bool reduce> void block(const T*& m) {
            constexpr int C = O / 2, pitch = (side + 2) * C;
            const int first = lane * (side / 2), end = first + side / 2;
            const T* dw = m + ((reduce ? 4 * I : O) + 2) * C;
            T* line = scratch + 3 * pitch;
            static_assert(3 * pitch + side * (C + O) <= workspace_floats - plane64);
            std::fill_n(scratch, 3 * pitch, T{});
            for (int y = std::max(first - 1, 0); y <= end; ++y) {
                T* row = scratch + ((y + 1) % 3) * pitch + C;
                const bool write = first <= y && y < end;
                if (y == side) {
                    std::fill_n(row, side * C, T{});
                } else if constexpr (reduce) {
                    T* skip = write ? dst + y * side * O : line + side * C;
                    down_strip<I, O>(src + 4 * y * side * I, row, skip, side * 2, m, m + C);
                } else {
                    const T* p = m;
                    const T* input = src + y * side * O;
                    pointwise<O, C, false, true>(input, row, side, p);
                    if (write)
                        std::copy_n(input, side * O, dst + y * side * O);
                }
                if (y > first)
                    finish_row<C, side>(scratch, y, line, dst + (y - 1) * side * O, dw);
            }
            m = dw + 10 * C + (C + 2) * O;
            std::swap(src, dst);
            barrier.wait();
        }

        template <int I, int O, int side> void stage(const T*& m) {
            block<I, O, side, true>(m);
            for (int i = 0; i < 4; ++i)
                block<O, O, side, false>(m);
        }
    };

    static void parallel_features(const fd_image& im, const Roi& roi, T* a, const T* weights,
                                  fd::Workers& workers) {
        constexpr size_t scratch = workspace_floats - plane64;
        fd::PairBarrier barrier;
        workers.run([&](int lane) {
            const T* m = weights;
            stem_band(im, roi, a, a + plane64 + lane * scratch, m, 32 * lane, 32 * (lane + 1));
            barrier.wait();
            Bands band{a, a + plane64, a + 2 * plane64 + lane * scratch, lane, barrier};
            for (int j = 0; j < 4; ++j)
                band.template block<32, 32, 64, false>(m);
            band.template stage<32, 64, 32>(m);
            band.template stage<64, 128, 16>(m);
            assert(m == weights + hot_count && band.src == a);
        });
    }

    static void run(const fd_image& image, const Roi& roi, T* a, const T* weights, Workers* pair) {
        if (pair) {
            parallel_features(image, roi, a, weights, *pair);
        } else {
            auto* m = weights;
            stream64(image, roi, a, m);
            T* tmp = a + plane64;
            stage<32, 64>(a, tmp, 32, 5, m);
            stage<64, 128>(a, tmp, 16, 5, m);
            assert(m == weights + hot_count);
        }
    }
};
} // namespace fd::mesh
