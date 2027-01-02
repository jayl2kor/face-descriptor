#pragma once
#include "mesh_features.h"
#include <cstring>

namespace fd::mesh {
void widen(const uint16_t* src, float* dst, size_t n);
void pose(const Roi& roi, const float* z, fd_landmark_result& out);

namespace attention {
// WSP keeps the original coordinate system, sampling the central face
// without the 32-pixel context margin on each side.
constexpr int luma_side = 128, near_side = 112, lite_side = 80, lite64_side = 64;
constexpr int lite_span = 128;
constexpr size_t face_weights = 175152, iris_weights = 119296;
constexpr size_t features = face_weights + 2 * iris_weights;
constexpr size_t face_rows = 1 + 104 * 2 + 6 + 2 * 71 * 2;
constexpr size_t outputs = face_rows * 289 + 4 * 129;
constexpr size_t unique_rows = 427;
constexpr size_t mono_stem = (1 + 9) * 16;
constexpr size_t mono_features = features + mono_stem;
constexpr size_t near_features = mono_stem + face_weights - 16 * 28;
// The distilled network has one fewer residual at each of 32, 64 and 128 channels.
constexpr size_t lite_removed = 32 * (32 + 12) + 64 * (64 + 12) + 128 * (128 + 12);
constexpr size_t lite_features = near_features - lite_removed;
constexpr size_t programmed_removed = 2 * 128 * (128 + 12);
constexpr size_t programmed_rank = 48;
constexpr size_t programmed_head = programmed_rank * 289 + unique_rows * (programmed_rank + 1);
constexpr size_t near_eye = 8 * 8 * 32;
constexpr size_t near_outputs = unique_rows * 289 + 4 * (near_eye + 1) + face_rows;
constexpr int iris_radius_x = 7, iris_radius_y = 5;
constexpr int iris_pixels = (2 * iris_radius_x + 1) * (2 * iris_radius_y + 1);
constexpr size_t iris_filter = programmed_head + 4 * (near_eye + 1);
constexpr size_t programmed_outputs = iris_filter + 2 * iris_pixels + face_rows;
constexpr int iris_hidden = 12;
constexpr size_t iris_mlp = (iris_pixels + 1) * iris_hidden + 2 * (iris_hidden + 1);
constexpr size_t lite64_outputs = iris_filter + iris_mlp + face_rows;
// Each separable block stores depthwise bias + 3x3, then pointwise
// bias + weights + PReLU. The final projection has no depthwise filter.
constexpr int lite64_channels = 96;
constexpr size_t block_size(size_t in, size_t out) {
    return 10 * in + (in + 2) * out;
}
constexpr size_t lite64_stem = mono_stem + 16 + 2 * block_size(16, 16) + block_size(16, 32);
constexpr size_t lite64_body =
    block_size(32, 32) + block_size(32, 64) + block_size(64, 64) + block_size(64, lite64_channels) +
    5 * block_size(lite64_channels, lite64_channels) + (lite64_channels + 2) * 32 + block_size(32, 32);
constexpr size_t lite64_features = lite64_stem + lite64_body;
constexpr size_t lite64_workspace = 32768;
constexpr size_t mono_outputs = unique_rows * 289 + 4 * 129 + face_rows;
void crop_luma(const fd_image&, const Roi&, float*, int, int, int);
int regress_pairs(const float*, const uint16_t*, float*, int, int);
#ifdef FD_COMPILE_FP16
void crop_luma(const fd_image&, const Roi&, uint16_t*, int, int, int);
#endif

#ifdef FD_ARM_FP16
void run_half(const fd_image&, const Roi&, fd_landmark_result&, float*, const uint16_t*, const uint16_t*,
              Workers*, bool mono, int input_size, bool programmed);
#endif

// The face head and both eye heads use the same pointwise/depthwise kernels.
// Only the two iris centers use local attention. No landmark is interpolated
// from other output coordinates.
template <class T, int crop_side = luma_side> struct Network {
    static constexpr bool lite64 = crop_side == lite64_side;
    static constexpr bool lite = lite64 || crop_side == lite_side;
    static constexpr bool close_up = lite || crop_side == near_side;
    using V = Vector<T>;
    static constexpr int lanes = vector_width<T>;
    static constexpr int plane = lite64 ? 8192 : lite ? 32 * 32 * 32 : 48 * 48 * 32;
    static constexpr int capacity = lite64 ? lite64_workspace : workspace_floats;
    static constexpr int scratch = capacity - plane;
    static_assert(plane * 2 + 2 * 8192 <= capacity);

    static float scalar(float x) { return x; }
    static T encode(float x) {
#ifdef FD_COMPILE_FP16
        if constexpr (std::is_same_v<T, uint16_t>) {
            __fp16 f = x;
            uint16_t bits;
            std::memcpy(&bits, &f, 2);
            return bits;
        }
#endif
        return static_cast<T>(x);
    }
#ifdef FD_COMPILE_FP16
    static float scalar(uint16_t bits) {
        __fp16 f;
        std::memcpy(&f, &bits, 2);
        return f;
    }
#endif

    // Keep a sliding copy of the three source rows when projecting back
    // into the skip tensor. Two lanes use distinct source and destination.
    template <int C>
    static void residual(const T* src, T* dst, T* temp, int w, int h, int first, int end, const T*& m) {
        const T* dw = m;
        const T* weights = m + 10 * C;
        if (w % 4 || (w <= 8 && src == dst && w * h * C <= 8192)) {
            assert(first == 0 && end == h && src == dst);
            spatial<C, false>(src, temp, w, h, m);
            pointwise<C, C, true, true>(temp, dst, w * h, m);
            return;
        }
        const int pitch = (w + 2) * C;
        T* line = temp + 3 * pitch;
        // Batch adjacent rows in the existing per-lane scratch so that
        // short feature maps do not restart the projection on every row.
        const int stripe = 3 * pitch + 3 * w * C <= 8192 ? 3 : 1;
        int pending = 0;
        std::fill_n(temp, 3 * pitch, T{});
        for (int y = std::max(0, first - 1); y <= end; ++y) {
            T* row = temp + ((y + 1) % 3) * pitch + C;
            if (y < h)
                std::copy_n(src + y * w * C, w * C, row);
            else
                std::fill_n(row, w * C, T{});
            if (y <= first)
                continue;
            const T* rows[] = {temp + ((y - 1) % 3) * pitch, temp + (y % 3) * pitch,
                               temp + ((y + 1) % 3) * pitch};
            spatial_row<C, false>(rows, line + pending * w * C, w, dw);
            T* output = dst + (y - 1) * w * C;
            if (dst != src)
                std::copy_n(rows[1] + C, w * C, output);
            if (++pending == stripe || y == end) {
                m = weights;
                pointwise<C, C, true, true>(line, dst + (y - pending) * w * C, w * pending, m);
                pending = 0;
            }
        }
    }

    // SAME stride-two has padding only at the right and bottom on even
    // dimensions. Max-pool is the skip path, padded with zero channels.
    template <int I, int O>
    static void reduce(const T* src, T* dst, T* line, int w, int h, int first, int end, const T*& m) {
        const T* weights = m + 10 * I;
        // Small maps fit in the existing line buffer. Project them as one
        // batch to reuse filters across row boundaries.
        const int pixels = (end - first) * (w / 2);
        const bool batch = pixels * I <= 8192;
        for (int y = first; y < end; ++y) {
            T* values = line + (batch ? (y - first) * w / 2 * I : 0);
            const T* row = src + 2 * y * w * I;
            T* out = dst + y * (w / 2) * O;
            for (int x = 0; x < w; x += 2) {
                const T* p = row + x * I;
                T* skip = out + (x / 2) * O;
                for (int c = 0; c < I; c += lanes) {
                    V acc = loadv(m + c);
                    for (int j = 0; j < (2 * y + 2 < h ? 3 : 2); ++j)
                        for (int i = 0; i < (x + 2 < w ? 3 : 2); ++i)
                            acc = madd(loadv(p + (j * w + i) * I + c),
                                       loadv(m + (1 + 3 * j + i) * I + c), acc);
                    storev(values + (x / 2) * I + c, acc);
                    storev(skip + c, vmax(vmax(loadv(p + c), loadv(p + I + c)),
                                          vmax(loadv(p + w * I + c), loadv(p + (w + 1) * I + c))));
                }
                std::fill(skip + I, skip + O, T{});
            }
            if (!batch) {
                const T* p = weights;
                pointwise<I, O, true, true>(line, out, w / 2, p);
            }
        }
        m = weights;
        if (batch)
            pointwise<I, O, true, true>(line, dst + first * (w / 2) * O, pixels, m);
        else
            m += (I + 2) * O;
    }

    // Expanding 4x4 to 12x12 by edge replication gives identical first and
    // second stride-two windows along both axes. Project 25 distinct windows
    // and restore the 6x6 shape before the next spatial filter.
    template <int C> static void reduce_extended(T* data, T* tmp, const T*& m) {
        static_assert(2 * 25 * C <= 8192);
        constexpr int sample[5][3] = {{0, 0, 0}, {0, 1, 2}, {2, 3, 3}, {3, 3, 3}, {3, 3, 3}};
        T* skip = tmp + 25 * C;
        for (int y = 0; y < 5; ++y) {
            const T* rows[] = {data + 4 * sample[y][0] * C, data + 4 * sample[y][1] * C,
                               data + 4 * sample[y][2] * C};
            for (int x = 0; x < 5; ++x) {
                const int p = (y * 5 + x) * C;
                const int a = sample[x][0] * C, b = sample[x][1] * C;
                for (int c = 0; c < C; c += lanes) {
                    V acc = loadv(m + c);
                    for (int j = 0; j < (y == 4 ? 2 : 3); ++j)
                        for (int i = 0; i < (x == 4 ? 2 : 3); ++i)
                            acc = madd(loadv(rows[j] + sample[x][i] * C + c),
                                       loadv(m + (1 + 3 * j + i) * C + c), acc);
                    storev(tmp + p + c, acc);
                    storev(skip + p + c, vmax(vmax(loadv(rows[0] + a + c), loadv(rows[0] + b + c)),
                                              vmax(loadv(rows[1] + a + c), loadv(rows[1] + b + c))));
                }
            }
        }
        m += 10 * C;
        pointwise<C, C, true, true>(tmp, skip, 25, m);
        for (int y = 0; y < 6; ++y) {
            const T* row = skip + std::max(0, y - 1) * 5 * C;
            std::copy_n(row, C, data + y * 6 * C);
            std::copy_n(row, 5 * C, data + (y * 6 + 1) * C);
        }
    }

    template <int channels>
    static const T* stem(const fd_image& im, const Roi& roi, T* a, T* work, const T* m, int lane,
                         bool split) {
        constexpr int side = channels == 1 ? crop_side : 192;
        constexpr int half = side / 2, stride = half * 16, row = side * channels;
        // When split, overlap two residuals and the stride-two filter.
        const int begin = lane ? half / 2 - 2 : 0;
        const int height = split ? (half / 2 + (lane ? 2 : 3)) : half;
        T* tmp = work + height * stride;
        constexpr int extra = 3 * (half + 2) * 16 + stride;
        static_assert((half / 2 + 3) * stride + extra <= scratch && half * stride + extra <= capacity);
        for (int y = 0; y < height; ++y) {
            const int first = 2 * (y + begin), rows = first == side - 2 ? 2 : 3;
            if (y)
                std::copy_n(tmp + 2 * row, row, tmp);
            const int keep = y != 0;
            if constexpr (channels == 1)
                crop_luma(im, roi, tmp + keep * row, first + keep, first + rows, side);
            else
                crop(im, roi, tmp + keep * row, first + keep, first + rows);
            T* d = work + y * stride;
            int x = 0;
            if constexpr (lanes == 8)
                for (; x + 12 < side; x += 12)
                    stem_stride2<6, false, channels>(tmp + x * channels, row, d + x * 8, m, m + 16, rows,
                                                     3 * channels);
            for (; x + 8 < side; x += 8)
                stem_stride2<4, false, channels>(tmp + x * channels, row, d + x * 8, m, m + 16, rows,
                                                 3 * channels);
            for (; x < side; x += 2)
                stem_stride2<1, false, channels>(tmp + x * channels, row, d + x * 8, m, m + 16, rows,
                                                 (x == side - 2 ? 2 : 3) * channels);
        }
        m += 16 * (1 + 9 * channels);
        if constexpr (channels == 1 && !close_up)
            m += 16 * 28; // The alternate RGB stem precedes the shared PReLU.
        Features<T>::template prelu<16>(work, height * half, m);
        for (int i = 0; i < 2; ++i)
            residual<16>(work, work, tmp, half, height, 0, height, m);
        const int trim = lane ? 2 : 0;
        reduce<16, 32>(work + trim * stride, a + lane * (side / 4) * (side / 8) * 32, tmp, half,
                       height - trim, 0, split ? side / 8 : side / 4, m);
        return m;
    }

    template <int C> static void two_blocks(T* a, T* temp, int size, const T*& m) {
        for (int i = 0; i < 2; ++i)
            residual<C>(a, a, temp, size, size, 0, size, m);
    }

    template <int C> static void shrink(T* a, T* temp, int size, const T*& m) {
        pointwise<C, 32, false, true>(a, temp, size * size, m);
        residual<32>(temp, temp, a, size, size, 0, size, m);
        std::copy_n(temp, size * size * 32, a);
    }

    struct Band {
        T *src, *dst, *temp;
        int lane;
        PairBarrier* sync;
        void advance() {
            std::swap(src, dst);
            if (sync)
                sync->wait();
        }
        // Extend a centred feature grid while keeping the model's original
        // coordinate scale. Each lane owns disjoint rows.
        template <int N, int border = 2, int channels = 64> void extend() {
            constexpr int size = N + 2 * border;
            const int first = lane * size / 2, end = sync ? first + size / 2 : size;
            for (int y = first; y < end; ++y) {
                const T* row = src + std::clamp(y - border, 0, N - 1) * N * channels;
                T* d = dst + y * size * channels;
                std::copy_n(row, N * channels, d + border * channels);
                for (int x = 0; x < border; ++x) {
                    std::copy_n(row, channels, d + x * channels);
                    std::copy_n(row + (N - 1) * channels, channels, d + (N + border + x) * channels);
                }
            }
            advance();
        }
        template <int I, int O> void stage(int size, const T*& m) {
            const int first = lane * size / 2, end = sync ? first + size / 2 : size;
            if constexpr (I != O) {
                reduce<I, O>(src, dst, temp, 2 * size, 2 * size, first, end, m);
                advance();
            }
            for (int j = 0; j < 2; ++j) {
                residual<O>(src, dst, temp, size, size, first, end, m);
                advance();
            }
        }
    };

    static const T* body(T* a, const T* m, int lane, PairBarrier* sync, float* predictions,
                         const uint16_t* tail, bool mono, int size, bool programmed) {
        [[maybe_unused]] const T* first = m;
        T* data = a + plane;
        if (!sync && !lite)
            std::copy_n(a, size * size * 32, data);
        T* tmp = a + (sync ? 3 : 2) * plane + lane * 8192;
        Band band{sync ? a : data, data, tmp, lane, sync};
        // Keep the first tensor alive for both eye windows.
        if constexpr (lite) {
            // The two lanes have already joined after the stem. One lane
            // runs the compact trunk, then both read the same predictions.
            if (lane != 0) {
                sync->wait();
                return nullptr;
            }
            constexpr int eye_size = crop_side / 4, reduced = eye_size / 2;
            static_assert(reduced <= 12 && reduced % 2 == 0);
            residual<32>(a, data, tmp, eye_size, eye_size, 0, eye_size, m);
            reduce<32, 64>(data, data, tmp, eye_size, eye_size, 0, reduced, m);
            band = Band{data, a + eye_size * eye_size * 32, tmp, 0, nullptr};
            if constexpr (lite64) {
                // Preserve the 16x16 eye plane. Keep the spatial reductions
                // at 8x8 and 4x4 until the last two downsampling stages.
                static_assert(eye_size * eye_size * 32 <= plane);
                residual<64>(data, data, tmp, 8, 8, 0, 8, m);
                reduce<64, lite64_channels>(data, data, tmp, 8, 8, 0, 4, m);
                residual<lite64_channels>(data, data, tmp, 4, 4, 0, 4, m);
            } else {
                band.template extend<reduced, (12 - reduced) / 2>();
                residual<64>(band.src, band.src, tmp, 12, 12, 0, 12, m);
                reduce<64, 128>(band.src, band.src, tmp, 12, 12, 0, 6, m);
                residual<128>(band.src, band.src, tmp, 6, 6, 0, 6, m);
                band.template extend<6, 3, 128>();
            }
        } else {
            if (sync) {
                const int y = lane * size / 2;
                residual<32>(a, data, tmp, size, size, y, y + size / 2, m);
                sync->wait();
                band.src = data;
                band.dst = data + plane;
                residual<32>(band.src, band.dst, tmp, size, size, y, y + size / 2, m);
                band.advance();
            } else {
                two_blocks<32>(data, tmp, size, m);
            }
            if constexpr (close_up) {
                // Retain 28x28 for eye alignment. Expand to the original grid
                // only after the expensive 128-channel blocks on the 8x8 map.
                static_assert(near_side == 112 && 28 * 28 * 32 + 16 * 16 * 64 <= plane);
                const int y = lane * 7;
                reduce<32, 64>(band.src, band.dst, tmp, 28, 28, y, sync ? y + 7 : 14, m);
                band.advance();
                if (!sync)
                    band.dst = a + 28 * 28 * 32;
                band.template extend<14, 1>();
                band.template stage<64, 64>(16, m);
                band.template stage<64, 128>(8, m);
                band.template extend<8, 2, 128>();
            } else if (size == 32) {
                const int y = lane * 8;
                reduce<32, 64>(band.src, band.dst, tmp, 32, 32, y, sync ? y + 8 : 16, m);
                band.advance();
                // The compact eye tensor leaves enough space in the first
                // plane for a 20x20 feature map on the single-thread path.
                static_assert(32 * 32 * 32 + 20 * 20 * 64 <= plane && luma_side == 128);
                if (!sync)
                    band.dst = a + 32 * 32 * 32;
                band.template extend<16>();
                band.template stage<64, 64>(20, m);
                band.template extend<20>();
                if (!sync)
                    band.dst = band.src;
            } else {
                band.template stage<32, 64>(24, m);
            }
            if constexpr (!close_up)
                band.template stage<64, 128>(12, m);
        }
        if (lane == 0) {
            constexpr int C = lite64 ? lite64_channels : 128;
            T* p = band.src;
            if constexpr (lite64)
                reduce_extended<C>(p, tmp, m);
            else
                reduce<C, C>(p, p, tmp, 12, 12, 0, 6, m);
            if (lite && programmed)
                residual<C>(p, p, tmp, 6, 6, 0, 6, m);
            else
                two_blocks<C>(p, tmp, 6, m);
            reduce<C, C>(p, p, tmp, 6, 6, 0, 3, m);
            if (lite && programmed)
                residual<C>(p, p, tmp, 3, 3, 0, 3, m);
            else
                two_blocks<C>(p, tmp, 3, m);
            shrink<C>(p, tmp, 3, m);
            if constexpr (lite64)
                assert(size_t(m - first) == lite64_body);
            else
                assert(size_t(m - first) == face_weights - 2096 - (lite ? lite_removed : 0) -
                                                (programmed ? programmed_removed : 0));
            if (mono) {
                constexpr size_t full = close_up ? near_outputs : mono_outputs;
                const size_t outputs = lite64 ? lite64_outputs : programmed ? programmed_outputs : full;
                const uint16_t* map = tail + outputs - face_rows;
                float unique[unique_rows];
                if (lite && programmed) {
                    // Keep the low-rank intermediate in FP32, including on FP16 CPUs.
                    float hidden[programmed_rank];
                    regress<288>(p, tail, hidden, programmed_rank);
                    regress<programmed_rank>(hidden, tail + programmed_rank * 289, unique, unique_rows);
                } else
                    regress<288>(p, tail, unique, unique_rows);
                for (size_t i = 0; i < face_rows; ++i)
                    predictions[i] = unique[map[i]];
            } else
                regress<288>(p, tail, predictions, face_rows);
        }
        if (sync)
            sync->wait();
        return band.src;
    }

    template <int N, class In>
    static void regress(const In* input, const uint16_t* weights, float* output, int rows) {
        static_assert(N % 16 == 0);
        alignas(64) float values[N], coeff[N + 1];
        for (int i = 0; i < N; ++i)
            values[i] = scalar(input[i]);
        const int done = regress_pairs(values, weights, output, rows, N);
        weights += done * (N + 1);
        for (int row = done; row < rows; ++row, weights += N + 1) {
            widen(weights, coeff, N + 1);
            float acc[16] = {};
            for (int i = 0; i < N; i += 16)
                for (int j = 0; j < 16; ++j)
                    acc[j] += values[i + j] * coeff[1 + i + j];
            float sum = coeff[0];
            for (float v : acc)
                sum += v;
            output[row] = sum;
        }
    }

    // The 71 model vertices define a rotated rectangle in the retained
    // feature map. Eye predictions use 64x64 coordinates within it.
    struct Window {
        float x, y, ux, uy, vx, vy;
    };

    static Window eye_window(const float* xy, int eye) {
        const float sign = eye ? -1.f : 1.f;
        const float r = std::atan2(sign * (xy[17] - xy[1]), sign * (xy[16] - xy[0]));
        const float c = std::cos(r), s = std::sin(r);
        float left = 1e9f, right = -1e9f, top = left, bottom = right;
        for (int i = 0; i < 71; ++i) {
            const float u = xy[2 * i], v = xy[2 * i + 1];
            const float x = u * c + v * s, y = v * c - u * s;
            left = std::min(left, x);
            right = std::max(right, x);
            top = std::min(top, y);
            bottom = std::max(bottom, y);
        }
        const float cx = 0.5f * (left + right), cy = 0.5f * (top + bottom);
        const float w = 1.5f * (right - left) / 64, h = 1.5f * (bottom - top) / 64;
        return {cx * c - cy * s, cx * s + cy * c, w * c, w * s, -h * s, h * c};
    }

    static void sample_eye(const T* a, T* data, const Window& win, int size) {
        constexpr int grid = lite ? 8 : 16;
        for (int j = 0; j < grid; ++j) {
            for (int i = 0; i < grid; ++i) {
                float u, v;
                if constexpr (lite) {
                    // Sample eight aligned positions per axis directly in
                    // the retained feature map, in the 192px coordinate system.
                    const float x = (i - 3.5f) * 8, y = (j - 3.5f) * 8;
                    constexpr float factor = float(crop_side / 4) / lite_span;
                    u = (win.x + x * win.ux + y * win.vx - 96) * factor + 23.5f;
                    v = (win.y + x * win.uy + y * win.vy - 96) * factor + 23.5f;
                } else {
                    u = win.x * 0.25f + (i - 7.5f) * win.ux + (j - 7.5f) * win.vx - 0.5f;
                    v = win.y * 0.25f + (i - 7.5f) * win.uy + (j - 7.5f) * win.vy - 0.5f;
                }
                T* d = data + (grid * j + i) * 32;
                if (!(u >= 0 && v >= 0 && u <= 47 && v <= 47)) {
                    std::fill_n(d, 32, T{});
                    continue;
                }
                const float border = (48 - size) / 2;
                u = std::clamp(u - border, 0.f, float(size - 1));
                v = std::clamp(v - border, 0.f, float(size - 1));
                const int x = std::min(int(u), size - 2), y = std::min(int(v), size - 2);
                const float fx = u - x, fy = v - y;
                const T* p = a + (y * size + x) * 32;
                for (int k = 0; k < 32; ++k) {
                    const float tl = scalar(p[k]), bl = scalar(p[k + size * 32]);
                    const float t = tl + fx * (scalar(p[k + 32]) - tl);
                    const float b = bl + fx * (scalar(p[k + (size + 1) * 32]) - bl);
                    d[k] = encode(t + fy * (b - t));
                }
            }
        }
    }

    // Pool 2x2 neighbouring feature vectors for the two independent
    // learned iris regressors. They use the current frame's eye patches.
    static void pool_eye(const T* input, T* out) {
        const auto quarter = dup(encode(0.25f));
        for (int y = 0; y < 16; y += 2)
            for (int x = 0; x < 16; x += 2)
                for (int c = 0; c < 32; c += lanes) {
                    const T* p = input + (16 * y + x) * 32 + c;
                    V top = residual_add(loadv(p), loadv(p + 32));
                    V bottom = residual_add(loadv(p + 512), loadv(p + 544));
                    storev(out, madd(residual_add(top, bottom), quarter, dup(T{})));
                    out += lanes;
                }
    }

    static void eye_cnn(T* data, const T* m, const uint16_t* tail, int eye, float* xy) {
        T* temp = data + 8192;
        m += eye * iris_weights;
        [[maybe_unused]] const T* first = m;
        two_blocks<32>(data, temp, 16, m);
        reduce<32, 64>(data, data, temp, 16, 16, 0, 8, m);
        two_blocks<64>(data, temp, 8, m);
        reduce<64, 128>(data, data, temp, 8, 8, 0, 4, m);
        two_blocks<128>(data, temp, 4, m);
        reduce<128, 128>(data, data, temp, 4, 4, 0, 2, m);
        two_blocks<128>(data, temp, 2, m);
        shrink<128>(data, temp, 2, m);
        assert(m - first == iris_weights);
        regress<128>(data, tail + eye * 258, xy, 2);
    }

    static void iris(const T* a, T* data, [[maybe_unused]] const T* m, const uint16_t* tail,
                     const float* predictions, int eye, float* result, int size) {
        const Window win = eye_window(predictions + 215 + eye * 142, eye);
        sample_eye(a, data, win, size);
        float xy[2];
        if constexpr (close_up) {
            if constexpr (!lite)
                pool_eye(data, data);
            regress<near_eye>(data, tail + eye * 2 * (near_eye + 1), xy, 2);
        } else {
            eye_cnn(data, m, tail, eye, xy);
        }
        result[0] = win.x + win.ux * (xy[0] - 32) + win.vx * (xy[1] - 32);
        result[1] = win.y + win.uy * (xy[0] - 32) + win.vy * (xy[1] - 32);
    }

    static void run(const fd_image& im, const Roi& roi, fd_landmark_result& out, T* a, const T* weights,
                    const uint16_t* tail, Workers* pair, bool mono, bool programmed = false) {
        alignas(64) float predictions[face_rows];
        float eyes[4];
        const T* iris_weights_start =
            close_up ? nullptr : weights + (mono ? mono_features : features) - 2 * iris_weights;
        const uint16_t* iris_tail =
            tail + (programmed ? programmed_head : (mono ? unique_rows : face_rows) * 289);
        // scale = box long side / 128. At 96 source pixels both faces in
        // a typical 360p close-up can still use the 128px luminance crop.
        const int size = close_up || (mono && roi.scale >= 0.75f) ? crop_side / 4 : 48;
        Roi sample = roi;
        if constexpr (lite)
            sample.scale *= float(lite_span) / crop_side;
        auto start = [&](T* work, int lane) {
            if constexpr (!close_up) {
                if (size != crop_side / 4)
                    return stem<3>(im, roi, a, work, weights + (mono ? mono_stem : 0), lane,
                                   pair != nullptr);
            }
            return stem<1>(im, sample, a, work, weights, lane, pair != nullptr);
        };
        if (pair) {
            PairBarrier barrier;
            pair->run([&](int lane) {
                const T* m = start(a + plane + lane * scratch, lane);
                barrier.wait();
                body(a, m, lane, &barrier, predictions, tail, mono, size, programmed);
                if (predictions[0] >= 0)
                    iris(a, a + plane + lane * 16384, iris_weights_start, iris_tail, predictions, lane,
                         eyes + 2 * lane, size);
            });
        } else {
            const T* m = start(a, 0);
            body(a, m, 0, nullptr, predictions, tail, mono, size, programmed);
            if (predictions[0] >= 0)
                for (int i = 0; i < 2; ++i)
                    iris(a, a + plane, iris_weights_start, iris_tail, predictions, i, eyes + 2 * i,
                         size);
        }
        out.presence = 1.f / (1.f + std::exp(-predictions[0]));
        if (!(predictions[0] >= 0))
            return;
        for (int i = 0; i < 106; ++i) {
            const float* xy = i < 104 ? predictions + 1 + i * 2 : eyes + (i - 104) * 2;
            roi.project(xy[0], xy[1], out.points[2 * i], out.points[2 * i + 1]);
        }
        out.count = 106;
        pose(roi, predictions + 209, out);
    }
};
} // namespace attention
} // namespace fd::mesh
