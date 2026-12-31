#pragma once
#include "mesh_features.h"
#include <cstring>

namespace fd::mesh {
void widen(const uint16_t* src, float* dst, size_t n);
void pose(const Roi& roi, const float* z, fd_landmark_result& out);

namespace attention {
constexpr size_t face_weights = 175152, iris_weights = 119296;
constexpr size_t features = face_weights + 2 * iris_weights;
constexpr size_t face_rows = 1 + 104 * 2 + 6 + 2 * 71 * 2;
constexpr size_t outputs = face_rows * 289 + 4 * 129;

#ifdef FD_ARM_FP16
void run_half(const fd_image&, const Roi&, fd_landmark_result&, float*, const uint16_t*, const uint16_t*,
              Workers*);
#endif

// The face head and both eye heads use the same pointwise/depthwise kernels.
// Only the two iris centers use local attention. No landmark is interpolated
// from other output coordinates.
template <class T> struct Network {
    using V = Vector<T>;
    static constexpr int lanes = vector_width<T>;
    static constexpr int plane = 48 * 48 * 32;
    static constexpr int scratch = workspace_floats - plane;
    static_assert(plane * 2 + 2 * 8192 <= workspace_floats);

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
            spatial_row<C, false>(rows, line, w, dw);
            T* output = dst + (y - 1) * w * C;
            if (dst != src)
                std::copy_n(rows[1] + C, w * C, output);
            m = weights;
            pointwise<C, C, true, true>(line, output, w, m);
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
        const bool batch = pixels * I <= 8192 && w <= 24;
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

    static const T* stem(const fd_image& im, const Roi& roi, T* a, T* work, const T* m, int lane) {
        constexpr int stride = 96 * 16, rgb = 192 * 3;
        // Preserve two rows on each side for the two 3x3 residuals, plus
        // the last stride-two tap. The retained output is shared by the eyes.
        const int begin = lane ? 46 : 0;
        const int height = lane ? 50 : 51;
        T* tmp = work + height * stride;
        static_assert(51 * stride + 3 * (96 + 2) * 16 + stride <= scratch);
        for (int y = 0; y < height; ++y) {
            const int first = 2 * (y + begin), rows = first == 190 ? 2 : 3;
            if (!y)
                crop(im, roi, tmp, first, first + 3);
            else {
                std::copy_n(tmp + 2 * rgb, rgb, tmp);
                crop(im, roi, tmp + rgb, first + 1, first + rows);
            }
            T* d = work + y * stride;
            int x = 0;
            if constexpr (lanes == 8)
                for (; x + 12 < 192; x += 12)
                    rgb_stride2<6, false>(tmp + x * 3, rgb, d + x * 8, m, m + 16, rows, 9);
            for (; x + 8 < 192; x += 8)
                rgb_stride2<4, false>(tmp + x * 3, rgb, d + x * 8, m, m + 16, rows, 9);
            for (; x < 192; x += 2)
                rgb_stride2<1, false>(tmp + x * 3, rgb, d + x * 8, m, m + 16, rows, x == 190 ? 6 : 9);
        }
        m += 16 * 28;
        Features<T>::template prelu<16>(work, height * 96, m);
        for (int i = 0; i < 2; ++i)
            residual<16>(work, work, tmp, 96, height, 0, height, m);
        const int trim = lane ? 2 : 0;
        reduce<16, 32>(work + trim * stride, a + lane * plane / 2, tmp, 96, height - trim, 0, 24, m);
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

    static void body(T* a, const T* m, int lane, PairBarrier* sync, float* predictions,
                     const uint16_t* tail) {
        [[maybe_unused]] const T* first = m;
        T* data = a + plane;
        if (!sync)
            std::copy_n(a, plane, data);
        T* tmp = a + (sync ? 3 : 2) * plane + lane * 8192;
        Band band{sync ? a : data, data, tmp, lane, sync};
        // After the first projection the 48x48 tensor stays live for both
        // attention windows. Alternate only the two released scratch planes.
        if (sync) {
            residual<32>(a, data, tmp, 48, 48, lane * 24, lane * 24 + 24, m);
            sync->wait();
            band.src = data;
            band.dst = data + plane;
            residual<32>(band.src, band.dst, tmp, 48, 48, lane * 24, lane * 24 + 24, m);
            band.advance();
        } else {
            two_blocks<32>(data, tmp, 48, m);
        }
        band.template stage<32, 64>(24, m);
        band.template stage<64, 128>(12, m);
        if (lane == 0) {
            T* p = band.src;
            reduce<128, 128>(p, p, tmp, 12, 12, 0, 6, m);
            two_blocks<128>(p, tmp, 6, m);
            reduce<128, 128>(p, p, tmp, 6, 6, 0, 3, m);
            two_blocks<128>(p, tmp, 3, m);
            shrink<128>(p, tmp, 3, m);
            assert(m - first == face_weights - 2096);
            regress<288>(p, tail, predictions, face_rows);
        }
        if (sync)
            sync->wait();
    }

    template <int N>
    static void regress(const T* input, const uint16_t* weights, float* output, int rows) {
        alignas(64) float values[N], coeff[N + 1];
        for (int i = 0; i < N; ++i)
            values[i] = scalar(input[i]);
        for (int row = 0; row < rows; ++row, weights += N + 1) {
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
    // 48x48 tensor. Eye predictions use 64x64 coordinates within it.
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

    static void iris(const T* a, T* data, const T* m, const uint16_t* tail, const float* predictions,
                     int eye, float* result) {
        const Window win = eye_window(predictions + 215 + eye * 142, eye);
        for (int j = 0; j < 16; ++j) {
            for (int i = 0; i < 16; ++i) {
                const float u = win.x * 0.25f + (i - 7.5f) * win.ux + (j - 7.5f) * win.vx - 0.5f;
                const float v = win.y * 0.25f + (i - 7.5f) * win.uy + (j - 7.5f) * win.vy - 0.5f;
                T* d = data + (16 * j + i) * 32;
                if (!(u >= 0 && v >= 0 && u <= 47 && v <= 47)) {
                    std::fill_n(d, 32, T{});
                    continue;
                }
                const int x = std::min(int(u), 46), y = std::min(int(v), 46);
                const float fx = u - x, fy = v - y;
                const T* p = a + (y * 48 + x) * 32;
                for (int k = 0; k < 32; ++k) {
                    const float tl = scalar(p[k]), bl = scalar(p[k + 48 * 32]);
                    const float t = tl + fx * (scalar(p[k + 32]) - tl);
                    const float b = bl + fx * (scalar(p[k + 49 * 32]) - bl);
                    d[k] = encode(t + fy * (b - t));
                }
            }
        }
        T* temp = data + 8192;
        m += face_weights + eye * iris_weights;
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
        float xy[2];
        regress<128>(data, tail + face_rows * 289 + eye * 258, xy, 2);
        result[0] = win.x + win.ux * (xy[0] - 32) + win.vx * (xy[1] - 32);
        result[1] = win.y + win.uy * (xy[0] - 32) + win.vy * (xy[1] - 32);
    }

    static void run(const fd_image& im, const Roi& roi, fd_landmark_result& out, T* a, const T* weights,
                    const uint16_t* tail, Workers* pair) {
        alignas(64) float predictions[face_rows];
        float eyes[4];
        if (pair) {
            PairBarrier barrier;
            pair->run([&](int lane) {
                const T* m = stem(im, roi, a, a + plane + lane * scratch, weights, lane);
                barrier.wait();
                body(a, m, lane, &barrier, predictions, tail);
                if (predictions[0] >= 0)
                    iris(a, a + plane + lane * 16384, weights, tail, predictions, lane, eyes + 2 * lane);
            });
        } else {
            stem(im, roi, a, a + plane, weights, 0);
            const T* m = stem(im, roi, a, a + plane, weights, 1);
            body(a, m, 0, nullptr, predictions, tail);
            if (predictions[0] >= 0)
                for (int i = 0; i < 2; ++i)
                    iris(a, a + plane, weights, tail, predictions, i, eyes + 2 * i);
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
