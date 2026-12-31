#include "kernels.h"
#include "model_io.h"
#include "pipeline.h"
#include "pixel_batch.h"

#if defined(__AVX2__) && defined(__GNUC__) && !defined(__F16C__)
#include <cpuid.h>
#endif
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

namespace {
using namespace fd::kernels;
constexpr size_t params = 754951;
// Keep the heavily reused layers expanded. All remaining weights stay in
// their on-disk binary16 format until immediately before FP32 computation.
constexpr size_t hot_count = 129232;
constexpr size_t last_stage_count = 111616;
constexpr size_t head_offset = hot_count + 3 * last_stage_count;
static_assert(head_offset + 567 * 513 == params);
constexpr size_t plane64 = 64 * 64 * 32;
constexpr size_t workspace_floats = plane64 + 32 * 32 * 32;
constexpr float degrees = 57.295779513f;

bool unpack(const char* path, float* hot, uint16_t* tail) {
    fd::ModelReader model(path);
    constexpr size_t count = params - hot_count;
    return model.type("FDM20002") && model.half(hot, hot_count) &&
           model.read(tail, count * sizeof(*tail)) && model.complete() &&
           std::all_of(tail, tail + count, [](uint16_t x) { return (x & 0x7c00) != 0x7c00; });
}

#if defined(__AVX2__) && defined(__GNUC__) && !defined(__F16C__)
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
    static const bool f16c = [] {
        unsigned a, b, c, d;
        return __get_cpuid(1, &a, &b, &c, &d) && (c & bit_F16C);
    }();
    if (f16c) {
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

template <int C> void prelu(float* a, int pixels, const float*& m) {
    for (int i = 0; i < pixels; ++i, a += C)
        for (int j = 0; j < C; j += lanes) {
            auto v = loadv(a + j);
            storev(a + j, madd(vmin(dup(0), v), loadv(m + j), vmax(dup(0), v)));
        }
    m += C;
}

// Process adjacent output pixels together to reuse each filter vector.
// The skip projection reuses the input buffer, so write it after all reads.
template <int I, int O, int P>
void down_row(float* a, float*& dst, float*& skip, int side, const float* b, const float* m, int start,
              int end) {
    constexpr int C = O / 2;
    for (int x = start; x < end; x += 2 * P, dst += C * P, skip += O * P) {
        const float* p = a + x * I;
        for (int o = 0; o < C; o += 16) {
            V sums[P][groups];
            for (int t = 0; t < P; ++t)
                for (int k = 0; k < groups; ++k)
                    sums[t][k] = loadv(b + o + k * lanes);
            for (int dy = 0; dy < 2; ++dy) {
                const float* r = p + dy * side * I;
                const float* filter = m + o * 4 * I + dy * 2 * I * 16;
                accumulate<2 * I, 2 * I>(r, filter, sums);
            }
            for (int t = 0; t < P; ++t)
                for (int k = 0; k < groups; ++k) {
                    auto v = sums[t][k];
                    const float* slopes = m + 4 * I * C + o + k * lanes;
                    storev(dst + t * C + o + k * lanes,
                           madd(vmin(dup(0), v), loadv(slopes), vmax(dup(0), v)));
                }
        }
        for (int t = 0; t < P; ++t) {
            const float* q = p + 2 * t * I;
            float* target = skip + t * O;
            for (int i = 0; i < I; i += lanes)
                storev(target + i, vmax(vmax(loadv(q + i), loadv(q + i + I)),
                                        vmax(loadv(q + i + side * I), loadv(q + i + (side + 1) * I))));
            std::fill(target + I, target + O, 0.f);
        }
    }
}

template <int I, int O>
void down_strip(float* a, float*& dst, float*& skip, int side, const float* b, const float* m) {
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

template <int I, int O> void down(float* a, float* dst, int side, const float*& m) {
    const float* b = m;
    m += O / 2;
    float* skip = a;
    for (int y = 0; y < side; y += 2) {
        down_strip<I, O>(a + y * side * I, dst, skip, side, b, m);
    }
    m += (4 * I + 1) * (O / 2);
}

template <int I, int O> void stage(float* a, float* tmp, int side, int blocks, const float*& m) {
    const int pixels = side * side;
    for (int i = 0; i < blocks; ++i) {
        if (i == 0) {
            down<I, O>(a, tmp, 2 * side, m);
        } else
            pointwise<O, O / 2, false, true>(a, tmp, pixels, m);
        float* dw = a + pixels * O;
        if (side >= 4) {
            constexpr int c = O / 2;
            float* ring = dw + pixels * c;
            assert(ring + 3 * (side + 2) * c <= tmp);
            stream_spatial<c, false>(ring, dw, side, side, m, [&](int y, float* row) {
                std::copy_n(tmp + y * side * c, side * c, row);
            });
            m += 10 * c;
        } else
            spatial<O / 2, false>(tmp, dw, side, side, m);
        pointwise<O / 2, O, true, true>(dw, a, pixels, m);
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

struct Roi {
    float cx, cy, scale, cosine, sine;
    void project(float u, float v, float& x, float& y) const {
        x = cx + scale * ((u - 128) * cosine - (v - 128) * sine);
        y = cy + scale * ((u - 128) * sine + (v - 128) * cosine);
    }
};

#if FD_VECTOR_PIXELS
template <int format>
void crop_pixels(const fd_image& im, const Roi& roi, float* dst, int begin, int end) {
    using namespace fd::pixel_batch;
    F index{};
    for (int i = 0; i < width; ++i)
        index[i] = i - 127.5f;
    for (int y = begin; y < end; ++y) {
        const float v = y - 127.5f;
        for (int x = 0; x < 256; x += width, dst += 3 * width) {
            const F u = index + float(x);
            crop_group<format>(im, roi.cx + roi.scale * (u * roi.cosine - v * roi.sine),
                               roi.cy + roi.scale * (u * roi.sine + v * roi.cosine), dst);
        }
    }
}
#endif

void crop(fd_image im, const Roi& roi, float* dst, int begin, int end) {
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
        for (int x = 0; x < 256; ++x, dst += 3) {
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

// y is the projected input row. The depthwise layer can now emit y-1.
// Slot zero initially holds the top border, and a final zero row flushes it.
template <int C, int side>
void finish_row(float* ring, int y, float* line, float* dst, const float* dw) {
    constexpr int pitch = (side + 2) * C;
    const float* rows[] = {ring + ((y - 1) % 3) * pitch, ring + (y % 3) * pitch,
                           ring + ((y + 1) % 3) * pitch};
    spatial_row<C, false>(rows, line, side, dw);
    const float* expand = dw + 10 * C;
    pointwise<C, 2 * C, true, true>(line, dst, side, expand);
}

void first_row(const float* pixels, float* dst, const float* m, int rows) {
    const float* b = m;
    m += 16;
    int x = 0;
    if constexpr (lanes == 8)
        for (; x + 12 < 256; x += 12)
            rgb_stride2<6, false>(pixels + x * 3, 256 * 3, dst + x * 8, b, m, rows, 9);
    for (; x + 8 < 256; x += 8)
        rgb_stride2<4, false>(pixels + x * 3, 256 * 3, dst + x * 8, b, m, rows, 9);
    for (; x < 256; x += 2)
        rgb_stride2<1, false>(pixels + x * 3, 256 * 3, dst + x * 8, b, m, rows, x == 254 ? 6 : 9);
    m += 16 * 27;
    prelu<16>(dst, 128, m);
}

// The four 128x128 residual blocks each delay one row. Six skip rows
// cover those four delays and one pair for the stride-two layer. Only
// the resulting 64x64 feature map needs a full plane.
void stream64(const fd_image& im, const Roi& roi, float* a, const float*& m) {
    constexpr int rgb_pitch = 256 * 3, stride = 128 * 16;
    constexpr int pitch = (128 + 2) * 8, small_pitch = (64 + 2) * 16;
    constexpr int first_params = 16 * (1 + 27 + 1), block_params = (16 + 2 + 10) * 8 + (8 + 2) * 16;
    constexpr int down_params = (4 * 16 + 2) * 16;
    constexpr int residual_params = (32 + 2 + 10) * 16 + (16 + 2) * 32;
    float* rgb = a + plane64;
    float* stem = rgb + 3 * rgb_pitch;
    float* rings = stem + 6 * stride;
    float* shrink = rings + 4 * 3 * pitch;
    float* line = shrink + 3 * small_pitch;
    static_assert(plane64 + 3 * rgb_pitch + 6 * stride + 12 * pitch + 3 * small_pitch + 1024 <=
                  workspace_floats);
    std::fill(rings, line, 0.f);
    const float* blocks = m + first_params;
    const float* lower = blocks + 4 * block_params;
    const float* dw = lower + down_params;

    for (int tick = 0; tick < 128 + 4; ++tick) {
        if (tick < 128) {
            if (tick == 0)
                crop(im, roi, rgb, 0, 3);
            else {
                std::copy_n(rgb + 2 * rgb_pitch, rgb_pitch, rgb);
                crop(im, roi, rgb + rgb_pitch, 2 * tick + 1, std::min(2 * tick + 3, 256));
            }
            first_row(rgb, stem + (tick % 6) * stride, m, tick == 127 ? 2 : 3);
        }
        for (int j = 0; j < 4; ++j) {
            const int y = tick - j;
            if (y < 0 || y > 128)
                continue;
            const float* p = blocks + j * block_params;
            float* ring = rings + j * 3 * pitch;
            float* dst = ring + ((y + 1) % 3) * pitch + 8;
            if (y < 128)
                pointwise<16, 8, false, true>(stem + (y % 6) * stride, dst, 128, p);
            else {
                std::fill_n(dst, 128 * 8, 0.f);
                p += (16 + 2) * 8;
            }
            if (y > 0)
                finish_row<8, 128>(ring, y, line, stem + ((y - 1) % 6) * stride, p);
        }
        const int row = tick - 4;
        if (row >= 1 && row % 2 == 1) {
            const int y = row / 2;
            float* dst = shrink + ((y + 1) % 3) * small_pitch + 16;
            float* skip = a + y * stride;
            down_strip<16, 32>(stem + ((row - 1) % 6) * stride, dst, skip, 128, lower, lower + 16);
            if (y > 0)
                finish_row<16, 64>(shrink, y, line, a + (y - 1) * stride, dw);
        }
    }
    std::fill_n(shrink + (65 % 3) * small_pitch + 16, 64 * 16, 0.f);
    finish_row<16, 64>(shrink, 64, line, a + 63 * stride, dw);
    m = dw + 10 * 16 + (16 + 2) * 32;
    for (int j = 0; j < 4; ++j) {
        std::fill_n(shrink, 3 * small_pitch, 0.f);
        for (int y = 0; y <= 64; ++y) {
            float* dst = shrink + ((y + 1) % 3) * small_pitch + 16;
            if (y < 64) {
                const float* p = m;
                pointwise<32, 16, false, true>(a + y * stride, dst, 64, p);
            } else
                std::fill_n(dst, 64 * 16, 0.f);
            if (y > 0)
                finish_row<16, 64>(shrink, y, line, a + (y - 1) * stride, m + (32 + 2) * 16);
        }
        m += residual_params;
    }
}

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
} // namespace

struct fd_mesh {
    alignas(64) float weights[hot_count];
    alignas(64) uint16_t tail[params - hot_count];
    std::shared_ptr<fd::Arena> arena;
    struct Pool;
    std::unique_ptr<Pool> pool;

    float* workspace(int index = 0) const { return arena->begin() + index * workspace_floats; }

    void forward(const fd_image& image, const Roi& roi, int count, fd_landmark_result& out,
                 float* a) const {
        const float* m = weights;
        stream64(image, roi, a, m);
        float* tmp = a + plane64;
        stage<32, 64>(a, tmp, 32, 5, m);
        stage<64, 128>(a, tmp, 16, 5, m);
        assert(m == weights + hot_count);
        // At 8x8 and below the input fits in 16x16x128 floats. Use the
        // released part of the plane for just one stage's coefficients.
        constexpr size_t small_plane = 16 * 16 * 128;
        constexpr size_t offset = small_plane + 8 * 8 * 64;
        static_assert(offset + last_stage_count <= workspace_floats);
        const uint16_t* src = tail;
        for (int side : {8, 4, 2}) {
            widen(src, a + offset, last_stage_count);
            m = a + offset;
            stage<128, 128>(a, a + small_plane, side, 5, m);
            assert(m == a + offset + last_stage_count);
            src += last_stage_count;
        }
        assert(src == tail + head_offset - hot_count);
        widen(src, a + 512, 513 + 566);
        m = a + 512;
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
                  float* scratch) const {
        const float angle = std::atan2(f.points[3] - f.points[1], f.points[2] - f.points[0]);
        Roi roi{f.x + f.width / 2, f.y + f.height / 2, 1.5f * std::max(f.width, f.height) / 256,
                std::cos(angle), std::sin(angle)};
        forward(image, roi, count, out, scratch);
    }
};

// One caller dispatches a frame and participates in the work. Threads and
// scratch storage are created at initialization. No frame pointers survive run().
struct fd_mesh::Pool {
    const fd_mesh& mesh;
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable ready, done;
    bool stop = false;
    unsigned generation = 0;
    int pending = 0;
    std::atomic<int> next{0};
    const fd_image* image = nullptr;
    const fd_face* faces = nullptr;
    fd_landmark_result* results = nullptr;
    int n = 0, points = 0;

    explicit Pool(const fd_mesh& m) : mesh(m) {}
    void start(int extra) {
        threads.reserve(extra);
        for (int i = 0; i < extra; ++i) {
            threads.emplace_back([this, i] {
                unsigned seen = 0;
                std::unique_lock<std::mutex> lock(mutex);
                for (;;) {
                    ready.wait(lock, [&] { return stop || seen != generation; });
                    if (stop)
                        return;
                    seen = generation;
                    lock.unlock();
                    consume(mesh.workspace(i + 1));
                    lock.lock();
                    if (--pending == 0)
                        done.notify_one();
                }
            });
        }
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        ready.notify_all();
        for (auto& t : threads)
            t.join();
    }
    void consume(float* work) {
        for (;;) {
            const int i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= n)
                break;
            mesh.evaluate(*image, faces[i], points, results[i], work);
        }
    }
    void run(const fd_image& im, const fd_face* input, int size, int count, fd_landmark_result* out,
             float* caller) {
        std::unique_lock<std::mutex> lock(mutex);
        image = &im;
        faces = input;
        results = out;
        n = size;
        points = count;
        next = 0;
        pending = int(threads.size());
        ++generation;
        lock.unlock();
        ready.notify_all();
        consume(caller);
        lock.lock();
        done.wait(lock, [&] { return pending == 0; });
        image = nullptr;
        faces = nullptr;
        results = nullptr;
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
        if (!unpack(path, mesh->weights, mesh->tail))
            return FD_MODEL_ERROR;
        const size_t needed = workspace_floats * workers;
        mesh->arena = engine ? fd::share_arena(engine, needed) : std::make_shared<fd::Arena>();
        if (!mesh->arena)
            return FD_INVALID;
        if (!engine)
            mesh->arena->reserve(needed);
        if (workers > 1) {
            mesh->pool.reset(new fd_mesh::Pool(*mesh));
            mesh->pool->start(workers - 1);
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
size_t fd_mesh_memory_bytes(const fd_mesh* mesh) {
    if (!mesh)
        return 0;
    const auto* p = mesh->pool.get();
    return sizeof(fd_mesh) + mesh->arena->bytes() +
           (p ? sizeof(*p) + p->threads.capacity() * sizeof(std::thread) : 0);
}
int fd_landmarks(fd_mesh* mesh, const fd_image* im, const fd_face* f, int count,
                 fd_landmark_result* out) {
    if (!out)
        return FD_INVALID;
    *out = {};
    if (!mesh || !im || !f || !fd::valid_image(*im) || !valid_count(count) || !valid_face(*f, *im))
        return FD_INVALID;
    mesh->evaluate(*im, *f, count, *out, mesh->workspace());
    return FD_OK;
}
int fd_landmarks_batch(fd_mesh* mesh, const fd_image* im, const fd_face* faces, int n, int count,
                       fd_landmark_result* out) {
    if (n < 0 || n > FD_CAPACITY || (n && !out))
        return FD_INVALID;
    if (n)
        std::fill_n(out, n, fd_landmark_result{});
    if (!mesh || !im || !fd::valid_image(*im) || !valid_count(count) || (n && !faces))
        return FD_INVALID;
    for (int i = 0; i < n; ++i)
        if (faces[i].source == FD_PREDICTED || !valid_face(faces[i], *im))
            return FD_INVALID;
    if (mesh->pool && n > 1)
        mesh->pool->run(*im, faces, n, count, out, mesh->workspace());
    else
        for (int i = 0; i < n; ++i)
            mesh->evaluate(*im, faces[i], count, out[i], mesh->workspace());
    return FD_OK;
}
}
