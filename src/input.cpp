#include "pipeline.h"
#include "pixel_batch.h"

namespace fd {
bool valid_image(const fd_image& im) {
    if (im.format < FD_BGR || im.format > FD_I420 || im.width < 128 || im.height < 128 ||
        im.width > 16384 || im.height > 16384 || !im.planes[0] || im.rotation < 0 || im.rotation > 270 ||
        im.rotation % 90)
        return false;
    if (im.format < FD_NV12)
        return im.strides[0] >= im.width * (im.format < FD_BGRA ? 3 : 4);
    if ((im.width | im.height) & 1 || im.strides[0] < im.width || !im.planes[1])
        return false;
    if (im.format == FD_I420)
        return im.planes[2] && im.strides[1] >= im.width / 2 && im.strides[2] >= im.width / 2;
    return im.strides[1] >= im.width;
}

Transform Transform::make(Rect r, int edge, bool square) {
    const float scale = float(edge) / std::max(r.w, r.h);
    const int w = std::max(1, int(std::round(r.w * scale)));
    const int h = std::max(1, int(std::round(r.h * scale)));
    const int pw = square ? edge : (w + 31) & ~31, ph = square ? edge : (h + 31) & ~31;
    return {r, pw, ph, (pw - w) / 2, (ph - h) / 2, w, h};
}

namespace {
struct Sample {
    int lo, hi;
    float f;
};
Sample coordinate(int p, int n, int size, int base) {
    const float x = std::clamp((p + 0.5f) * size / n - 0.5f, 0.f, float(size - 1));
    const int k = int(x);
    return {k + base, std::min(k + 1, size - 1) + base, x - k};
}

template <int bytes, bool rgb>
void packed(const fd_image& im, const Transform& t, const Sample* xs, float* dst) {
    const auto step = ptrdiff_t(im.strides[0]);
    for (int y = t.first_row(); y < t.end_row(); ++y) {
        auto sy = coordinate(y, t.scaled_h, t.roi.h, t.roi.y);
        const uint8_t* a = im.planes[0] + sy.lo * step;
        const uint8_t* b = im.planes[0] + sy.hi * step;
        float* row = dst + ((y + t.top) * t.width + t.left) * 3;
        for (int x = 0; x < t.scaled_w; ++x) {
            const auto sx = xs[x];
            for (int c = 0; c < 3; ++c) {
                int i = bytes * sx.lo + (rgb ? 2 - c : c), j = bytes * sx.hi + (rgb ? 2 - c : c);
                float l = a[i] + (int(a[j]) - a[i]) * sx.f;
                float h = b[i] + (int(b[j]) - b[i]) * sx.f;
                row[3 * x + c] = l + (h - l) * sy.f;
            }
        }
    }
}

#if FD_VECTOR_PIXELS
// A camera may deliver a landscape buffer for an upright portrait. Transform
// the two axes once, retaining the original interpolation order at the seam.
template <int format, bool transpose>
void camera(const fd_image& im, const Transform& t, const Sample* xs, float* dst) {
    using namespace pixel_batch;
    struct Axis {
        I lo, hi;
        F f;
    };
    Axis axis[1280 / width];
    const int groups = (t.scaled_w + width - 1) / width;
    auto start = [&](int g) { return std::min(g * width, t.scaled_w - width); };
    for (int g = 0; g < groups; ++g) {
        for (int i = 0; i < width; ++i) {
            const Sample x = xs[start(g) + i];
            axis[g].lo[i] = x.lo;
            axis[g].hi[i] = x.hi;
            axis[g].f[i] = x.f;
        }
        if (im.rotation == 90 || im.rotation == 180) {
            const int last = (transpose ? im.height : im.width) - 1;
            axis[g].lo = last - axis[g].lo;
            axis[g].hi = last - axis[g].hi;
        }
    }
    auto read = [&](I u, int v) {
        const I x = transpose ? I{} + v : u;
        const I y = transpose ? u : I{} + v;
        if constexpr (format == FD_RGBA || format == FD_BGRA) {
            return pixel_batch::packed<format>(gather(im.planes[0], y * im.strides[0] + 4 * x));
        } else {
            const I col = min_index(x, im.width - 4);
            const U yy = gather(im.planes[0], y * im.strides[0] + col);
            const U uv = gather(im.planes[1], (y >> 1) * im.strides[1] + (col & ~1));
            return rgb<format == FD_NV21>(yy >> (U)((x - col) * 8),
                                          uv >> (U)(((x & ~1) - (col & ~1)) * 8));
        }
    };
    for (int y = t.first_row(); y < t.end_row(); ++y) {
        auto sy = coordinate(y, t.scaled_h, t.roi.h, t.roi.y);
        if (im.rotation == 180 || im.rotation == 270) {
            const int last = (transpose ? im.width : im.height) - 1;
            sy.lo = last - sy.lo;
            sy.hi = last - sy.hi;
        }
        float* row = dst + ((y + t.top) * t.width + t.left) * 3;
        for (int g = 0; g < groups; ++g) {
            const auto& x = axis[g];
            const auto a = mix(read(x.lo, sy.lo), read(x.hi, sy.lo), x.f);
            const auto b = mix(read(x.lo, sy.hi), read(x.hi, sy.hi), x.f);
            const auto c = mix(a, b, F{} + sy.f);
            store(row + start(g) * 3, c.b, c.g, c.r);
        }
    }
}

template <int format> void camera(const fd_image& im, const Transform& t, const Sample* xs, float* dst) {
    if (im.rotation % 180)
        camera<format, true>(im, t, xs, dst);
    else
        camera<format, false>(im, t, xs, dst);
}
#endif

// Specialize plane layout outside the pixel loop and reuse chroma rows.
template <int format> void yuv(const fd_image& im, const Transform& t, const Sample* xs, float* dst) {
    constexpr bool planar = format == FD_I420;
    constexpr int u_offset = format == FD_NV21;
#if FD_VECTOR_PIXELS
    // All output rows use the same horizontal samples and chroma offsets.
    using namespace pixel_batch;
    Columns columns[1280 / width];
    F fractions[1280 / width];
    const bool vectorize = !planar && t.scaled_w >= width && supported(im);
    // Match the packed camera path: overlap a partial final group instead
    // of converting up to seven pairs of YUV pixels one at a time.
    const int groups = (t.scaled_w + width - 1) / width;
    auto start = [&](int g) { return std::min(g * width, t.scaled_w - width); };
    if (vectorize) {
        for (int g = 0; g < groups; ++g) {
            const int x = start(g);
            I left{};
            F fx{};
            for (int p = 0; p < width; ++p) {
                const auto sx = xs[x + p];
                left[p] = std::min(sx.lo, im.width - 2);
                fx[p] = sx.lo == im.width - 1 ? 1.f : sx.f;
            }
            columns[g] = Columns(left, im.width);
            fractions[g] = fx;
        }
    }
#endif
    for (int y = t.first_row(); y < t.end_row(); ++y) {
        const auto sy = coordinate(y, t.scaled_h, t.roi.h, t.roi.y);
        float* row = dst + ((y + t.top) * t.width + t.left) * 3;
        const uint8_t* ya = im.planes[0] + ptrdiff_t(sy.lo) * im.strides[0];
        const uint8_t* yb = im.planes[0] + ptrdiff_t(sy.hi) * im.strides[0];
        const uint8_t* ua = im.planes[1] + ptrdiff_t(sy.lo / 2) * im.strides[1] + u_offset;
        const uint8_t* ub = im.planes[1] + ptrdiff_t(sy.hi / 2) * im.strides[1] + u_offset;
        const uint8_t* va =
            planar ? im.planes[2] + ptrdiff_t(sy.lo / 2) * im.strides[2] : ua + 1 - 2 * u_offset;
        const uint8_t* vb =
            planar ? im.planes[2] + ptrdiff_t(sy.hi / 2) * im.strides[2] : ub + 1 - 2 * u_offset;
        auto convert = [](const uint8_t* l, const uint8_t* u, const uint8_t* v, int x, float* out) {
            int i = planar ? x / 2 : x & ~1;
            int cb = u[i] - 128, cr = v[i] - 128;
            int value = 298 * std::max(0, int(l[x]) - 16) + 128;
            out[0] = float(std::clamp((value + 516 * cb) >> 8, 0, 255));
            out[1] = float(std::clamp((value - 100 * cb - 208 * cr) >> 8, 0, 255));
            out[2] = float(std::clamp((value + 409 * cr) >> 8, 0, 255));
        };
#if FD_VECTOR_PIXELS
        if (vectorize) {
            for (int g = 0; g < groups; ++g) {
                const auto& cols = columns[g];
                const auto fx = fractions[g];
                auto top = cols.sample<format == FD_NV21>(ya, ua - u_offset, I{}, I{}, fx);
                auto bottom = cols.sample<format == FD_NV21>(yb, ub - u_offset, I{}, I{}, fx);
                auto result = mix(top, bottom, F{} + sy.f);
                store(row + start(g) * 3, result.b, result.g, result.r);
            }
            continue;
        }
#endif
        for (int x = 0; x < t.scaled_w; ++x, row += 3) {
            const Sample sx = xs[x];
            float a[3], b[3], c[3], d[3];
            convert(ya, ua, va, sx.lo, a);
            convert(ya, ua, va, sx.hi, b);
            convert(yb, ub, vb, sx.lo, c);
            convert(yb, ub, vb, sx.hi, d);
            for (int k = 0; k < 3; ++k) {
                const float top = a[k] + (b[k] - a[k]) * sx.f, bottom = c[k] + (d[k] - c[k]) * sx.f;
                row[k] = top + (bottom - top) * sy.f;
            }
        }
    }
}

} // namespace

void sample_pixel(const fd_image& im, int x, int y, float* out) {
    int u = x, v = y;
    switch (im.rotation) {
    case 90:
        u = y;
        v = im.height - 1 - x;
        break;
    case 180:
        u = im.width - 1 - x;
        v = im.height - 1 - y;
        break;
    case 270:
        u = im.width - 1 - y;
        v = x;
        break;
    }
    const uint8_t* row = im.planes[0] + ptrdiff_t(v) * im.strides[0];
    if (im.format < FD_NV12) {
        const uint8_t* p = row + u * (im.format < FD_BGRA ? 3 : 4);
        const int red = im.format & 1;
        out[0] = p[red ? 2 : 0];
        out[1] = p[1];
        out[2] = p[red ? 0 : 2];
        return;
    }
    const uint8_t* uv = im.planes[1] + ptrdiff_t(v / 2) * im.strides[1];
    const bool planar = im.format == FD_I420, vu = im.format == FD_NV21;
    const int cb = (planar ? uv[u / 2] : uv[(u & ~1) + vu]) - 128;
    const int cr =
        (planar ? im.planes[2][ptrdiff_t(v / 2) * im.strides[2] + u / 2] : uv[(u & ~1) + !vu]) - 128;
    const int l = 298 * std::max(0, int(row[u]) - 16) + 128;
    out[0] = float(std::clamp((l + 516 * cb) >> 8, 0, 255));
    out[1] = float(std::clamp((l - 100 * cb - 208 * cr) >> 8, 0, 255));
    out[2] = float(std::clamp((l + 409 * cr) >> 8, 0, 255));
}

void preprocess(const fd_image& im, const Transform& t, float* dst) {
    Sample xs[1280];
    for (int x = 0; x < t.scaled_w; ++x)
        xs[x] = coordinate(x, t.scaled_w, t.roi.w, t.roi.x);
    // The active rectangle is overwritten below. Only clear letterbox padding.
    const int top = std::clamp(t.top, 0, t.height);
    std::fill_n(dst, top * t.width * 3, 0.f);
    const int bottom = std::clamp(t.top + t.scaled_h, 0, t.height);
    std::fill_n(dst + bottom * t.width * 3, (t.height - bottom) * t.width * 3, 0.f);
    if (t.width != t.scaled_w) {
        for (int y = top; y < bottom; ++y) {
            auto* row = dst + y * t.width * 3;
            std::fill_n(row, t.left * 3, 0.f);
            std::fill(row + (t.left + t.scaled_w) * 3, row + t.width * 3, 0.f);
        }
    }
#if FD_VECTOR_PIXELS
    if (t.scaled_w >= pixel_batch::width && pixel_batch::supported(im)) {
        if (im.format == FD_RGBA)
            return camera<FD_RGBA>(im, t, xs, dst);
        if (im.format == FD_BGRA)
            return camera<FD_BGRA>(im, t, xs, dst);
        if (im.rotation && im.format == FD_NV12)
            return camera<FD_NV12>(im, t, xs, dst);
        if (im.rotation && im.format == FD_NV21)
            return camera<FD_NV21>(im, t, xs, dst);
    }
#endif
    if (!im.rotation) {
        switch (im.format) {
        case FD_BGR:
            return packed<3, false>(im, t, xs, dst);
        case FD_RGB:
            return packed<3, true>(im, t, xs, dst);
        case FD_BGRA:
            return packed<4, false>(im, t, xs, dst);
        case FD_RGBA:
            return packed<4, true>(im, t, xs, dst);
        case FD_NV12:
            return yuv<FD_NV12>(im, t, xs, dst);
        case FD_NV21:
            return yuv<FD_NV21>(im, t, xs, dst);
        case FD_I420:
            return yuv<FD_I420>(im, t, xs, dst);
        }
    }
    for (int y = t.first_row(); y < t.end_row(); ++y) {
        auto sy = coordinate(y, t.scaled_h, t.roi.h, t.roi.y);
        float* row = dst + ((y + t.top) * t.width + t.left) * 3;
        for (int x = 0; x < t.scaled_w; ++x) {
            const auto sx = xs[x];
            float a[3], b[3], c[3], d[3];
            sample_pixel(im, sx.lo, sy.lo, a);
            sample_pixel(im, sx.hi, sy.lo, b);
            sample_pixel(im, sx.lo, sy.hi, c);
            sample_pixel(im, sx.hi, sy.hi, d);
            for (int k = 0; k < 3; ++k) {
                const float l = a[k] + (b[k] - a[k]) * sx.f, h = c[k] + (d[k] - c[k]) * sx.f;
                row[3 * x + k] = l + (h - l) * sy.f;
            }
        }
    }
}

void unrotate(fd_face& f, const fd_image& im) {
    if (!im.rotation)
        return;
    auto restore = [&](float& x, float& y) {
        const float old = x;
        if (im.rotation == 90) {
            x = y;
            y = im.height - old;
        }
        if (im.rotation == 180) {
            x = im.width - x;
            y = im.height - y;
        }
        if (im.rotation == 270) {
            x = im.width - y;
            y = old;
        }
    };
    float right = f.x + f.width, bottom = f.y + f.height;
    restore(f.x, f.y);
    restore(right, bottom);
    f.width = std::abs(right - f.x);
    f.height = std::abs(bottom - f.y);
    f.x = std::min(f.x, right);
    f.y = std::min(f.y, bottom);
    for (int i = 0; i < 10; i += 2)
        restore(f.points[i], f.points[i + 1]);
}

void Snapshot::capture(const fd_image& im, int64_t ts) {
    width = im.width;
    height = im.height;
    rotation = im.rotation;
    time = ts;
    const int bpp = im.format < FD_BGRA ? 3 : (im.format < FD_NV12 ? 4 : 1);
    for (int y = 0; y < 12; ++y)
        for (int x = 0; x < 16; ++x) {
            const uint8_t* p = im.planes[0] + ptrdiff_t((2 * y + 1) * height / 24) * im.strides[0] +
                               ((2 * x + 1) * width / 32) * bpp;
            samples[16 * y + x] = bpp == 1 ? p[0] : uint8_t((p[0] + 2 * p[1] + p[2]) / 4);
        }
}

bool Snapshot::changed(const Snapshot& prev) const {
    if (width != prev.width || height != prev.height || rotation != prev.rotation || time <= prev.time ||
        time - prev.time > 500000)
        return true;
    int sum = 0;
    for (size_t i = 0; i < samples.size(); ++i)
        sum += std::abs(int(samples[i]) - prev.samples[i]);
    return sum > int(samples.size()) * 48;
}
} // namespace fd
