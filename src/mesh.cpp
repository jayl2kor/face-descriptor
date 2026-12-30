#include "kernels.h"
#include "model_io.h"
#include "pipeline.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>

namespace {
using namespace fd::kernels;
constexpr size_t params = 754951;
constexpr int plane = 128 * 128 * 16;
constexpr float degrees = 57.295779513f;

bool unpack(const char* path, float* dst) {
    fd::ModelReader model(path);
    return model.type("FDM20002") && model.half(dst, params) && model.complete();
}

template <int C> void prelu(float* a, int pixels, const float*& m) {
    for (int i = 0; i < pixels; ++i, a += C)
        for (int j = 0; j < C; j += lanes) {
            auto v = loadv(a + j);
            storev(a + j, madd(vmin(dup(0), v), loadv(m + j), vmax(dup(0), v)));
        }
    m += C;
}

void first(const float* pixels, float* output, const float*& m) {
    const float* b = m;
    m += 16;
    for (int y = 0; y < 256; y += 2)
        for (int x = 0; x < 256; x += 2, output += 16) {
            V sum[groups];
            for (int k = 0; k < groups; ++k)
                sum[k] = loadv(b + k * lanes);
            for (int dy = 0; dy < (y == 254 ? 2 : 3); ++dy) {
                const float* s = pixels + ((y + dy) * 256 + x) * 3;
                for (int i = 0; i < (x == 254 ? 6 : 9); ++i)
                    for (int k = 0; k < groups; ++k)
                        sum[k] = madd(dup(s[i]), loadv(m + (dy * 9 + i) * 16 + k * lanes), sum[k]);
            }
            for (int k = 0; k < groups; ++k)
                storev(output + k * lanes, sum[k]);
        }
    m += 16 * 27;
}

// Stride-2 convolution on one branch, max pool plus zero channels on the skip.
template <int I, int O> void down(float* a, float* dst, int side, const float*& m) {
    constexpr int C = O / 2;
    const float* b = m;
    m += C;
    float* skip = a;
    for (int y = 0; y < side; y += 2)
        for (int x = 0; x < side; x += 2, dst += C, skip += O) {
            const float* p = a + (y * side + x) * I;
            for (int o = 0; o < C; o += 16) {
                V sums[groups];
                for (int k = 0; k < groups; ++k)
                    sums[k] = loadv(b + o + k * lanes);
                for (int dy = 0; dy < 2; ++dy) {
                    const float* r = p + dy * side * I;
                    const float* filter = m + o * 4 * I + dy * 2 * I * 16;
                    for (int i = 0; i < 2 * I; ++i)
                        for (int k = 0; k < groups; ++k)
                            sums[k] = madd(dup(r[i]), loadv(filter + i * 16 + k * lanes), sums[k]);
                }
                for (int k = 0; k < groups; ++k)
                    storev(dst + o + k * lanes, sums[k]);
            }
            for (int i = 0; i < I; ++i)
                skip[i] =
                    std::max(std::max(p[i], p[i + I]), std::max(p[i + side * I], p[i + (side + 1) * I]));
            std::fill(skip + I, skip + O, 0.f);
        }
    m += 4 * I * C;
}

template <int I, int O> void stage(float* a, float* tmp, int side, int blocks, const float*& m) {
    const int pixels = side * side;
    for (int i = 0; i < blocks; ++i) {
        if constexpr (O == 16) {
            pointwise<O, O / 2>(a, tmp, pixels, m);
        } else if (i == 0)
            down<I, O>(a, tmp, 2 * side, m);
        else
            pointwise<O, O / 2>(a, tmp, pixels, m);
        prelu<O / 2>(tmp, pixels, m);
        float* dw = tmp + pixels * (O / 2);
        spatial<O / 2, false>(tmp, dw, side, side, m);
        pointwise<O / 2, O, true>(dw, a, pixels, m);
        prelu<O>(a, pixels, m);
    }
}

float dense(const float* features, const float* w, float bias) {
    float acc[16] = {};
    for (int k = 0; k < 512; k += 16)
        for (int i = 0; i < 16; ++i)
            acc[i] += features[k + i] * w[k + i];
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

void crop(fd_image im, const Roi& roi, float* dst) {
    // The eye vector already includes sensor orientation.
    im.rotation = 0;
    for (int y = 0; y < 256; ++y) {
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
    float weights[params];
    float workspace[plane * 2];

    void forward(const Roi& roi, int count, fd_landmark_result& out) {
        const float* m = weights;
        float* a = workspace;
        float* tmp = workspace + plane;
        first(tmp, a, m);
        prelu<16>(a, 128 * 128, m);
        stage<16, 16>(a, tmp, 128, 4, m);
        stage<16, 32>(a, tmp, 64, 5, m);
        stage<32, 64>(a, tmp, 32, 5, m);
        stage<64, 128>(a, tmp, 16, 5, m);
        for (int side : {8, 4, 2})
            stage<128, 128>(a, tmp, side, 5, m);
        assert(m + 567 * 513 == weights + params);
        out.presence = 1.f / (1.f + std::exp(-dense(a, m + 1, m[0])));
        if (!(out.presence >= 0.5f))
            return;
        m += 513;
        const float* matrix = m + 566;
        for (int i = 0; i < count; ++i) {
            float x = dense(a, matrix + i * 1024, m[i * 2]);
            float y = dense(a, matrix + i * 1024 + 512, m[i * 2 + 1]);
            roi.project(x, y, out.points[i * 2], out.points[i * 2 + 1]);
        }
        float z[6];
        for (int i = 0; i < 6; ++i)
            z[i] = dense(a, matrix + (560 + i) * 512, m[560 + i]);
        out.count = count;
        pose(roi, z, out);
    }
};

extern "C" {
int fd_mesh_create(const char* path, fd_mesh** out) {
    if (!out)
        return FD_INVALID;
    *out = nullptr;
    if (!path)
        return FD_INVALID;
    std::unique_ptr<fd_mesh> mesh(new (std::nothrow) fd_mesh);
    if (!mesh)
        return FD_NO_MEMORY;
    if (!unpack(path, mesh->weights))
        return FD_MODEL_ERROR;
    *out = mesh.release();
    return FD_OK;
}
void fd_mesh_destroy(fd_mesh* mesh) {
    delete mesh;
}
size_t fd_mesh_memory_bytes(const fd_mesh* mesh) {
    return mesh ? sizeof(fd_mesh) : 0;
}
int fd_landmarks(fd_mesh* mesh, const fd_image* im, const fd_face* f, int count,
                 fd_landmark_result* out) {
    if (!out)
        return FD_INVALID;
    *out = {};
    if (!mesh || !im || !f || !fd::valid_image(*im) || (count != 106 && count != 240 && count != 280) ||
        !(f->x >= 0 && f->y >= 0 && f->width > 0 && f->height > 0 && f->x + f->width <= im->width + 1 &&
          f->y + f->height <= im->height + 1))
        return FD_INVALID;
    const float angle = std::atan2(f->points[3] - f->points[1], f->points[2] - f->points[0]);
    if (!std::isfinite(angle))
        return FD_INVALID;
    Roi roi{f->x + f->width / 2, f->y + f->height / 2, 1.5f * std::max(f->width, f->height) / 256,
            std::cos(angle), std::sin(angle)};
    crop(*im, roi, mesh->workspace + plane);
    mesh->forward(roi, count, *out);
    return FD_OK;
}
}
