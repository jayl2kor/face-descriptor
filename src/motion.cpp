#include "motion.h"

namespace fd {
int MotionGrid::propose(const fd_image& im, bool reset, const fd_face* faces, int n,
                        const Tracker& tracker, Rect* out, int limit) {
    const int w = im.width, h = im.height;
    const int edge = std::max(w, h);
    const int nx = std::max(1, (w * grid + edge / 2) / edge);
    const int ny = std::max(1, (h * grid + edge / 2) / edge);
    const int channels = im.format < FD_BGRA ? 3 : im.format < FD_NV12 ? 4 : 1;
    int xs[grid];
    for (int x = 0; x < nx; ++x)
        xs[x] = (2 * x + 1) * w / (2 * nx) * channels;
    int changed = 0;
    for (int y = 0; y < ny; ++y) {
        const auto* line = im.planes[0] + ptrdiff_t((2 * y + 1) * h / (2 * ny)) * im.strides[0];
        for (int x = 0; x < nx; ++x) {
            int i = y * grid + x;
            const auto* p = line + xs[x];
            int value = channels == 1 ? p[0] : (p[0] + p[1] * 2 + p[2]) / 4;
            changes[i] = std::abs(value - previous[i]) >= 24;
            changed += changes[i];
            previous[i] = uint8_t(value);
        }
    }
    if (reset || changed < 2)
        return 0;
    auto exclude = [&](const fd_face& face) {
        int l = std::clamp(int((face.x - 0.90f * face.width) * nx / w), 0, nx);
        int t = std::clamp(int((face.y - 0.90f * face.height) * ny / h), 0, ny);
        int r = std::clamp(int((face.x + 1.90f * face.width) * nx / w) + 1, l, nx);
        int b = std::clamp(int((face.y + 1.90f * face.height) * ny / h) + 1, t, ny);
        for (int y = t; y < b; ++y)
            std::fill(changes + y * grid + l, changes + y * grid + r, 0);
    };
    for (int i = 0; i < n; ++i)
        exclude(faces[i]);
    for (int i = 0; i < tracker.count; ++i)
        exclude(tracker.active[i].face);
    struct Bin {
        int count = 0, x = 0, y = 0;
    };
    Bin regions[bins * bins]{};
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x) {
            if (!changes[y * grid + x])
                continue;
            Bin& b = regions[(y / step) * bins + x / step];
            ++b.count;
            b.x += x;
            b.y += y;
        }
    int count = 0;
    const int side = std::clamp(edge / 8, 128, std::min(288, std::min(w, h)));
    while (count < limit) {
        Bin* best = std::max_element(regions, regions + bins * bins,
                                     [](const Bin& a, const Bin& b) { return a.count < b.count; });
        if (best->count < 2)
            break;
        int cx = (2 * best->x + best->count) * w / (2 * nx * best->count);
        int cy = (2 * best->y + best->count) * h / (2 * ny * best->count);
        best->count = 0;
        if (im.rotation == 90) {
            std::swap(cx, cy);
            cx = h - cx;
        } else if (im.rotation == 180) {
            cx = w - cx;
            cy = h - cy;
        } else if (im.rotation == 270) {
            std::swap(cx, cy);
            cy = w - cy;
        }
        const int x = std::clamp(cx - side / 2, 0, (im.rotation % 180 ? h : w) - side);
        const int y = std::clamp(cy - side / 2, 0, (im.rotation % 180 ? w : h) - side);
        bool covered = false;
        for (int j = 0; j < count; ++j)
            if (std::abs(out[j].x - x) < side / 3 && std::abs(out[j].y - y) < side / 3)
                covered = true;
        if (!covered)
            out[count++] = {x, y, side, side};
    }
    return count;
}
} // namespace fd
