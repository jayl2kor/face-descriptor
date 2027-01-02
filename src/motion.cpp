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

// Search in the upright detector grid. This keeps the contrast tests and
// crop bounds independent of how the camera stores its rows.
static fd_face upright(const fd_image& im, fd_face f) {
    if (im.rotation == 90 || im.rotation == 180)
        f.y = im.height - f.y - f.height;
    if (im.rotation == 180 || im.rotation == 270)
        f.x = im.width - f.x - f.width;
    if (im.rotation % 180) {
        std::swap(f.x, f.y);
        std::swap(f.width, f.height);
    }
    return f;
}

static Rect window(const fd_image& im, int cx, int cy, int side) {
    const int w = im.rotation % 180 ? im.height : im.width;
    const int h = im.rotation % 180 ? im.width : im.height;
    side = std::clamp(side, 64, std::min(w, h));
    return {std::clamp(cx - side / 2, 0, w - side), std::clamp(cy - side / 2, 0, h - side), side, side};
}

CloseSearch::Hint CloseSearch::propose(const fd_image& im, const fd_face* found, Rect& result) {
    const bool reset = !ready;
    ready = true;
    const int w = im.rotation % 180 ? im.height : im.width;
    const int h = im.rotation % 180 ? im.width : im.height;
    const int edge = std::max(w, h);
    const int nx = std::max(1, (w * grid + edge / 2) / edge),
              ny = std::max(1, (h * grid + edge / 2) / edge);
    const int channels = im.format < FD_BGRA ? 3 : im.format < FD_NV12 ? 4 : 1;
    constexpr int step = 4, bins = grid / step;
    struct Bin {
        int n = 0, x = 0, y = 0;
    };
    Bin counts[bins][bins]{};
    const auto* origin = im.planes[0] + (channels > 1);
    ptrdiff_t dx = channels, dy = im.strides[0];
    if (im.rotation == 90 || im.rotation == 180) {
        origin += (im.height - 1) * dy;
        dy = -dy;
    }
    if (im.rotation == 180 || im.rotation == 270) {
        origin += (im.width - 1) * dx;
        dx = -dx;
    }
    if (im.rotation % 180)
        std::swap(dx, dy);
    ptrdiff_t xs[grid];
    for (int x = 0; x < nx; ++x)
        xs[x] = ((2 * x + 1) * w / (2 * nx)) * dx;
    int l = 0, r = 0, t = 0, b = 0;
    const auto f = found ? upright(im, *found) : fd_face{};
    if (found) {
        // Spatial contrast also highlights the hair and shoulders of a
        // stationary subject. Mask a wider area until we have motion data.
        const float margin = reset ? .70f : .50f;
        l = int((f.x - margin * f.width) * nx / w);
        r = int((f.x + (1 + margin) * f.width) * nx / w) + 1;
        t = int((f.y - margin * f.height) * ny / h);
        b = int((f.y + (1 + margin) * f.height) * ny / h) + 1;
    }
    int changes = 0;
    for (int y = 0; y < ny; ++y) {
        const auto* p = origin + ((2 * y + 1) * h / (2 * ny)) * dy;
        auto* row = previous + y * grid;
        for (int x = 0; x < nx; ++x) {
            const int v = p[xs[x]];
            const int delta = std::abs(int(row[x]) - v);
            row[x] = uint8_t(v);
            if (x >= l && x < r && y >= t && y < b)
                continue;
            // Use spatial contrast on a fresh stream, temporal contrast thereafter.
            if (reset) {
                if ((!x || std::abs(v - row[x - 1]) < 20) && (!y || std::abs(v - (row - grid)[x]) < 20))
                    continue;
            } else if (delta < 32)
                continue;
            auto& item = counts[y / step][x / step];
            ++item.n;
            item.x += x;
            item.y += y;
            ++changes;
        }
    }
    // A small second face can cover only a few cells. Keep the
    // concentration checks below to reject scattered camera motion.
    constexpr int minimum = 5;
    if (changes < minimum)
        return none;
    // Combine four neighboring bins to avoid splitting a face at a bin edge.
    Bin best{};
    for (int j = 0; j < bins - 1; ++j)
        for (int i = 0; i < bins - 1; ++i) {
            Bin cur{};
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx) {
                    auto& a = counts[j + dy][i + dx];
                    cur.n += a.n;
                    cur.x += a.x;
                    cur.y += a.y;
                }
            if (cur.n > best.n)
                best = cur;
        }
    // A weak response needs to be spatially concentrated. Widespread
    // motion (e.g. moving the phone) is a poor cue for a second face.
    if (reset) {
        // A close-up often leaves strong hair or shoulder edges around
        // the box. Require a distinct cluster in the remaining space.
        if (found && f.width >= .5f * std::min(w, h) && (best.n < 22 || best.n * 2 < changes))
            return none;
        if (best.n < minimum || (best.n < 16 && best.n * 2 < changes))
            return none;
    } else if (best.n < minimum || best.n * 6 < changes || (best.n < 14 && best.n * 2 < changes) ||
               (best.n < 36 && best.n * 4 < changes))
        return none;
    if ((reset && changes > 3 * best.n) || (!found && (!reset || changes >= 60)))
        return broad;
    const bool tight =
        changes < 60 || (best.n <= 40 && changes < 90 && found && f.width < .45f * std::min(w, h));
    // Zoom into a small isolated cluster. When a primary face is
    // present, leave extra room for the second face to enter the crop.
    const float fraction = !tight ? .56f : changes > 36 ? .42f : found ? .36f : .25f;
    result = window(im, (2 * best.x + best.n) * w / (2 * nx * best.n),
                    (2 * best.y + best.n) * h / (2 * ny * best.n), int(std::min(w, h) * fraction));
    return local;
}

Rect near_track(const fd_image& im, const fd_face& face) {
    const auto f = upright(im, face);
    return window(im, int(f.x + f.width / 2), int(f.y + f.height / 2),
                  int(2.10f * std::max(f.width, f.height)));
}

} // namespace fd
