#include "pipeline.h"

namespace fd {

float iou(const fd_face& a, const fd_face& b) {
    float w = std::min(a.x + a.width, b.x + b.width) - std::max(a.x, b.x);
    float h = std::min(a.y + a.height, b.y + b.height) - std::max(a.y, b.y);
    if (w <= 0 || h <= 0)
        return 0;
    float inter = w * h;
    return inter / (a.width * a.height + b.width * b.height - inter);
}

namespace {
void move(fd_face& f, float dx, float dy, float scale) {
    // Keep the scaled translation rounded identically for the box and all
    // five keypoints, independent of whether the compiler inlines this call.
    auto shift = [scale](float x, float delta) {
#if defined(__FMA__)
        return std::fma(delta, scale, x);
#else
        const float step = delta * scale;
        return x + step;
#endif
    };
    f.x = shift(f.x, dx);
    f.y = shift(f.y, dy);
    for (int k = 0; k < 10; k += 2) {
        f.points[k] = shift(f.points[k], dx);
        f.points[k + 1] = shift(f.points[k + 1], dy);
    }
}
float affinity(const fd_face& a, const fd_face& b) {
    const float overlap = iou(a, b);
    if (overlap < 0.1f)
        return 0;
    float landmark_dist = 0;
    for (int k = 0; k < 10; k += 2) {
        landmark_dist += std::abs(a.points[k] - b.points[k]) / a.width +
                         std::abs(a.points[k + 1] - b.points[k + 1]) / a.height;
    }
    return overlap / (1.f + landmark_dist * 0.1f);
}
int spacing(const fd_image& im) {
    return im.format < FD_BGRA ? 3 : im.format < FD_NV12 ? 4 : 1;
}

// Refine the integer translation with a single least-squares step on the
// current image. The four columns describe translation, zoom and roll.
// Centering the columns removes a uniform change in brightness.
struct Alignment {
    float dx, dy, zoom = 0, roll = 0;
    int cost;
};

void refine_alignment(const TrackPatch& patch, const uint8_t* center, ptrdiff_t stride, int step,
                      int horizontal_step, int margin, Alignment& fit) {
    constexpr int radius = TrackPatch::radius, samples = (2 * radius + 1) * (2 * radius + 1);
    const int k = std::clamp(int(horizontal_step * .1f + .5f), 1, 6);
    const float span = float(std::max(patch.sx, patch.sy) * radius);
    float gram[4][5]{}, sums[4]{}, brightness = 0;
    for (int j = -radius; j <= radius; ++j) {
        for (int i = -radius; i <= radius; ++i) {
            const int x = i * patch.sx, y = j * patch.sy;
            const auto* p = center + x * step + y * stride;
            const float diff = float(patch.values[j + radius][i + radius]) - p[0];
            const float gx = float(p[k * step]) - p[-k * step],
                        gy = float(p[k * stride]) - p[-k * stride];
            const float u = x / span, v = y / span;
            const float g[4] = {gx, gy, u * gx + v * gy, u * gy - v * gx};
            brightness += diff;
            for (int r = 0; r < 4; ++r) {
                sums[r] += g[r];
                for (int c = r; c < 4; ++c)
                    gram[r][c] += g[r] * g[c];
                gram[r][4] += g[r] * diff;
            }
        }
    }
    // Regularization keeps the symmetric system positive definite even
    // along a flat edge. Only its upper triangle and RHS are needed.
    const float ridge = .025f * (gram[0][0] + gram[1][1]) + 100.f;
    for (int r = 0; r < 4; ++r) {
        for (int c = r; c < 4; ++c)
            gram[r][c] -= sums[r] * sums[c] / samples;
        gram[r][4] -= sums[r] * brightness / samples;
        gram[r][r] += ridge;
    }
    for (int r = 0; r < 4; ++r) {
        const float inv = 1.f / gram[r][r];
        for (int i = r + 1; i < 4; ++i) {
            const float factor = gram[r][i] * inv;
            for (int c = i; c <= 4; ++c)
                gram[i][c] -= factor * gram[r][c];
        }
    }
    float delta[4]{};
    for (int r = 3; r >= 0; --r) {
        float rhs = gram[r][4];
        for (int i = r + 1; i < 4; ++i)
            rhs -= gram[r][i] * delta[i];
        delta[r] = rhs / gram[r][r];
    }
    const float dx = std::clamp(delta[0] * (2 * k), -3.f, 3.f),
                dy = std::clamp(delta[1] * (2 * k), -3.f, 3.f);
    const float zoom = std::clamp(delta[2] * (2 * k) / span, -.04f, .04f);
    const float roll = std::clamp(delta[3] * (2 * k) / span, -.07f, .07f);
    // The integer search leaves one step of safe space on all four sides.
    if (!(std::max(std::abs(dx), std::abs(dy)) + span * (std::abs(zoom) + std::abs(roll)) <= margin))
        return;
    int cost = 0;
    for (int j = -radius; j <= radius; ++j)
        for (int i = -radius; i <= radius; ++i) {
            const int x = i * patch.sx, y = j * patch.sy;
            const int u = x + int(std::round(dx + x * zoom - y * roll)),
                      v = y + int(std::round(dy + y * zoom + x * roll));
            cost += std::abs(int(patch.values[j + radius][i + radius]) - center[u * step + v * stride]);
        }
    if (cost <= fit.cost)
        fit = {fit.dx + dx, fit.dy + dy, zoom, roll, cost};
}
} // namespace

void TrackPatch::capture(const fd_image& im, const fd_face& f) {
    // The grid follows the upright face. Round to pixels in that orientation
    // before reversing an axis, so integer centers pick the same pixel.
    const float cx = f.x + .5f * f.width, cy = f.y + .5f * f.height;
    const bool sideways = im.rotation % 180 != 0;
    x = im.rotation >= 180 ? im.width - 1 - int(im.width - cx) : int(cx);
    y = im.rotation == 90 || im.rotation == 180 ? im.height - 1 - int(im.height - cy) : int(cy);
    sx = int((sideways ? .101f : .105f) * f.width);
    sy = int((sideways ? .105f : .101f) * f.height);
    if (!sx || !sy || x < radius * sx || y < radius * sy || x + radius * sx >= im.width ||
        y + radius * sy >= im.height) {
        sx = 0;
        return;
    }
    const auto stride = ptrdiff_t(im.strides[0]);
    const int step = spacing(im);
    const auto* base = im.planes[0] + y * stride + x * step + (step > 1);
    int low = 255, high = 0;
    for (int j = -radius; j <= radius; ++j) {
        const auto* row = base + j * sy * stride;
        for (int i = -radius; i <= radius; ++i) {
            const int value = row[i * sx * step];
            low = std::min(low, value);
            high = std::max(high, value);
            values[j + radius][i + radius] = static_cast<uint8_t>(value);
        }
    }
    // A uniform patch cannot establish displacement, even on an exact match.
    if (high - low < 12)
        sx = 0;
}

float TrackPatch::align(const fd_image& im, const fd_face& old, fd_face& f) const {
    const float ox = old.x + .5f * old.width, oy = old.y + .5f * old.height;
    const float cx = f.x + .5f * f.width, cy = f.y + .5f * f.height;
    const int step = spacing(im);
    const ptrdiff_t stride = im.strides[0];
    // Start at most 12 pixels away, then halve the step down to one pixel.
    const int horizontal_step = im.rotation % 180 ? sy : sx;
    const int scale = std::clamp(horizontal_step / 3, 4, 12);
    const int px = x + int(std::round(cx - ox)), py = y + int(std::round(cy - oy));
    // The geometric series of search steps is less than twice the
    // initial step. Check all offsets before dereferencing image rows.
    const int rx = radius * sx + scale * 3, ry = radius * sy + scale * 3;
    if (!sx || px < rx || py < ry || px + rx >= im.width || py + ry >= im.height)
        return 0;
    constexpr int samples = (2 * radius + 1) * (2 * radius + 1);
    int best = 1000 * samples, bx = px, by = py;
    auto match = [&](int u, int v) {
        const auto* base = im.planes[0] + v * stride + u * step + (step > 1);
        int err = 0;
        for (int j = -radius; j <= radius; ++j) {
            const auto* row = base + j * sy * stride;
            for (int i = -radius; i <= radius; ++i)
                err += std::abs(int(values[j + radius][i + radius]) - row[i * sx * step]);
        }
        if (err < best) {
            best = err;
            bx = u;
            by = v;
        }
    };
    match(px, py);
    // A change of detector grid can shift the measured center even
    // when the face barely moves. Test both seeds on the current image.
    if (best && x >= rx && y >= ry && x + rx < im.width && y + ry < im.height)
        match(x, y);
    // Keep tie breaking in the same order on all four sensor orientations.
    for (int s = scale; s && best > 0; s /= 2) {
        int u = bx, v = by;
        for (int j = -s; j <= s; j += s)
            for (int i = -s; i <= s; i += s) {
                if (!i && !j)
                    continue;
                if (im.rotation == 90)
                    match(u + j, v - i);
                else if (im.rotation == 180)
                    match(u - i, v - j);
                else if (im.rotation == 270)
                    match(u - j, v + i);
                else
                    match(u + i, v + j);
            }
    }
    Alignment fit{float(bx - x), float(by - y), 0, 0, best};
    if (best && best < 40 * samples) {
        const auto* center = im.planes[0] + by * stride + bx * step + (step > 1);
        refine_alignment(*this, center, stride, step, horizontal_step, scale, fit);
    }
    // Exact translations should not accumulate scale bias from the lower-resolution detector.
    const float a = !best ? 1.f : std::clamp(1.07f - fit.cost * (1.f / (48 * samples)), 0.f, .995f);
    const float s = 1 + fit.zoom;
    const float tx = ox + fit.dx, ty = oy + fit.dy;
    f.x += a * (tx - old.width * .5f * s - f.x);
    f.y += a * (ty - old.height * .5f * s - f.y);
    f.width += a * (s * old.width - f.width);
    f.height += a * (s * old.height - f.height);
    for (int i = 0; i < 10; i += 2) {
        const float x0 = old.points[i] - ox, y0 = old.points[i + 1] - oy;
        f.points[i] += a * (tx + s * x0 - fit.roll * y0 - f.points[i]);
        f.points[i + 1] += a * (ty + s * y0 + fit.roll * x0 - f.points[i + 1]);
    }
    return a;
}

void Tracker::update(const fd_image& im, fd_face* found, int n, const fd_options& opt, int64_t ts,
                     float dt, fd_result& out) {
    std::array<Track, FD_CAPACITY> next{};
    int used = 0;
    bool paired[FD_CAPACITY]{};
    // High confidence observations seed tracks. Weaker ones only update existing IDs.
    for (int j = 0; j < n; ++j) {
        auto& d = found[j];
        float best = 0;
        int match = -1;
        for (int i = 0; i < count; ++i) {
            if (paired[i])
                continue;
            fd_face p = active[i].face;
            move(p, active[i].vx, active[i].vy, dt);
            const float score = affinity(p, d);
            if (score > best) {
                best = score;
                match = i;
            }
        }
        if (match < 0 && d.score < opt.score)
            continue;
        auto& track = next[used++];
        if (match >= 0) {
            paired[match] = true;
            const auto& old = active[match];
            d.id = old.face.id;
            const float dx = d.x - old.face.x, dy = d.y - old.face.y;
            track.vx = 0.45f * old.vx + 0.55f * dx / dt;
            track.vy = 0.45f * old.vy + 0.55f * dy / dt;
            // Smooth only small residuals so that a fast-moving mask does not lag.
            if (opt.input_long == 96 && match < 2 && best > .35f && !old.missed && dt < .1f) {
                patches[match].align(im, old.face, d);
            } else if (best > 0.65f) {
                move(d, old.vx * dt - dx, old.vy * dt - dy, 0.3f);
                d.width += 0.2f * (old.face.width - d.width);
                d.height += 0.2f * (old.face.height - d.height);
            }
        } else {
            d.id = next_id++;
        }
        d.last_detection_us = ts;
        track.face = d;
    }
    for (int i = 0; i < count; ++i) {
        if (paired[i] || active[i].missed >= opt.hold_frames)
            continue;
        auto p = active[i];
        if (ts - p.face.last_detection_us > 200000)
            continue;
        p.missed++;
        auto& f = p.face;
        move(f, p.vx, p.vy, dt);
        if (f.x + f.width <= 0 || f.y + f.height <= 0 || f.x >= out.width || f.y >= out.height)
            continue;
        if (used >= FD_CAPACITY) {
            out.flags |= FD_OVERFLOW;
            break;
        }
        f.source = FD_PREDICTED;
        f.score *= 0.8f;
        next[used++] = p;
        out.flags |= FD_PREDICTION;
    }
    if (opt.input_long == 96)
        for (int i = 0; i < std::min(2, used); ++i)
            patches[i].capture(im, next[i].face);
    count = used;
    out.available = count;
    out.count = std::min(count, opt.max_faces);
    for (int i = 0; i < count; ++i) {
        active[i] = next[i];
        if (i >= out.count)
            continue;
        auto& f = out.faces[i];
        f = next[i].face;
        const float x2 = std::min(f.x + f.width, float(out.width));
        const float y2 = std::min(f.y + f.height, float(out.height));
        f.x = std::max(f.x, 0.f);
        f.y = std::max(f.y, 0.f);
        f.width = x2 - f.x;
        f.height = y2 - f.y;
    }
}
} // namespace fd
