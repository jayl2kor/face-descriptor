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
} // namespace

void TrackPatch::capture(const fd_image& im, const fd_face& f) {
    x = int(f.x + .5f * f.width);
    y = int(f.y + .5f * f.height);
    sx = int(.105f * f.width);
    sy = int(.101f * f.height);
    if (!sx || !sy || x < radius * sx || y < radius * sy || x + radius * sx >= im.width ||
        y + radius * sy >= im.height) {
        sx = 0;
        return;
    }
    const auto stride = ptrdiff_t(im.strides[0]);
    const int step = spacing(im);
    const auto* base = im.planes[0] + y * stride + x * step + (step > 1);
    for (int j = -radius; j <= radius; ++j) {
        const auto* row = base + j * sy * stride;
        for (int i = -radius; i <= radius; ++i)
            values[j + radius][i + radius] = row[i * sx * step];
    }
}

void TrackPatch::align(const fd_image& im, const fd_face& old, fd_face& f) const {
    const float ox = old.x + .5f * old.width, oy = old.y + .5f * old.height;
    const float cx = f.x + .5f * f.width, cy = f.y + .5f * f.height;
    const int step = spacing(im);
    const ptrdiff_t stride = im.strides[0];
    // Start at most 12 pixels away, then halve the step down to one pixel.
    const int scale = std::clamp(sx / 3, 1, 12);
    const int px = x + int(std::round(cx - ox)), py = y + int(std::round(cy - oy));
    // The geometric series of search steps is less than twice the
    // initial step. Check all offsets before dereferencing image rows.
    const int rx = radius * sx + scale * 3, ry = radius * sy + scale * 3;
    if (!sx || px < rx || py < ry || px + rx >= im.width || py + ry >= im.height)
        return;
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
    for (int s = scale; s && best > 0; s /= 2) {
        int u = bx, v = by;
        for (int j = -s; j <= s; j += s)
            for (int i = -s; i <= s; i += s)
                if (i || j)
                    match(u + i, v + j);
    }
    // Fade out the correction for rotation, expression or lighting changes.
    const float a = std::clamp(1.07f - best * (1.f / (18 * samples)), 0.f, .995f);
    const float dx = float(bx - x), dy = float(by - y);
    f.x += a * (old.x + dx - f.x);
    f.y += a * (old.y + dy - f.y);
    f.width += a * (old.width - f.width);
    f.height += a * (old.height - f.height);
    for (int i = 0; i < 10; i += 2) {
        f.points[i] += a * (old.points[i] + dx - f.points[i]);
        f.points[i + 1] += a * (old.points[i + 1] + dy - f.points[i + 1]);
    }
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
            if (opt.input_long == 96 && match < 2 && best > .46f && !old.missed && dt < .1f) {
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
