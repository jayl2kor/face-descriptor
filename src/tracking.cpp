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
} // namespace

void Tracker::update(fd_face* found, int n, const fd_options& opt, int64_t ts, float dt,
                     fd_result& out) {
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
            if (best > 0.65f) {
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
