#pragma once
#include "fdsdk.h"
#include "yunet.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace fd {
std::shared_ptr<Arena> share_arena(fd_engine* engine, size_t minimum, bool paired);
struct Rect {
    int x, y, w, h;
};
struct Transform {
    Rect roi;
    int width, height, left, top, scaled_w, scaled_h;
    static Transform make(Rect roi, int edge, bool square);
    // A partial output window retains the full resize scale and origin.
    int first_row() const { return std::max(0, -top); }
    int end_row() const { return std::min(scaled_h, height - top); }
};

struct RemainingRows {
    const fd_image& image;
    Transform window;
    double elapsed_ms = 0;
    void load(float* dst);
    void load_scan(float* dst);
};

void sample_pixel(const fd_image& im, int x, int y, float* out);
bool valid_image(const fd_image& frame);
void preprocess_scan(const fd_image& im, const Transform& t, float* dst);
void preprocess(const fd_image& im, const Transform& t, float* dst);
void unrotate(fd_face& f, const fd_image& im);
float iou(const fd_face& a, const fd_face& b);

// A crop can include a stronger face already accepted by NMS. Its local
// detection must not validate a second, displaced box on the same face.
inline bool supports_proposal(const fd_face& proposal, const fd_face& local, const fd_face* accepted,
                              int count) {
    const float overlap = iou(proposal, local);
    if (!(overlap > .40f))
        return false;
    for (int i = 0; i < count; ++i)
        if (iou(accepted[i], local) >= overlap)
            return false;
    return true;
}

struct Snapshot {
    std::array<uint8_t, 192> samples{};
    int width = 0, height = 0, rotation = 0;
    int64_t time = -1;
    bool changed(const Snapshot& prev) const;
    bool motion_in(const Snapshot& prev, const fd_face& box) const;
    void capture(const fd_image& input, int64_t ts);
};

struct Track {
    fd_face face{};
    float vx = 0, vy = 0;
    int missed = 0;
};

// Align a stable track against a few samples of the current camera buffer.
// The result corrects crop jitter only on a good photometric match.
struct TrackPatch {
    static constexpr int radius = 3;
    int x = 0, y = 0, sx = 0, sy = 0;
    uint8_t values[2 * radius + 1][2 * radius + 1]{};
    void capture(const fd_image&, const fd_face&);
    float align(const fd_image&, const fd_face& old, fd_face& now) const;
};
struct Tracker {
    TrackPatch patches[2];
    std::array<Track, FD_CAPACITY> active{};
    int count = 0;
    uint64_t next_id = 1;
    void update(const fd_image& im, fd_face* found, int n, const fd_options& opt, int64_t ts, float dt,
                fd_result& out);
};
} // namespace fd
