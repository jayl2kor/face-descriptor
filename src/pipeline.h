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
};

void sample_pixel(const fd_image& im, int x, int y, float* out);
bool valid_image(const fd_image& frame);
void preprocess(const fd_image& im, const Transform& t, float* dst);
void unrotate(fd_face& f, const fd_image& im);
float iou(const fd_face& a, const fd_face& b);

struct Snapshot {
    std::array<uint8_t, 192> samples{};
    int width = 0, height = 0, rotation = 0;
    int64_t time = -1;
    bool changed(const Snapshot& prev) const;
    void capture(const fd_image& input, int64_t ts);
};

struct Track {
    fd_face face{};
    float vx = 0, vy = 0;
    int missed = 0;
};
struct Tracker {
    std::array<Track, FD_CAPACITY> active{};
    int count = 0;
    uint64_t next_id = 1;
    void update(fd_face* found, int n, const fd_options& opt, int64_t ts, float dt, fd_result& out);
};
} // namespace fd
