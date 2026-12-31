#pragma once
#include "pipeline.h"

namespace fd {
// One intensity sample per cell. Motion only schedules extra work and never
// suppresses the normal full-frame detector.
class MotionGrid {
    static constexpr int grid = 160, bins = 16, step = grid / bins;
    uint8_t previous[grid * grid]{};
    uint8_t changes[grid * grid]{};

  public:
    int propose(const fd_image& im, bool reset, const fd_face* faces, int n, const Tracker& tracker,
                Rect* out, int limit);
};

// Sparse luma changes outside the main face can indicate a new arrival.
// Keep the sampling history separate from any full-resolution frames.
class CloseSearch {
    static constexpr int grid = 56;
    uint8_t previous[grid * grid]{};
    bool ready = false;

  public:
    enum Hint { none, local, broad };
    void clear() { ready = false; }
    Hint propose(const fd_image&, const fd_face*, Rect&);
};

Rect near_track(const fd_image&, const fd_face&);
} // namespace fd
