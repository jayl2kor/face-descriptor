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
} // namespace fd
