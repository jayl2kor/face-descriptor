// The caller owns one engine and one mesh per stream and keeps the source
// image alive until this call returns. Pair the handles once, before the loop:
// fd_mesh_create_for_engine(detector, mesh_path, 2, &mesh)
// Serialize their calls and check fd_memory_bytes(detector) + fd_mesh_memory_bytes(mesh).
#include "fdsdk.h"
#include <chrono>
#include <cmath>

struct Filter106 {
    fd_result detected;
    fd_landmark_result marks[10];
};

// Only consume 'out' when this returns true. This validates delivery time.
// It cannot preempt a slow synchronous call or guarantee its execution time.
bool filter106(fd_engine* detector, fd_mesh* mesh, const fd_image& image, int64_t timestamp_us,
               Filter106& out) {
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::milliseconds(10);
    auto& r = out.detected;
    if (fd_process(detector, &image, timestamp_us, &r) != FD_OK || r.count <= 0 || r.count > 10 ||
        r.available != r.count ||
        (r.flags & (FD_PREDICTION | FD_PARTIAL_SCAN | FD_OVERFLOW | FD_INVALID_RESULT)))
        return false;
    for (int i = 0; i < r.count; ++i)
        if (r.faces[i].last_detection_us != timestamp_us || r.faces[i].source == FD_PREDICTED)
            return false;
    if (fd_landmarks_batch(mesh, &image, r.faces, r.count, 106, out.marks) != FD_OK)
        return false;
    for (int i = 0; i < r.count; ++i) {
        if (out.marks[i].count != 106)
            return false;
        for (int j = 0; j < 212; ++j)
            if (!std::isfinite(out.marks[i].points[j]))
                return false;
    }
    return Clock::now() <= deadline;
}
