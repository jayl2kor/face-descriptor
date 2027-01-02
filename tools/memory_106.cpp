// Linux-only resident-memory cross-check, separate from the latency loop.
// Sample the process with one caller-owned NV12 frame already resident.
#include "fdsdk.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {
struct Resident {
    long rss = 0, anonymous = 0;
};
Resident sample() {
    std::unique_ptr<FILE, decltype(&std::fclose)> f(std::fopen("/proc/self/smaps_rollup", "r"),
                                                    std::fclose);
    Resident result;
    char line[256];
    while (f && std::fgets(line, sizeof(line), f.get())) {
        long kib;
        if (std::sscanf(line, "Rss: %ld kB", &kib) == 1)
            result.rss = kib * 1024;
        if (std::sscanf(line, "Anonymous: %ld kB", &kib) == 1)
            result.anonymous = kib * 1024;
    }
    if (!result.rss || !result.anonymous) {
        std::fprintf(stderr, "Need readable /proc/self/smaps_rollup\n");
        std::exit(3);
    }
    return result;
}
} // namespace
int main(int argc, char** argv) {
    if (argc != 5 && argc != 9) {
        std::fprintf(stderr,
                     "Usage: fd_memory_106 YUNET MESH INPUT.nv12 EDGE [WIDTH HEIGHT PEOPLE WORKERS]\n");
        return 2;
    }
    const int w = argc == 9 ? std::atoi(argv[5]) : 3840;
    const int h = argc == 9 ? std::atoi(argv[6]) : 2160;
    const int people = argc == 9 ? std::atoi(argv[7]) : 10;
    const int workers = argc == 9 ? std::atoi(argv[8]) : 2;
    if (w < 128 || h < 128 || w > 4096 || h > 4096 || ((w | h) & 1) || people < 1 || people > 10 ||
        workers < 1 || workers > 2)
        return 2;
    const int n = w * h;
    std::vector<unsigned char> pixels(n * 3 / 2);
    std::unique_ptr<FILE, decltype(&std::fclose)> input(std::fopen(argv[3], "rb"), std::fclose);
    if (!input || std::fread(pixels.data(), 1, pixels.size(), input.get()) != pixels.size())
        return 2;
    input.reset();
    fd_image im{{pixels.data(), pixels.data() + n, nullptr}, {w, w, 0}, w, h, FD_NV12, 0};
    fd_options options{};
    if (fd_defaults(FD_FAST, &options) != FD_OK)
        return 3;
    options.input_long = std::atoi(argv[4]);
    options.hold_frames = 0;
    fd_result result{};
    fd_landmark_result marks[10]{};
    sample();
    const Resident before = sample();
    fd_engine* detector = nullptr;
    fd_mesh* mesh = nullptr;
    if (fd_create(argv[1], &options, &detector) != FD_OK)
        return 3;
    std::unique_ptr<fd_engine, decltype(&fd_destroy)> engine(detector, fd_destroy);
    if (fd_mesh_create_for_engine(detector, argv[2], workers, &mesh) != FD_OK)
        return 3;
    std::unique_ptr<fd_mesh, decltype(&fd_mesh_destroy)> paired(mesh, fd_mesh_destroy);
    Resident peak = sample();
    constexpr int frames = 30;
    for (int i = 0; i < frames; ++i) {
        if (fd_process(detector, &im, i * 33333LL, &result) != FD_OK || result.count != people ||
            result.available != people || (result.flags & ~FD_RESET) ||
            fd_landmarks_batch(mesh, &im, result.faces, people, 106, marks) != FD_OK)
            return 4;
        for (int j = 0; j < people; ++j)
            if (marks[j].count != 106 || result.faces[j].last_detection_us != result.timestamp_us)
                return 4;
        const auto now = sample();
        peak.rss = std::max(peak.rss, now.rss);
        peak.anonymous = std::max(peak.anonymous, now.anonymous);
    }
    const size_t sdk = fd_memory_bytes(detector) + fd_mesh_memory_bytes(mesh);
    std::printf("{\"edge\":%d,\"frames\":%d,\"input_bytes\":%zu,\"sdk_bytes\":%zu,"
                "\"width\":%d,\"height\":%d,\"people\":%d,\"workers\":%d,"
                "\"baseline_rss\":%ld,\"max_sampled_rss\":%ld,\"rss_delta\":%ld,"
                "\"baseline_anonymous\":%ld,\"max_sampled_anonymous\":%ld,\"anonymous_delta\":%ld}\n",
                options.input_long, frames, pixels.size(), sdk, w, h, people, workers, before.rss,
                peak.rss, peak.rss - before.rss, before.anonymous, peak.anonymous,
                peak.anonymous - before.anonymous);
    return sdk <= 4000000 ? 0 : 5;
}
