// A short Android replay for instruction counting. Compile with the NDK
// against either release's public C API. The model and input are explicit.
#include "fdsdk.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: trace_106 DETECTOR MESH INPUT_NV12 WIDTH PEOPLE\n");
        return 2;
    }
    const int w = std::atoi(argv[4]), expected = std::atoi(argv[5]);
    if ((w != 360 && w != 720 && w != 1080) || expected < 1 || expected > 2)
        return 2;
    const int h = w * 16 / 9, size = w * h;
    std::vector<unsigned char> bytes(size * 3 / 2);
    fd_options options;
    fd_defaults(FD_FAST, &options);
    options.hold_frames = 0;
    options.input_long = 96;
    fd_engine* detector = nullptr;
    fd_mesh* mesh = nullptr;
    if (fd_create(argv[1], &options, &detector) ||
        fd_mesh_create_for_engine(detector, argv[2], 1, &mesh))
        return 3;
    auto* file = std::fopen(argv[3], "rb");
    Dl_info info{};
    if (!file || !dladdr(reinterpret_cast<void*>(fd_process), &info))
        return 4;
    // The host uses these ASLR-adjusted addresses to delimit the measured calls.
    std::printf("markers %p %p %p %p\n", info.dli_fbase, reinterpret_cast<void*>(fd_process),
                reinterpret_cast<void*>(fd_landmarks_batch), reinterpret_cast<void*>(fd_memory_bytes));
    for (int k = 0; k < 4; ++k) {
        if (std::fread(bytes.data(), 1, bytes.size(), file) != bytes.size())
            return 4;
        fd_image im{{bytes.data(), bytes.data() + size, nullptr}, {w, w, 0}, w, h, FD_NV12, 0};
        fd_result r{};
        if (fd_process(detector, &im, k * 33333, &r) || r.count != expected || r.available != expected ||
            (r.flags & ~FD_RESET))
            return 5;
        fd_landmark_result lm[2]{};
        if (fd_landmarks_batch(mesh, &im, r.faces, expected, 106, lm))
            return 6;
        const size_t detect_bytes = fd_memory_bytes(detector);
        const size_t mem = detect_bytes + fd_mesh_memory_bytes(mesh);
        if (mem > 4000000)
            return 7;
        for (int j = 0; j < expected; ++j) {
            if (lm[j].count != 106 || r.faces[j].source == FD_PREDICTED)
                return 8;
            for (int i = 0; i < 212; ++i)
                if (!std::isfinite(lm[j].points[i]))
                    return 9;
        }
        std::printf("frame %d %d %d %d %zu\n", k, r.times.model_width, r.times.model_height,
                    r.times.calls, mem);
    }
    std::fclose(file);
    fd_mesh_destroy(mesh);
    fd_destroy(detector);
}
