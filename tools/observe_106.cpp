// Stream complete NV12 frames through an Android shared library without resetting
// the tracker between chunks. The host checks individual boxes and coordinates.
#include "fdsdk.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: observe_106 DETECTOR MESH WIDTH HEIGHT < video.nv12\n");
        return 1;
    }
    const int w = std::atoi(argv[3]), h = std::atoi(argv[4]);
    if (w < 128 || h < 128 || w > 4096 || h > 4096 || ((w | h) & 1))
        return 2;
    std::vector<unsigned char> data(w * h * 3 / 2);
    const fd_image im{{data.data(), data.data() + w * h, nullptr}, {w, w, 0}, w, h, FD_NV12, 0};
    fd_engine* det = nullptr;
    fd_mesh* mesh = nullptr;
    fd_options opt;
    fd_defaults(FD_FAST, &opt);
    opt.input_long = 96;
    opt.hold_frames = 0;
    if (fd_create(argv[1], &opt, &det) || fd_mesh_create_for_engine(det, argv[2], 1, &mesh))
        return 3;
    std::vector<fd_landmark_result> points(opt.max_faces);
    for (int64_t stamp = 0;; stamp += 33333) {
        const size_t n = std::fread(data.data(), 1, data.size(), stdin);
        if (!n && std::feof(stdin) && !std::ferror(stdin))
            break;
        fd_result r{};
        if (n != data.size() || fd_process(det, &im, stamp, &r) || r.count != r.available ||
            r.count > opt.max_faces || (r.flags & ~FD_RESET))
            return 4;
        if (r.count && fd_landmarks_batch(mesh, &im, r.faces, r.count, 106, points.data()))
            return 5;
        const size_t memory = fd_memory_bytes(det) + fd_mesh_memory_bytes(mesh);
        std::printf("{\"sdk_bytes\":%zu,\"faces\":[", memory);
        for (int i = 0; i < r.count; ++i) {
            const auto& f = r.faces[i];
            const auto& lm = points[i];
            if (f.source == FD_PREDICTED || f.last_detection_us != stamp ||
                (lm.count && lm.count != 106))
                return 6;
            std::printf("%s[%.9g,%.9g,%.9g,%.9g", i ? "," : "", f.x, f.y, f.width, f.height);
            for (int j = 0; j < lm.count * 2; ++j) {
                if (!std::isfinite(lm.points[j]))
                    return 7;
                std::printf(",%.9g", lm.points[j]);
            }
            std::printf("]");
        }
        std::puts("]}");
    }
    fd_mesh_destroy(mesh);
    fd_destroy(det);
    return std::ferror(stdout) ? 8 : 0;
}
