// Linux-only follow-up to bench_recall.py. Compare the same frame on both
// builds within one camera period to reduce CPU frequency drift between runs.
#include "fdsdk.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

template <class Fn> Fn symbol(void* handle, const char* name) {
    auto p = reinterpret_cast<Fn>(dlsym(handle, name));
    if (!p)
        throw std::runtime_error(name);
    return p;
}

struct Library {
    void* handle;
    explicit Library(const char* path) : handle(dlopen(path, RTLD_NOW | RTLD_LOCAL)) {
        if (!handle)
            throw std::runtime_error(dlerror());
    }
    ~Library() { dlclose(handle); }
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;
};

struct Sample {
    double detect, landmarks, total;
};

struct Stream {
    Library lib;
    fd_engine* engine = nullptr;
    fd_mesh* mesh = nullptr;
    decltype(&fd_process) process;
    decltype(&fd_landmarks_batch) landmarks;

    Stream(const char* so, const char* model) : lib(so) {
        auto defaults = symbol<decltype(&fd_defaults)>(lib.handle, "fd_defaults");
        auto create = symbol<decltype(&fd_create)>(lib.handle, "fd_create");
        auto pair =
            symbol<decltype(&fd_mesh_create_for_engine)>(lib.handle, "fd_mesh_create_for_engine");
        process = symbol<decltype(process)>(lib.handle, "fd_process");
        landmarks = symbol<decltype(landmarks)>(lib.handle, "fd_landmarks_batch");
        destroy = symbol<decltype(destroy)>(lib.handle, "fd_destroy");
        release = symbol<decltype(release)>(lib.handle, "fd_mesh_destroy");
        fd_options opts{};
        if (defaults(FD_FAST, &opts) != FD_OK)
            throw std::runtime_error("Invalid defaults");
        opts.hold_frames = 0;
        opts.input_long = 96;
        if (create("models/yunet.fd", &opts, &engine) != FD_OK)
            throw std::runtime_error("Detector load failed");
        if (pair(engine, model, 1, &mesh) != FD_OK) {
            destroy(engine);
            throw std::runtime_error("Mesh load failed");
        }
    }
    decltype(&fd_destroy) destroy;
    decltype(&fd_mesh_destroy) release;
    ~Stream() {
        release(mesh);
        destroy(engine);
    }
    Sample run(const fd_image& frame, int index, int people) const {
        fd_result faces{};
        fd_landmark_result points[2]{};
        const auto ts = 1000000LL * index / 30;
        const auto begin = Clock::now();
        if (process(engine, &frame, ts, &faces) != FD_OK)
            throw std::runtime_error("Detection failed");
        const auto split = Clock::now();
        if (faces.count != people || faces.available != people || (faces.flags & ~FD_RESET))
            throw std::runtime_error("Unexpected detection count or flags");
        for (int i = 0; i < people; ++i)
            if (faces.faces[i].source == FD_PREDICTED || faces.faces[i].last_detection_us != ts)
                throw std::runtime_error("Stale observation");
        if (landmarks(mesh, &frame, faces.faces, people, 106, points) != FD_OK)
            throw std::runtime_error("Landmark call failed");
        for (int i = 0; i < people; ++i)
            if (points[i].count != 106 || !std::all_of(points[i].points, points[i].points + 212,
                                                       [](float v) { return std::isfinite(v); }))
                throw std::runtime_error("Invalid landmarks");
        const auto end = Clock::now();
        using Ms = std::chrono::duration<double, std::milli>;
        return {Ms(split - begin).count(), Ms(end - split).count(), Ms(end - begin).count()};
    }
};

// Store the same upright content in sensor orientation before starting
// either clock. Rotate UV pairs as units so their order stays NV12.
void rotate_sensor(std::vector<uint8_t>& data, int& width, int& height) {
    std::vector<uint8_t> dst(data.size());
    auto turn = [&](int base, int w, int h, int bytes) {
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int c = 0; c < bytes; ++c)
                    dst[base + ((w - 1 - x) * h + y) * bytes + c] = data[base + (y * w + x) * bytes + c];
    };
    const int n = width * height;
    for (int i = 0; i < 4; ++i) {
        const int start = i * n * 3 / 2;
        turn(start, width, height, 1);
        turn(start + n, width / 2, height / 2, 2);
    }
    data.swap(dst);
    std::swap(width, height);
}

void report(const char* name, int width, int people, int rotation, const std::vector<Sample>& samples) {
    std::printf(
        "{\"build\":\"%s\",\"width\":%d,\"expected_faces\":%d,\"fps\":30,\"complete_frames\":%zu,"
        "\"rotation\":%d,\"landmarks_over_3ms\":%ld",
        name, width, people, samples.size(), rotation,
        long(std::count_if(samples.begin(), samples.end(), [](Sample v) { return v.landmarks > 3; })));
    auto quantiles = [&](const char* key, double Sample::*member) {
        std::vector<double> values;
        for (const auto& s : samples)
            values.push_back(s.*member);
        std::sort(values.begin(), values.end());
        std::printf(",\"%s\":{\"p50\":%.6f,\"p95\":%.6f,\"max\":%.6f}", key, values[values.size() / 2],
                    values[values.size() * 95 / 100], values.back());
    };
    quantiles("detect_ms", &Sample::detect);
    quantiles("landmarks_ms", &Sample::landmarks);
    quantiles("wall_ms", &Sample::total);
    std::puts("}");
}
} // namespace

int main(int argc, char** argv) try {
    cpu_set_t allowed;
    const std::string angle = argc == 7 ? argv[6] : "0";
    if ((argc != 6 && argc != 7) ||
        (angle != "0" && angle != "90" && angle != "180" && angle != "270") ||
        sched_getaffinity(0, sizeof(allowed), &allowed) || CPU_COUNT(&allowed) != 1) {
        std::fprintf(stderr,
                     "Usage: taskset -c CPU %s previous.so previous.fd current.so current.fd inputs-dir "
                     "[0|90|180|270]\n",
                     argv[0]);
        return 2;
    }
    const int rotation = std::atoi(angle.c_str());
    for (int width : {720, 1080, 360})
        for (int people : {1, 2}) {
            const int height = width * 16 / 9, n = height * width;
            const auto path = std::string(argv[5]) + (people == 1 ? "/input-" : "/duo-") +
                              std::to_string(width) + ".nv12";
            std::vector<uint8_t> data(4 * n * 3 / 2);
            std::ifstream input(path, std::ios::binary);
            if (!input.read(reinterpret_cast<char*>(data.data()), data.size()))
                throw std::runtime_error(path);
            int w = width, h = height;
            for (int r = 0; r < rotation; r += 90)
                rotate_sensor(data, w, h);
            Stream previous(argv[1], argv[2]), current(argv[3], argv[4]);
            const Stream* streams[] = {&previous, &current};
            std::vector<Sample> samples[2];
            constexpr int warmup = 24, frames = 304;
            auto start = Clock::now();
            for (int i = 0; i < warmup + frames; ++i) {
                if (i == warmup)
                    start = Clock::now();
                if (i >= warmup)
                    std::this_thread::sleep_until(
                        start + std::chrono::nanoseconds((i - warmup) * 1000000000LL / 30));
                const auto* base = data.data() + (i % 4) * n * 3 / 2;
                const fd_image image{{base, base + n, nullptr}, {w, w, 0}, w, h, FD_NV12, rotation};
                // Each of the four inputs goes first equally often on each build.
                for (int k = 0; k < 2; ++k) {
                    int index = (i + i / 4 + k) % 2;
                    const auto sample = streams[index]->run(image, i, people);
                    if (i >= warmup)
                        samples[index].push_back(sample);
                }
            }
            report("previous", width, people, rotation, samples[0]);
            report("current", width, people, rotation, samples[1]);
            std::fflush(stdout);
        }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
