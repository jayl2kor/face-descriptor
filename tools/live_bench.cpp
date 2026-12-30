#include "fdsdk.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <memory>
#include <thread>
#include <vector>
#if defined(__linux__) && !defined(__ANDROID__)
#include <sched.h>
#endif

namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}
using Row = std::array<double, 8>;

void summarize(const std::vector<Row>& samples) {
    const char* names[] = {"acquire", "preprocess", "inference", "track",
                           "detect",  "landmarks",  "wall",      "arrival"};
    std::vector<double> v;
    v.reserve(samples.size());
    for (size_t k = 0; k < samples[0].size(); ++k) {
        v.clear();
        double sum = 0;
        for (const auto& row : samples) {
            v.push_back(row[k]);
            sum += row[k];
        }
        std::sort(v.begin(), v.end());
        auto q = [&](double p) { return v[size_t(std::ceil(p * v.size())) - 1]; };
        std::printf(",\"%s_ms\":[%.6f,%.6f,%.6f,%.6f,%.6f]", names[k], sum / v.size(), q(.5), q(.95),
                    q(.99), v.back());
    }
}
} // namespace

// Process one stream on its original timeline. Never queue outdated frames
// behind a slow call. Count the displaced slots and late completions separately.
int main(int argc, char** argv) {
    if (argc != 11) {
        std::fprintf(stderr, "Usage: fd_live_bench YUNET MESH_OR_DASH RAW_NV12 WIDTH HEIGHT MODE EDGE "
                             "SLOTS FPS_OR_ZERO MESH_FACES\n");
        return 2;
    }
    const int w = std::atoi(argv[4]), h = std::atoi(argv[5]), mode = std::atoi(argv[6]),
              edge = std::atoi(argv[7]), slots = std::atoi(argv[8]), fps = std::atoi(argv[9]),
              dense = std::atoi(argv[10]);
    fd_options opt{};
    if (w < 128 || h < 128 || w > 16384 || h > 16384 || ((w | h) & 1) ||
        fd_defaults(mode, &opt) != FD_OK || slots < 1 || slots > 1000000 || fps < 0 || fps > 240 ||
        dense < 0 || dense > opt.max_faces)
        return 2;
    opt.input_long = edge;
    size_t luma = size_t(w) * h, size = luma + luma / 2;
    std::ifstream file(argv[3], std::ios::binary | std::ios::ate);
    if (!file)
        return 2;
    const auto bytes = file.tellg();
    if (bytes <= 0 || size_t(bytes) % size || size_t(bytes) > 512 * 1024 * 1024)
        return 2;
    const int frames = int(size_t(bytes) / size);
    std::vector<uint8_t> pixels(static_cast<size_t>(bytes));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(pixels.data()), bytes))
        return 2;
    fd_engine* detector = nullptr;
    if (fd_create(argv[1], &opt, &detector) != FD_OK)
        return 3;
    std::unique_ptr<fd_engine, decltype(&fd_destroy)> engine(detector, fd_destroy);
    fd_mesh* raw = nullptr;
    if (dense && fd_mesh_create(argv[2], &raw) != FD_OK)
        return 3;
    std::unique_ptr<fd_mesh, decltype(&fd_mesh_destroy)> mesh(raw, fd_mesh_destroy);

    std::vector<Row> samples;
    samples.reserve(slots);
    int dropped = 0, late = 0, low = FD_CAPACITY, high = 0, predicted = 0, overflow = 0;
    int mesh_calls = 0, mesh_ok = 0, extra = 0;
    const int rate = fps ? fps : 30;
    const int warmup = dense ? 20 : 100;
    auto offset = [&](int i) { return std::chrono::nanoseconds(1000000000LL * i / rate); };
    Clock::time_point start;
    std::clock_t cpu = 0;
    fd_result r{};
    for (int i = -warmup; i < slots; ++i) {
        if (i == 0) {
            fd_reset(detector);
            // Let any CFS runtime consumed by warm-up expire before frame zero.
            if (fps)
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            cpu = std::clock();
            start = Clock::now();
        }
        if (i >= 0 && fps) {
            std::this_thread::sleep_until(start + offset(i));
            auto now = Clock::now();
            while (i < slots && now >= start + offset(i + 1)) {
                ++dropped;
                ++i;
            }
            if (i == slots)
                break;
        }
        auto* base = pixels.data() + size * ((i >= 0 ? i : i + warmup) % frames);
        fd_image image{{base, base + luma, nullptr}, {w, w, 0}, w, h, FD_NV12, 0};
        const auto begin = Clock::now();
        if (fd_process(detector, &image, 1000000LL * (i < 0 ? i + warmup : i) / rate, &r) != FD_OK)
            return 4;
        const auto detected = Clock::now();
        int good = 0, calls = 0;
        for (int j = 0; j < r.count && calls < dense; ++j) {
            if (r.faces[j].source == FD_PREDICTED)
                continue;
            fd_landmark_result points{};
            if (fd_landmarks(raw, &image, &r.faces[j], 106, &points) != FD_OK)
                return 5;
            ++calls;
            good += points.count == 106;
        }
        const auto finish = Clock::now();
        if (i < 0)
            continue;
        low = std::min(low, int(r.count));
        high = std::max(high, int(r.count));
        predicted += (r.flags & FD_PREDICTION) != 0;
        overflow += (r.flags & FD_OVERFLOW) != 0;
        extra += r.times.calls > 1;
        mesh_calls += calls;
        mesh_ok += good;
        late += fps && finish > start + offset(i + 1);
        samples.push_back({r.times.acquire_ms, r.times.preprocess_ms, r.times.inference_ms,
                           r.times.track_ms, ms(detected - begin), dense ? ms(finish - detected) : 0.,
                           ms(finish - begin),
                           fps ? ms(finish - start - offset(i)) : ms(finish - begin)});
    }
    if (samples.empty() || samples.size() + dropped != size_t(slots))
        return 6;
    if (fps)
        std::this_thread::sleep_until(start + offset(slots));
    const double elapsed = ms(Clock::now() - start),
                 cpu_ms = 1000. * (std::clock() - cpu) / CLOCKS_PER_SEC;
    int allowed = -1, last_cpu = -1;
#if defined(__linux__) && !defined(__ANDROID__)
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0)
        allowed = CPU_COUNT(&mask);
    last_cpu = sched_getcpu();
#endif
    std::printf(
        "{\"backend\":\"%s\",\"width\":%d,\"height\":%d,\"loop_frames\":%d,\"mode\":%d,\"edge\":%d,"
        "\"network\":[%d,%d],\"warmup\":%d,\"slots\":%d,\"fps_target\":%d,\"processed\":%zu,"
        "\"skipped\":%d,\"late\":%d,\"extra_pass_frames\":%d,\"count_min\":%d,\"count_max\":%d,"
        "\"predicted_frames\":%d,\"overflow_frames\":%d,\"requested_mesh_faces\":%d,\"mesh_calls\":%d,"
        "\"mesh_ok\":%d,\"engine_bytes\":%zu,\"mesh_bytes\":%zu,\"elapsed_ms\":%.4f,"
        "\"fps\":%.4f,\"cpu_one_core_pct\":%.3f,\"allowed_cpus\":%d,\"last_cpu\":%d,"
        "\"quantiles\":[\"mean\",\"p50\",\"p95\",\"p99\",\"max\"]",
        fd_backend(), w, h, frames, mode, edge, r.times.model_width, r.times.model_height, warmup, slots,
        fps, samples.size(), dropped, late, extra, low, high, predicted, overflow, dense, mesh_calls,
        mesh_ok, fd_memory_bytes(detector), fd_mesh_memory_bytes(raw), elapsed,
        1000. * samples.size() / elapsed, 100 * cpu_ms / elapsed, allowed, last_cpu);
    summarize(samples);
    std::puts("}");
}
