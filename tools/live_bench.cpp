#include "live_bench.h"
#include "fdsdk.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <memory>
#include <thread>
#include <vector>
#if defined(__linux__) && !defined(__ANDROID__)
#include <sched.h>
// compare_speed.py can load an earlier ABI-2 library with LD_LIBRARY_PATH.
#pragma weak fd_mesh_create_for_engine
#pragma weak fd_mesh_input_size
#pragma weak fd_mesh_model_name
#endif

namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}
using Row = std::array<double, 10>;

// Create the packed replay input before warm-up. The measured call starts
// with the same buffer layout as processRgba(), without camera readback.
void rgba_frame(const uint8_t* src, uint8_t* dst, int w, int h) {
    const auto* uv = src + size_t(w) * h;
    auto channel = [](int x) { return uint8_t(std::clamp((x + 128) >> 8, 0, 255)); };
    for (int y = 0; y < h; ++y) {
        const auto* chroma = uv + (y / 2) * w;
        for (int x = 0; x < w; ++x, dst += 4) {
            int l = 298 * std::max(0, int(*src++) - 16);
            int u = int(chroma[x & ~1]) - 128, v = int(chroma[x | 1]) - 128;
            dst[0] = channel(l + 409 * v);
            dst[1] = channel(l - 100 * u - 208 * v);
            dst[2] = channel(l + 516 * u);
            dst[3] = 255;
        }
    }
}

#if defined(__linux__) && !defined(__ANDROID__)
// Optional Linux replay setup only. The worker inherits the second CPU at
// creation. Restore the calling thread's original mask on every exit path.
struct ReplayCores {
    cpu_set_t original{};
    int caller = -1, worker = -1;
    bool select_pair() {
        if (sched_getaffinity(0, sizeof(original), &original) || CPU_COUNT(&original) != 2)
            return false;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &original))
                (caller < 0 ? caller : worker) = cpu;
        }
        return bind(worker);
    }
    static bool bind(int cpu) {
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(cpu, &one);
        return sched_setaffinity(0, sizeof(one), &one) == 0;
    }
    ~ReplayCores() {
        if (caller >= 0)
            sched_setaffinity(0, sizeof(original), &original);
    }
};
#endif

void summarize(FILE* output, const std::vector<Row>& samples) {
    const char* names[] = {"acquire",   "preprocess", "inference", "track",      "detect",
                           "landmarks", "wall",       "arrival",   "decode_nms", "delivery_check"};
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
        std::fprintf(output, ",\"%s_ms\":[%.6f,%.6f,%.6f,%.6f,%.6f]", names[k], sum / v.size(), q(.5),
                     q(.95), q(.99), v.back());
    }
}
} // namespace

// Keep the original schedule. In every-frame mode, queued work accumulates
// arrival latency. Otherwise count displaced slots and process the newest frame.
int fd_replay(int argc, const char* const* argv, FILE* output) {
    if (argc < 11 || argc > 15) {
        std::fprintf(stderr,
                     "Usage: fd_live_bench YUNET MESH_OR_DASH RAW_NV12 WIDTH HEIGHT MODE EDGE "
                     "SLOTS FPS_OR_ZERO MESH_FACES [WORKERS [EXPECTED_FACES [every [nv12|rgba]]]]\n");
        return 2;
    }
    const int w = std::atoi(argv[4]), h = std::atoi(argv[5]), mode = std::atoi(argv[6]),
              edge = std::atoi(argv[7]), slots = std::atoi(argv[8]), fps = std::atoi(argv[9]),
              dense = std::atoi(argv[10]), workers = argc > 11 ? std::atoi(argv[11]) : 1,
              expected = argc > 12 ? std::atoi(argv[12]) : 0;
    const bool every = argc >= 14 && !std::strcmp(argv[13], "every");
    const bool rgba = argc == 15 && !std::strcmp(argv[14], "rgba");
    if ((argc >= 14 && !every) || !output || (argc == 15 && !rgba && std::strcmp(argv[14], "nv12")))
        return 2;
    fd_options opt{};
    if (w < 128 || h < 128 || w > 16384 || h > 16384 || ((w | h) & 1) ||
        fd_defaults(mode, &opt) != FD_OK || slots < 1 || slots > 1000000 || fps < 0 || fps > 240 ||
        dense < 0 || dense > opt.max_faces || workers < 1 || workers > std::max(2, dense) ||
        expected < 0 || expected > dense)
        return 2;
    opt.input_long = edge;
    if (every && dense)
        opt.hold_frames = 0; // Match the Android 106-point API on missed detections.
    size_t luma = size_t(w) * h, size = luma + luma / 2;
    std::ifstream file(argv[3], std::ios::binary | std::ios::ate);
    if (!file)
        return 2;
    const auto bytes = file.tellg();
    if (bytes <= 0 || size_t(bytes) % size || size_t(bytes) > 512 * 1024 * 1024)
        return 2;
    const int frames = int(size_t(bytes) / size);
    const size_t stride = rgba ? 4 * luma : size;
    if (stride > size_t(512 * 1024 * 1024) / frames)
        return 2;
    std::vector<uint8_t> pixels(stride * frames);
    file.seekg(0);
    if (rgba) {
        std::vector<uint8_t> input(size);
        for (int i = 0; i < frames; ++i) {
            if (!file.read(reinterpret_cast<char*>(input.data()), size))
                return 2;
            rgba_frame(input.data(), pixels.data() + stride * i, w, h);
        }
    } else if (!file.read(reinterpret_cast<char*>(pixels.data()), bytes))
        return 2;
    fd_engine* detector = nullptr;
    const auto init = Clock::now();
    if (fd_create(argv[1], &opt, &detector) != FD_OK)
        return 3;
    std::unique_ptr<fd_engine, decltype(&fd_destroy)> engine(detector, fd_destroy);
    fd_mesh* raw = nullptr;
    bool paired = dense > 0;
#if defined(__linux__) && !defined(__ANDROID__)
    paired = paired && fd_mesh_create_for_engine != nullptr;
    ReplayCores cores;
    const char* pin = std::getenv("FD_REPLAY_PIN_WORKERS");
    if (pin && !std::strcmp(pin, "1") && (workers != 2 || !dense || !cores.select_pair()))
        return 2;
#endif
    if (dense) {
        const int status = paired ? fd_mesh_create_for_engine(detector, argv[2], workers, &raw)
                                  : fd_mesh_create_workers(argv[2], workers, &raw);
        if (status != FD_OK)
            return 3;
    }
    std::unique_ptr<fd_mesh, decltype(&fd_mesh_destroy)> mesh(raw, fd_mesh_destroy);
#if defined(__linux__) && !defined(__ANDROID__)
    if (cores.caller >= 0 && !ReplayCores::bind(cores.caller))
        return 2;
#endif
    const double setup_ms = ms(Clock::now() - init);

    std::vector<Row> samples;
    samples.reserve(slots);
    int dropped = 0, late = 0, low = FD_CAPACITY, high = 0, predicted = 0, overflow = 0;
    int mesh_calls = 0, mesh_ok = 0, extra = 0;
    int first_width = 0, first_height = 0, reduced_scans = 0;
    int within_5400 = 0, within_6400 = 0;
    int complete = 0, passed = 0, over = 0, wall_over = 0;
    int passed10 = 0, over10 = 0, wall_over10 = 0;
    int landmarks_passed = 0, landmarks_over = 0;
    int landmarks_within3 = 0, landmarks_over3 = 0;
    double first_call_ms = 0, first_landmarks_ms = 0;
    bool first_complete = false;
    std::vector<fd_landmark_result> points(dense);
    std::vector<fd_face> observations(dense);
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
            while (!every && i < slots && now >= start + offset(i + 1)) {
                ++dropped;
                ++i;
            }
            if (i == slots)
                break;
        }
        auto* base = pixels.data() + stride * ((i >= 0 ? i : i + warmup) % frames);
        fd_image image{{base, rgba ? nullptr : base + luma, nullptr},
                       {rgba ? w * 4 : w, rgba ? 0 : w, 0},
                       w,
                       h,
                       rgba ? FD_RGBA : FD_NV12,
                       0};
        const auto begin = Clock::now();
        if (fd_process(detector, &image, 1000000LL * (i < 0 ? i + warmup : i) / rate, &r) != FD_OK)
            return 4;
        const auto detected = Clock::now();
        int good = 0, calls = 0;
        for (int j = 0; j < r.count && calls < dense; ++j) {
            if (r.faces[j].source == FD_PREDICTED || r.faces[j].last_detection_us != r.timestamp_us)
                continue;
            observations[calls++] = r.faces[j];
        }
        if (calls &&
            fd_landmarks_batch(raw, &image, observations.data(), calls, 106, points.data()) != FD_OK)
            return 5;
        const auto computed = Clock::now();
        for (int j = 0; j < calls; ++j) {
            const auto& p = points[j];
            good += p.count == 106 &&
                    std::all_of(p.points, p.points + 212, [](float x) { return std::isfinite(x); });
        }
        const auto finish = Clock::now();
        const bool full =
            r.count > 0 && good == r.count && r.available == r.count &&
            (!expected || r.count == expected) &&
            !(r.flags & (FD_PREDICTION | FD_PARTIAL_SCAN | FD_OVERFLOW | FD_INVALID_RESULT));
        if (i == -warmup) {
            first_complete = full;
            first_call_ms = ms(finish - begin);
            first_landmarks_ms = dense ? ms(finish - detected) : 0.;
        }
        if (i < 0)
            continue;
        if (samples.empty()) {
            first_width = r.times.model_width;
            first_height = r.times.model_height;
        }
        reduced_scans += edge == 96 && std::max(r.times.model_width, r.times.model_height) == 80;
        const auto available = fps ? start + offset(i) : begin;
        const bool timely = finish - available <= std::chrono::milliseconds(5);
        const bool mesh_timely = finish - detected <= std::chrono::milliseconds(10);
        // One deadline for the current frame's entire batch, including
        // output validation. Never credit a partial or empty detection.
        const bool within3 = finish - detected <= std::chrono::milliseconds(3);
        landmarks_within3 += full && within3;
        landmarks_over3 += dense && !within3;
        landmarks_passed += full && mesh_timely;
        landmarks_over += dense && !mesh_timely;
        complete += full;
        within_5400 += full && finish - begin <= std::chrono::microseconds(5400);
        within_6400 += full && finish - begin <= std::chrono::microseconds(6400);
        passed += full && timely;
        over += !timely;
        wall_over += finish - begin > std::chrono::milliseconds(5);
        const bool timely10 = finish - available <= std::chrono::milliseconds(10);
        passed10 += full && timely10;
        over10 += !timely10;
        wall_over10 += finish - begin > std::chrono::milliseconds(10);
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
                           ms(finish - begin), ms(finish - available),
                           r.times.decode_ms + r.times.nms_ms,
                           r.times.delivery_ms + ms(finish - computed)});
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
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        if (cores.worker >= 0)
            CPU_SET(cores.worker, &mask);
        allowed = CPU_COUNT(&mask);
    }
    last_cpu = sched_getcpu();
#endif
    std::fprintf(
        output,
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
    std::fprintf(output, ",\"first_network\":[%d,%d],\"reduced_scan_frames\":%d", first_width,
                 first_height, reduced_scans);
    std::fprintf(output,
                 ",\"workers\":%d,\"expected_faces\":%d,\"first_call_ms\":%.6f,\"budget_ms\":10,"
                 "\"wall_over_5ms\":%d,\"arrival_over_5ms\":%d,\"all_106_frames\":%d,"
                 "\"all_106_within_5ms\":%d,\"failed_slots\":%d,\"setup_ms\":%.6f,"
                 "\"wall_over_10ms\":%d,\"arrival_over_10ms\":%d,\"all_106_within_10ms\":%d",
                 workers, expected, first_call_ms, wall_over, over, complete, passed, slots - passed10,
                 setup_ms, wall_over10, over10, passed10);
    std::fprintf(output, ",\"process_every_frame\":%s,\"hold_frames\":%d", every ? "true" : "false",
                 opt.hold_frames);
#if defined(__linux__) && !defined(__ANDROID__)
    // Released ABI-2 libraries before the 192px model had only 256px.
    const int mesh_side = fd_mesh_input_size ? fd_mesh_input_size(raw) : (raw ? 256 : 0);
    const char* model = fd_mesh_model_name ? fd_mesh_model_name(raw)
                        : !raw             ? "none"
                        : mesh_side == 192 ? "FAST_192"
                                           : "STANDARD_256";
#else
    const int mesh_side = fd_mesh_input_size(raw);
    const char* model = fd_mesh_model_name(raw);
#endif
    std::fprintf(output,
                 ",\"landmark_input\":%d,\"landmark_model\":\"%s\",\"input_format\":\"%s\","
                 "\"all_106_wall_within_5400us\":%d,\"all_106_wall_within_6400us\":%d,"
                 "\"process_cpu_ms_per_frame\":%.6f",
                 mesh_side, model, rgba ? "RGBA" : "NV12", within_5400, within_6400,
                 cpu_ms / samples.size());
#if defined(__linux__) && !defined(__ANDROID__)
    std::fprintf(output, ",\"pinned_caller\":%d,\"pinned_worker\":%d", cores.caller, cores.worker);
#endif
    const size_t sdk_bytes = fd_memory_bytes(detector) + fd_mesh_memory_bytes(raw);
    std::fprintf(output,
                 ",\"landmark_budget_ms\":3,\"landmarks_over_3ms\":%d,\"all_landmarks_within_3ms\":%d,"
                 "\"landmarks_3ms_and_memory_pass\":%s",
                 landmarks_over3, landmarks_within3,
                 first_complete && first_landmarks_ms <= 3 && landmarks_within3 == slots &&
                         sdk_bytes <= 4000000
                     ? "true"
                     : "false");
    std::fprintf(output,
                 ",\"paired_workspace\":%s,\"sdk_bytes\":%zu,\"memory_limit_bytes\":4000000,"
                 "\"first_complete\":%s,\"first_landmarks_ms\":%.6f,"
                 "\"landmarks_over_10ms\":%d,\"all_landmarks_within_10ms\":%d,"
                 "\"landmarks_and_memory_pass\":%s",
                 paired ? "true" : "false", sdk_bytes, first_complete ? "true" : "false",
                 first_landmarks_ms, landmarks_over, landmarks_passed,
                 first_complete && first_landmarks_ms <= 10 && landmarks_passed == slots &&
                         sdk_bytes <= 4000000
                     ? "true"
                     : "false");
    summarize(output, samples);
    std::fputs("}\n", output);
    return std::ferror(output) ? 7 : 0;
}

#ifndef FD_REPLAY_LIBRARY
int main(int argc, char** argv) {
    return fd_replay(argc, argv, stdout);
}
#endif
