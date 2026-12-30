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
#include <string>
#include <vector>
#if defined(__linux__) || defined(__APPLE__)
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace {
using Clock = std::chrono::steady_clock;
using Row = std::array<double, 9>;
const char* labels[] = {"acquire", "preprocess", "inference", "decode", "nms",
                        "track",   "delivery",   "total",     "wall"};
double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
long long rss() {
#if defined(__linux__)
    long long total = 0, resident = 0;
    std::ifstream file("/proc/self/statm");
    if (file >> total >> resident)
        return resident * sysconf(_SC_PAGESIZE);
#endif
    return -1;
}
long long peak() {
#if defined(__linux__)
    // Unlike ru_maxrss, VmHWM is reset on exec of a fresh benchmark process.
    std::ifstream file("/proc/self/status");
    std::string label;
    while (file >> label) {
        if (label == "VmHWM:") {
            long long kib = 0;
            if (file >> kib)
                return kib * 1024;
        }
        std::string rest;
        std::getline(file, rest);
    }
#elif defined(__APPLE__)
    rusage usage{};
    if (!getrusage(RUSAGE_SELF, &usage)) {
        return usage.ru_maxrss;
    }
#endif
    return -1;
}
void summarize(const std::vector<Row>& rows) {
    for (size_t k = 0; k < rows[0].size(); ++k) {
        double sum = 0;
        std::vector<double> v;
        for (const Row& row : rows) {
            v.push_back(row[k]);
            sum += row[k];
        }
        std::sort(v.begin(), v.end());
        auto q = [&](double p) { return v[size_t(std::ceil(p * v.size())) - 1]; };
        std::printf(",\"%s_ms\":[%.6f,%.6f,%.6f,%.6f]", labels[k], sum / v.size(), q(.5), q(.95),
                    q(.99));
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 8 || argc > 11) {
        std::fprintf(stderr, "Usage: fd_bench MODEL RAW WIDTH HEIGHT FORMAT_ID MODE_ID FRAMES [WARMUP "
                             "[EDGE [SQUARE]]]\n");
        return 2;
    }
    const int w = std::atoi(argv[3]), h = std::atoi(argv[4]), fmt = std::atoi(argv[5]),
              mode = std::atoi(argv[6]);
    const int frames = std::atoi(argv[7]), warm = argc > 8 ? std::atoi(argv[8]) : 100;
    fd_options opt{};
    if (fd_defaults(mode, &opt) || frames < 1 || frames > 1000000 || warm < 0 || warm > 1000000 ||
        fmt < FD_BGR || fmt > FD_I420 || w < 128 || h < 128 || w > 16384 || h > 16384 ||
        (fmt >= FD_NV12 && ((w | h) & 1)))
        return 2;
    if (argc > 9)
        opt.input_long = std::atoi(argv[9]);
    if (argc > 10)
        opt.square = std::atoi(argv[10]);
    const size_t area = size_t(w) * h;
    const int channels = fmt < FD_BGRA ? 3 : fmt < FD_NV12 ? 4 : 1;
    std::vector<uint8_t> bytes(fmt < FD_NV12 ? area * channels : area * 3 / 2);
    std::ifstream source(argv[2], std::ios::binary);
    if (!source.read(reinterpret_cast<char*>(bytes.data()), bytes.size()) || source.peek() != EOF) {
        std::fprintf(stderr, "Expected one tightly packed raw frame of %zu bytes\n", bytes.size());
        return 2;
    }
    fd_image im{{bytes.data()}, {w * channels}, w, h, fmt, 0};
    if (fmt >= FD_NV12) {
        im.planes[1] = bytes.data() + area;
        im.strides[1] = fmt == FD_I420 ? w / 2 : w;
        if (fmt == FD_I420) {
            im.planes[2] = im.planes[1] + area / 4;
            im.strides[2] = w / 2;
        }
    }
    std::vector<Row> samples(frames);
    const auto before = rss();
    const auto start = Clock::now();
    fd_engine* engine = nullptr;
    if (fd_create(argv[1], &opt, &engine))
        return 3;
    std::unique_ptr<fd_engine, decltype(&fd_destroy)> guard(engine, fd_destroy);
    const double init = ms(start);
    fd_result result{};
    const auto first = Clock::now();
    if (fd_process(engine, &im, 0, &result))
        return 4;
    const double cold = ms(first);
    for (int i = 0; i < warm; ++i)
        if (fd_process(engine, &im, (i + 1) * 33333LL, &result))
            return 4;
    int low = FD_CAPACITY, high = 0, incomplete = 0, overflow = 0;
    const auto cpu = std::clock();
    auto run = Clock::now();
    for (int i = 0; i < frames; ++i) {
        const auto tick = Clock::now();
        if (fd_process(engine, &im, (warm + 1 + i) * 33333LL, &result))
            return 4;
        double wall = ms(tick);
        const auto& t = result.times;
        samples[i] = {t.acquire_ms, t.preprocess_ms, t.inference_ms, t.decode_ms, t.nms_ms,
                      t.track_ms,   t.delivery_ms,   t.total_ms,     wall};
        low = std::min<int>(low, result.count);
        high = std::max<int>(high, result.count);
        incomplete += (result.flags & FD_PREDICTION) != 0;
        overflow += (result.flags & FD_OVERFLOW) != 0;
    }
    const double wall = ms(run), cpu_ms = (std::clock() - cpu) * 1000. / CLOCKS_PER_SEC;
    const auto after = rss(), maximum = peak();
    std::printf(
        "{\"backend\":\"%s\",\"width\":%d,\"height\":%d,\"format\":%d,\"mode\":%d,"
        "\"network\":[%d,%d],\"calls\":%d,\"frames\":%d,\"warmup\":%d,"
        "\"init_ms\":%.6f,\"first_ms\":%.6f,\"engine_bytes\":%zu,"
        "\"rss_before\":%lld,\"rss_after\":%lld,\"app_peak\":%lld,"
        "\"count_min\":%d,\"count_max\":%d,\"predicted_frames\":%d,\"overflow_frames\":%d,"
        "\"fps\":%.2f,\"cpu_one_core_pct\":%.2f,\"quantiles\":[\"mean\",\"p50\",\"p95\",\"p99\"]",
        fd_backend(), w, h, fmt, mode, result.times.model_width, result.times.model_height,
        result.times.calls, frames, warm, init, cold, fd_memory_bytes(engine), before, after, maximum,
        low, high, incomplete, overflow, 1000 * frames / wall, 100 * cpu_ms / wall);
    summarize(samples);
    std::puts("}");
    return 0;
}
