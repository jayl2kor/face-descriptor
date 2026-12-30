#include "yunet.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Emit raw network tensors before decoding for comparison to the original graph.
int main(int argc, char** argv) {
    if (argc != 6)
        return 1;
    int w = std::atoi(argv[2]), h = std::atoi(argv[3]), runs = std::atoi(argv[5]);
    if (w < 32 || h < 32 || w > 1280 || h > 1280 || w % 32 || h % 32 || runs < 1 || runs > 100000)
        return 1;
    fd::YuNet net;
    if (!net.load(argv[1]))
        return 2;
    float* input = net.prepare(w, h);
    fd::Heads output;
    std::vector<double> samples;
    for (int j = -100; j < runs; ++j) {
        for (int i = 0; i < w * h * 3; ++i)
            input[i] = float((i * 37) % 256);
        auto start = std::chrono::steady_clock::now();
        output = net.forward(w, h);
        auto elapsed = std::chrono::steady_clock::now() - start;
        if (j >= 0)
            samples.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
    }
    FILE* f = std::fopen(argv[4], "wb");
    if (!f)
        return 3;
    for (int i = 0; i < 3; ++i) {
        size_t n = w * h / (64 << (2 * i)) * 16;
        if (std::fwrite(output.level[i], sizeof(float), n, f) != n)
            return 4;
    }
    if (std::fclose(f))
        return 5;
    for (double elapsed : samples)
        std::printf("%.7f\n", elapsed);
}
