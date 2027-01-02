// Offline calibration only. Emit the existing RGB model's targets and the
// compact network's activations for each 256x256 BGR training crop.
#include "attention.h"
#include "model_io.h"
#include <cstdio>
#include <vector>

using namespace fd::mesh;
using namespace fd::mesh::attention;

namespace {
struct Model {
    std::vector<float> weights;
    std::vector<uint16_t> tail;

    bool load(const char* path, bool near_model) {
        fd::ModelReader file(path);
        weights.resize(near_model ? near_features : features);
        tail.resize(near_model ? near_outputs : outputs);
        if (!file.type(near_model ? "FDNA0106" : "FDMA0106") ||
            !file.half(weights.data(), weights.size()) || !file.read(tail.data(), tail.size() * 2) ||
            !file.complete())
            return false;
        return !near_model || std::all_of(tail.end() - face_rows, tail.end(),
                                          [](uint16_t i) { return i < unique_rows; });
    }
};

void write(const float* data, size_t n) {
    if (std::fwrite(data, sizeof(float), n, stdout) != n)
        std::exit(3);
}
} // namespace

int main(int argc, char** argv) {
    using RGB = Network<float>;
    using Near = Network<float, near_side>;
    Model ref, candidate;
    const bool labels = argc == 3 && std::strcmp(argv[2], "--labels") == 0;
    if (argc != 3 || !ref.load(argv[1], false) || (!labels && !candidate.load(argv[2], true)))
        return 2;
    std::vector<float> scratch(workspace_floats);
    auto* a = scratch.data();
    std::vector<uint8_t> pixels(256 * 256 * 3);
    const fd_image im{{pixels.data(), nullptr, nullptr}, {768, 0, 0}, 256, 256, FD_BGR, 0};
    const Roi roi{128, 128, 1, 1, 0, 192};
    while (std::fread(pixels.data(), 1, pixels.size(), stdin) == pixels.size()) {
        float desired[face_rows], predicted[face_rows];
        auto* m = RGB::stem<3>(im, roi, a, a, ref.weights.data(), 0, false);
        RGB::body(a, m, 0, nullptr, desired, ref.tail.data(), false, 48, false);
        if (labels) {
            // Distillation uses the original presence logit, including on
            // negative crops. Teacher iris targets only exist for detections.
            float gaze[4]{};
            if (desired[0] >= 0)
                for (int i = 0; i < 2; ++i)
                    RGB::iris(a, a + RGB::plane, ref.weights.data() + face_weights,
                              ref.tail.data() + face_rows * 289, desired, i, gaze + 2 * i, 48);
            write(desired, face_rows);
            write(gaze, 4);
            continue;
        }
        m = Near::stem<1>(im, roi, a, a, candidate.weights.data(), 0, false);
        constexpr int size = near_side / 4;
        const auto* embedding =
            Near::body(a, m, 0, nullptr, predicted, candidate.tail.data(), true, size, false);
        if (desired[0] < 0 || predicted[0] < 0)
            continue;
        write(desired, face_rows);
        write(predicted, face_rows);
        write(embedding, 288);
        float* eye_data = a + Near::plane;
        for (int eye = 0; eye < 2; ++eye) {
            const auto window = Near::eye_window(predicted + 215 + eye * 142, eye);
            Near::sample_eye(a, eye_data, window, size);
            float* pooled = eye_data + 8192;
            Near::pool_eye(eye_data, pooled);
            write(pooled, near_eye);
            float xy[2];
            RGB::eye_cnn(eye_data, ref.weights.data() + face_weights, ref.tail.data() + face_rows * 289,
                         eye, xy);
            write(xy, 2);
        }
    }
    return std::ferror(stdin) || std::fflush(stdout) ? 3 : 0;
}
