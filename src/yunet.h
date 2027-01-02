#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

namespace fd {
class Workers;

// A paired stream alternates detector and mesh calls. Each call overwrites
// the storage before use. No intermediate outputs are retained across calls.
struct Arena {
    Workers* pair = nullptr; // Borrowed from the paired mesh until it detaches.
    std::unique_ptr<std::byte[]> data;
    // A 64-byte start keeps adjacent workers on separate cache lines.
    static constexpr size_t padding = 64 / sizeof(float) - 1;
    size_t capacity = 0;
    float* begin() const {
        void* ptr = data.get();
        size_t size = (capacity + padding) * sizeof(float);
        return static_cast<float*>(std::align(64, capacity * sizeof(float), ptr, size));
    }
    void reserve(size_t n) {
        if (n > capacity) {
            data.reset(new std::byte[(n + padding) * sizeof(float)]);
            capacity = n;
        }
    }
    size_t bytes() const {
        return sizeof(*this) + (capacity ? (capacity + padding) * sizeof(float) : 0);
    }
};

struct RemainingRows;
struct Heads {
    const float* level[3];
};

constexpr size_t scan_count = 9296;

class YuNet {
  public:
    bool load(const char* filename, bool video_scan = false);
    static bool split_input(int w, int h) { return w * h > 320 * 320; }
    float* prepare(int width, int height, bool split = false);
    Heads forward(int width, int height, RemainingRows* remaining = nullptr);
    size_t bytes() const {
        return (scan_ ? scan_count * sizeof(float) : 0) +
               (video_scan_ ? scan_count * sizeof(uint16_t) : 0) +
               count * (sizeof(float) + (half_ ? sizeof(uint16_t) : 0)) +
               (arena_.use_count() == 1 ? arena_->bytes() : 0);
    }
    std::shared_ptr<Arena> share(int edge, size_t minimum, bool paired);
    Heads infer(RemainingRows& input);
    static const char* backend();

  private:
    static constexpr size_t count = 53104;
    bool video_scan_ = false;
    std::unique_ptr<float[]> scan_;
    std::unique_ptr<float[]> model_;
    std::unique_ptr<uint16_t[]> half_;
    std::shared_ptr<Arena> arena_ = std::make_shared<Arena>();
};

} // namespace fd
