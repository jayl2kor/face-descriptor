#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

namespace fd {

struct Heads {
    const float* level[3];
};

class YuNet {
  public:
    bool load(const char* filename);
    float* prepare(int width, int height);
    Heads forward(int width, int height);
    size_t bytes() const { return (capacity_ + count) * sizeof(float); }
    static const char* backend();

  private:
    static constexpr size_t count = 53104;
    std::unique_ptr<float[]> model_, arena_;
    size_t capacity_ = 0;
};

} // namespace fd
