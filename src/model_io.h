#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>

namespace fd {
// Little-endian, versioned model with an FNV-1a checksum for accidental corruption.
class ModelReader {
    std::unique_ptr<FILE, decltype(&std::fclose)> file_;
    uint32_t expected_ = 0, hash_ = 2166136261U;
    char header_[8]{};

  public:
    explicit ModelReader(const char* path) : file_(std::fopen(path, "rb"), std::fclose) {
        if (!file_ || std::fread(header_, 1, 8, file_.get()) != 8 ||
            std::fread(&expected_, 4, 1, file_.get()) != 1)
            file_.reset();
    }
    bool type(const char* magic) const { return file_ && !std::memcmp(header_, magic, 8); }
    bool read(void* dst, size_t size) {
        if (!file_ || std::fread(dst, 1, size, file_.get()) != size)
            return false;
        auto bytes = static_cast<const uint8_t*>(dst);
        for (size_t i = 0; i < size; ++i)
            hash_ = (hash_ ^ bytes[i]) * 16777619U;
        return true;
    }
    static bool decode_half(const uint16_t* source, float* dst, size_t count) {
        for (size_t j = 0; j < count; ++j) {
            const int v = source[j], exp = (v >> 10) & 31, mant = v & 1023;
            if (exp == 31)
                return false;
            const float value = std::ldexp(float(exp ? mant + 1024 : mant), exp ? exp - 25 : -24);
            dst[j] = (v & 32768) ? -value : value;
        }
        return true;
    }
    bool half(float* dst, size_t count) {
        uint16_t source[2048];
        while (count) {
            size_t n = std::min<size_t>(2048, count);
            if (!read(source, 2 * n) || !decode_half(source, dst, n))
                return false;
            dst += n;
            count -= n;
        }
        return true;
    }
    bool complete() {
        return file_ && hash_ == expected_ && std::fgetc(file_.get()) == EOF &&
               !std::ferror(file_.get());
    }
};
} // namespace fd
