#pragma once

// Include inside fd::kernels only in the optional ARMv8.2 FP16 translation unit.
// Use binary16 bits for storage; arithmetic and accumulators use eight lanes.
inline float16x8_t loadv(const uint16_t* p) {
    return vreinterpretq_f16_u16(vld1q_u16(p));
}
inline void storev(uint16_t* p, float16x8_t value) {
    vst1q_u16(p, vreinterpretq_u16_f16(value));
}
inline float16x8_t dup(uint16_t bits) {
    return vreinterpretq_f16_u16(vdupq_n_u16(bits));
}
inline float16x8_t madd(float16x8_t a, float16x8_t b, float16x8_t c) {
    return vfmaq_f16(c, a, b);
}
inline float16x8_t residual_add(float16x8_t a, float16x8_t b) {
    return vaddq_f16(a, b);
}
inline float16x8_t vmax(float16x8_t a, float16x8_t b) {
    return vmaxq_f16(a, b);
}
inline float16x8_t vmin(float16x8_t a, float16x8_t b) {
    return vminq_f16(a, b);
}

template <int I, int pitch, int P, int groups>
inline void accumulate(const uint16_t* src, const uint16_t* weights, float16x8_t (&sums)[P][groups]) {
    static_assert(I % 8 == 0);
    for (int i = 0; i < I; i += 8) {
        float16x8_t input[P];
        for (int p = 0; p < P; ++p)
            input[p] = loadv(src + p * pitch + i);
        auto apply = [&](auto lane) {
            for (int k = 0; k < groups; ++k) {
                auto filter = loadv(weights + (i + lane) * groups * 8 + k * 8);
                for (int p = 0; p < P; ++p)
                    sums[p][k] = vfmaq_laneq_f16(sums[p][k], filter, input[p], decltype(lane)::value);
            }
        };
        apply(std::integral_constant<int, 0>{});
        apply(std::integral_constant<int, 1>{});
        apply(std::integral_constant<int, 2>{});
        apply(std::integral_constant<int, 3>{});
        apply(std::integral_constant<int, 4>{});
        apply(std::integral_constant<int, 5>{});
        apply(std::integral_constant<int, 6>{});
        apply(std::integral_constant<int, 7>{});
    }
}
