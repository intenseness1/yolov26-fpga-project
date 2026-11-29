#include "preprocessing.h"

namespace {
constexpr uint64_t unit = uint64_t{1} << quant_fraction_bits;

bool valid_controls(uint32_t gain, int zero_point) {
    return gain != 0 && gain <= max_quant_gain && zero_point >= -128 && zero_point <= 127;
}

int8_t quantize(uint8_t channel, uint32_t gain_q24, int zero_point) {
    const uint64_t product = uint64_t{channel} * gain_q24;
    const unsigned integral = product >> quant_fraction_bits;
    const unsigned fraction = product & (unit - 1);
    const bool round_up = fraction > unit / 2 || (fraction == unit / 2 && (integral & 1));
    const int shifted = static_cast<int>(integral) + round_up + zero_point;
    return static_cast<int8_t>(shifted > 127 ? 127 : shifted < -128 ? -128 : shifted);
}

void quantize_plane(const BgrPixel input[model_pixels], uint32_t gain_q24, int zero_point,
                    int shift, int8_t output[model_pixels]) {
    for (int pixel = 0; pixel < model_pixels; ++pixel) {
        output[pixel] = quantize((input[pixel] >> shift) & 255, gain_q24, zero_point);
    }
}
}  // namespace

int norm_quant_stream(const BgrPixel input[model_pixels], uint32_t gain_q24, int zero_point,
                      int8_t r[model_pixels], int8_t g[model_pixels], int8_t b[model_pixels]) {
    if (!valid_controls(gain_q24, zero_point)) {
        return -1;
    }
    quantize_plane(input, gain_q24, zero_point, 16, r);
    quantize_plane(input, gain_q24, zero_point, 8, g);
    quantize_plane(input, gain_q24, zero_point, 0, b);
    return 0;
}

int norm_quant_stream_optimized(const BgrPixel input[model_pixels], uint32_t gain_q24, int zero_point,
                                int8_t r[model_pixels], int8_t g[model_pixels], int8_t b[model_pixels]) {
    if (!valid_controls(gain_q24, zero_point)) {
        return -1;
    }
    for (int pixel = 0; pixel < model_pixels; ++pixel) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
        const BgrPixel bgr = input[pixel];
        r[pixel] = quantize((bgr >> 16) & 255, gain_q24, zero_point);
        g[pixel] = quantize((bgr >> 8) & 255, gain_q24, zero_point);
        b[pixel] = quantize(bgr & 255, gain_q24, zero_point);
    }
    return 0;
}
