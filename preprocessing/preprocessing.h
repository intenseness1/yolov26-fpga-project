#ifndef YOLO26_PREPROCESSING_H
#define YOLO26_PREPROCESSING_H

#include <cstdint>

#ifndef YOLO_INPUT_SIZE
#define YOLO_INPUT_SIZE 320
#endif

constexpr int model_size = YOLO_INPUT_SIZE;
static_assert(model_size == 320 || model_size == 640, "Supported model sizes are 320 and 640");
constexpr int model_pixels = model_size * model_size;
constexpr int max_image_side = 1920;
constexpr int max_image_pixels = max_image_side * max_image_side;
constexpr int quant_fraction_bits = 24;
constexpr uint32_t max_quant_gain = 0x7fffffffU;

// One row-major BGR pixel per word: B in bits 7:0, G in 15:8, R in 23:16.
using BgrPixel = uint32_t;

enum LetterboxField {
    source_width, source_height, resized_width, resized_height,
    pad_left, pad_top, pad_right, pad_bottom, scale_numerator, scale_denominator,
    letterbox_field_count,
};

// Buffers are caller-owned and disjoint. Returns -1 for invalid dimensions or quantization controls.
int letterbox_resize(const BgrPixel input[max_image_pixels], int width, int height,
                     BgrPixel output[model_pixels], int metadata[letterbox_field_count]);
int letterbox_resize_optimized(const BgrPixel input[max_image_pixels], int width, int height,
                               BgrPixel output[model_pixels], int metadata[letterbox_field_count]);

// Host provides round_even(2^24 / (255 * scale)) and a signed INT8 zero point.
// Bind r/g/b to distinct planes of an RGB CHW tensor, or to separate buffers.
int norm_quant_stream(const BgrPixel input[model_pixels], uint32_t gain_q24, int zero_point,
                      int8_t r[model_pixels], int8_t g[model_pixels], int8_t b[model_pixels]);
int norm_quant_stream_optimized(const BgrPixel input[model_pixels], uint32_t gain_q24, int zero_point,
                                int8_t r[model_pixels], int8_t g[model_pixels], int8_t b[model_pixels]);

#endif
