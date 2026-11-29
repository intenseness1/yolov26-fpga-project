#ifndef YOLO26_RESIZE_WIDE_H
#define YOLO26_RESIZE_WIDE_H

#include "preprocessing.h"

#if defined(YOLO_VITIS_WIDE)
#include <ap_int.h>
using WideBgrWord = ap_uint<128>;
#else
struct alignas(16) WideBgrWord {
    BgrPixel lane[4];
};
#endif

constexpr int max_wide_image_words = (max_image_pixels + 3) / 4;

inline BgrPixel get_wide_pixel(const WideBgrWord& word, int lane) {
#if defined(YOLO_VITIS_WIDE)
    // The constant slices avoid synthesizing a 128-bit variable shifter.
    switch (lane) {
        case 0: return word.range(31, 0).to_uint();
        case 1: return word.range(63, 32).to_uint();
        case 2: return word.range(95, 64).to_uint();
        default: return word.range(127, 96).to_uint();
    }
#else
    return word.lane[lane];
#endif
}

inline void set_wide_pixel(WideBgrWord& word, int lane, BgrPixel pixel) {
#if defined(YOLO_VITIS_WIDE)
    word.range(32 * lane + 31, 32 * lane) = pixel;
#else
    word.lane[lane] = pixel;
#endif
}

// The four lanes are consecutive pixels from the tightly packed image.
// Input covers ceil(width * height / 4) words, with unused tail lanes padded.
int letterbox_resize_wide(const WideBgrWord input[max_wide_image_words], int width, int height,
                          BgrPixel output[model_pixels], int metadata[letterbox_field_count]);

#endif
