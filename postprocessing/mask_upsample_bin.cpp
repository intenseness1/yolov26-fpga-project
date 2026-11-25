#include "postprocessing.h"

namespace {
using postprocessing::kCanvasPixels;
using postprocessing::kCanvasSize;
using postprocessing::kMaxDetections;
using postprocessing::kPrototypePixels;
using postprocessing::kPrototypeSize;

static_assert(kCanvasSize == kPrototypeSize * 4, "half-pixel mapping assumes a fourfold resize");

struct AxisSample {
    int first;
    int second;
    float second_weight;
};

AxisSample sample_axis(int position) {
    // With align_corners=False and 4x upsampling, the source center is (2p - 3) / 8.
    // Clamp negative positions and repeat the final source pixel at the other edge.
    const int center = 2 * position - 3;
    const int numerator = center < 0 ? 0 : center;
    const int first = numerator >> 3;
    const int second = first < kPrototypeSize - 1 ? first + 1 : first;
    return {first, second, static_cast<float>(numerator & 7) * 0.125f};
}

float bilinear(float top_left, float top_right, float bottom_left, float bottom_right,
               float horizontal, float vertical) {
    const float left = 1.0f - horizontal;
    const float top = 1.0f - vertical;
    const float upper = left * top_left + horizontal * top_right;
    const float lower = left * bottom_left + horizontal * bottom_right;
    return top * upper + vertical * lower;
}

int clipped_ceil(float value) {
    if (value <= 0.0f) {
        return 0;
    }
    if (value >= static_cast<float>(kCanvasSize)) {
        return kCanvasSize;
    }
    const int whole = static_cast<int>(value);
    return whole + (static_cast<float>(whole) < value ? 1 : 0);
}

struct Crop {
    int left;
    int top;
    int right;
    int bottom;
};

Crop load_crop(const float* coordinates) {
    const float left = coordinates[0];
    const float top = coordinates[1];
    const float right = coordinates[2];
    const float bottom = coordinates[3];
    // An empty or unordered box (including a NaN bound) selects no output pixels.
    if (!(left < right && top < bottom)) {
        return {0, 0, 0, 0};
    }
    // For integer pixel indices, x1 <= x < x2 is the half-open interval
    // [ceil(x1), ceil(x2)). Clipping also makes infinities safe to handle.
    return {clipped_ceil(left), clipped_ceil(top), clipped_ceil(right), clipped_ceil(bottom)};
}

}  // namespace

extern "C" int mask_upsample_bin(const float* logits, const float* boxes_xyxy,
                                unsigned char* masks, int count) {
    if (count < 0 || count > kMaxDetections) {
        return -1;
    }

    for (int mask = 0; mask < count; ++mask) {
#pragma HLS LOOP_TRIPCOUNT min=0 max=300
        const float* source = logits + mask * kPrototypePixels;
        const float* box = boxes_xyxy + mask * 4;
        unsigned char* output = masks + mask * kCanvasPixels;
        for (int y = 0; y < kCanvasSize; ++y) {
            const float fy = static_cast<float>(y);
            const AxisSample sy = sample_axis(y);
            for (int x = 0; x < kCanvasSize; ++x) {
                const float fx = static_cast<float>(x);
                unsigned char value = 0;
                if (fy >= box[1] && fy < box[3] && fx >= box[0] && fx < box[2]) {
                    const AxisSample sx = sample_axis(x);
                    const int top_offset = sy.first * kPrototypeSize;
                    const int bottom_offset = sy.second * kPrototypeSize;
                    const float logit = bilinear(source[top_offset + sx.first], source[top_offset + sx.second],
                                                 source[bottom_offset + sx.first], source[bottom_offset + sx.second],
                                                 sx.second_weight, sy.second_weight);
                    value = static_cast<unsigned char>(logit > 0.0f);
                }
                output[y * kCanvasSize + x] = value;
            }
        }
    }
    return 0;
}

extern "C" int mask_upsample_bin_optimized(const float* logits, const float* boxes_xyxy,
                                          unsigned char* masks, int count) {
    if (count < 0 || count > kMaxDetections) {
        return -1;
    }
    if (count == 0) {
        return 0;
    }

    AxisSample horizontal[kCanvasSize];
    for (int x = 0; x < kCanvasSize; ++x) {
#pragma HLS PIPELINE II=1
        horizontal[x] = sample_axis(x);
    }

    float even_row[kPrototypeSize];
    float odd_row[kPrototypeSize];
#pragma HLS BIND_STORAGE variable=even_row type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=odd_row type=ram_2p impl=bram

    for (int mask = 0; mask < count; ++mask) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=300
        const float* source = logits + mask * kPrototypePixels;
        const Crop crop = load_crop(boxes_xyxy + mask * 4);
        unsigned char* output = masks + mask * kCanvasPixels;
        int cached_even = -1;
        int cached_odd = -1;

        for (int y = 0; y < kCanvasSize; ++y) {
            const AxisSample sy = sample_axis(y);
            const bool active_row = y >= crop.top && y < crop.bottom && crop.left < crop.right;
            const bool top_is_even = (sy.first & 1) == 0;
            const bool two_rows = sy.first != sy.second;
            const bool need_even = top_is_even || two_rows;
            const bool need_odd = !top_is_even || two_rows;

            if (active_row) {
                const int even_index = top_is_even ? sy.first : sy.second;
                const int odd_index = top_is_even ? sy.second : sy.first;

                // Each row arrives as a contiguous burst. Reuse it for subsequent output rows.
                if (need_even && cached_even != even_index) {
                    const int row_offset = even_index * kPrototypeSize;
                    for (int column = 0; column < kPrototypeSize; ++column) {
#pragma HLS PIPELINE II=1
                        even_row[column] = source[row_offset + column];
                    }
                    cached_even = even_index;
                }
                if (need_odd && cached_odd != odd_index) {
                    const int row_offset = odd_index * kPrototypeSize;
                    for (int column = 0; column < kPrototypeSize; ++column) {
#pragma HLS PIPELINE II=1
                        odd_row[column] = source[row_offset + column];
                    }
                    cached_odd = odd_index;
                }
            }

            for (int x = 0; x < kCanvasSize; ++x) {
#pragma HLS PIPELINE II=1
                unsigned char value = 0;
                if (active_row && x >= crop.left && x < crop.right) {
                    const AxisSample sx = horizontal[x];
                    // Two reads per bank give HLS statically identifiable BRAM ports.
                    const float even_left = need_even ? even_row[sx.first] : 0.0f;
                    const float even_right = need_even ? even_row[sx.second] : 0.0f;
                    const float odd_left = need_odd ? odd_row[sx.first] : 0.0f;
                    const float odd_right = need_odd ? odd_row[sx.second] : 0.0f;

                    const float top_left = top_is_even ? even_left : odd_left;
                    const float top_right = top_is_even ? even_right : odd_right;
                    const float bottom_left = !two_rows ? top_left : (top_is_even ? odd_left : even_left);
                    const float bottom_right = !two_rows ? top_right : (top_is_even ? odd_right : even_right);
                    const float logit = bilinear(top_left, top_right, bottom_left, bottom_right,
                                                 sx.second_weight, sy.second_weight);
                    value = static_cast<unsigned char>(logit > 0.0f);
                }
                output[y * kCanvasSize + x] = value;
            }
        }
    }
    return 0;
}
