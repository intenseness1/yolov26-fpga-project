#include "preprocessing.h"

#ifdef YOLO_WIDE_EXPERIMENT
#include "resize_wide.h"
#endif

namespace {
constexpr BgrPixel gray = 0x00727272;
constexpr int fraction_bits = 12;
constexpr unsigned one = 1U << fraction_bits;

struct Sample {
    int first;
    int second;
    unsigned fraction;
};

int python_round(double value) {
    const int integral = static_cast<int>(value);
    const double fraction = value - integral;
    return integral + (fraction > 0.5 || (fraction == 0.5 && (integral & 1)));
}

bool set_geometry(int width, int height, int metadata[letterbox_field_count]) {
    if (width < 1 || height < 1 || width > max_image_side || height > max_image_side) {
        return false;
    }
    const int long_side = width > height ? width : height;
    const double ratio = static_cast<double>(model_size) / long_side;
    const int new_width = python_round(width * ratio);
    const int new_height = python_round(height * ratio);
    const int inner_width = new_width > 0 ? new_width : 1;
    const int inner_height = new_height > 0 ? new_height : 1;
    const int horizontal = model_size - inner_width;
    const int vertical = model_size - inner_height;

    metadata[source_width] = width;
    metadata[source_height] = height;
    metadata[resized_width] = inner_width;
    metadata[resized_height] = inner_height;
    metadata[pad_left] = horizontal / 2;
    metadata[pad_top] = vertical / 2;
    metadata[pad_right] = horizontal - horizontal / 2;
    metadata[pad_bottom] = vertical - vertical / 2;
    metadata[scale_numerator] = model_size;
    metadata[scale_denominator] = long_side;
    return true;
}

Sample locate(int position, int source, int destination) {
    // Half-pixel mapping, using a nonnegative numerator after clamping.
    const int denominator = 2 * destination;
    const int numerator = (2 * position + 1) * source - destination;
    if (numerator <= 0) {
        return {0, 0, 0};
    }
    if (numerator >= (source - 1) * denominator) {
        return {source - 1, source - 1, 0};
    }
    const int first = numerator / denominator;
    const unsigned remainder = numerator % denominator;
    const unsigned fraction = (remainder * one + denominator / 2) / denominator;
    return {first, first + 1, fraction};
}

BgrPixel blend(BgrPixel tl, BgrPixel tr, BgrPixel bl, BgrPixel br, unsigned fx, unsigned fy) {
    BgrPixel output = 0;
    for (int shift = 0; shift < 24; shift += 8) {
        const unsigned top = ((tl >> shift) & 255) * (one - fx) + ((tr >> shift) & 255) * fx;
        const unsigned bottom = ((bl >> shift) & 255) * (one - fx) + ((br >> shift) & 255) * fx;
        // The weighted Q24 sum is at most 255*2^24 and fits in uint32_t including rounding.
        const unsigned value = top * (one - fy) + bottom * fy;
        output |= ((value + (1U << (2 * fraction_bits - 1))) >> (2 * fraction_bits)) << shift;
    }
    return output;
}

void store_geometry(const int geometry[letterbox_field_count], int metadata[letterbox_field_count]) {
    for (int field = 0; field < letterbox_field_count; ++field) {
        metadata[field] = geometry[field];
    }
}
}  // namespace

int letterbox_resize(const BgrPixel input[max_image_pixels], int width, int height,
                     BgrPixel output[model_pixels], int metadata[letterbox_field_count]) {
    int geometry[letterbox_field_count];
    if (!set_geometry(width, height, geometry)) {
        return -1;
    }
    store_geometry(geometry, metadata);
    for (int y = 0; y < model_size; ++y) {
        for (int x = 0; x < model_size; ++x) {
            const int dx = x - geometry[pad_left];
            const int dy = y - geometry[pad_top];
            BgrPixel pixel = gray;
            if (dx >= 0 && dx < geometry[resized_width] && dy >= 0 && dy < geometry[resized_height]) {
                const Sample sx = locate(dx, width, geometry[resized_width]);
                const Sample sy = locate(dy, height, geometry[resized_height]);
                const int top = sy.first * width;
                const int bottom = sy.second * width;
                pixel = blend(input[top + sx.first], input[top + sx.second],
                              input[bottom + sx.first], input[bottom + sx.second],
                              sx.fraction, sy.fraction);
            }
            output[y * model_size + x] = pixel;
        }
    }
    return 0;
}

int letterbox_resize_optimized(const BgrPixel input[max_image_pixels], int width, int height,
                               BgrPixel output[model_pixels], int metadata[letterbox_field_count]) {
    int geometry[letterbox_field_count];
    if (!set_geometry(width, height, geometry)) {
        return -1;
    }
    store_geometry(geometry, metadata);

    Sample columns[model_size];
    for (int x = 0; x < geometry[resized_width]; ++x) {
#ifdef __SYNTHESIS__
#if YOLO_INPUT_SIZE == 320
#pragma HLS LOOP_TRIPCOUNT min=1 max=320
#else
#pragma HLS LOOP_TRIPCOUNT min=1 max=640
#endif
#endif
        columns[x] = locate(x, width, geometry[resized_width]);
    }

    BgrPixel rows[2][max_image_side];
#ifdef __SYNTHESIS__
#pragma HLS ARRAY_PARTITION variable=rows complete dim=1
#pragma HLS BIND_STORAGE variable=rows type=ram_2p impl=bram
#endif
    int cached[2] = {-1, -1};
    for (int y = 0; y < model_size; ++y) {
        const int dy = y - geometry[pad_top];
        const bool row_in_content = dy >= 0 && dy < geometry[resized_height];
        Sample sy{};
        if (row_in_content) {
            sy = locate(dy, height, geometry[resized_height]);
            for (int source_row = sy.first; source_row <= sy.second; ++source_row) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=1 max=2
#endif
                const int bank = source_row & 1;
                if (cached[bank] != source_row) {
                    for (int x = 0; x < width; ++x) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=1920
#endif
                        rows[bank][x] = input[source_row * width + x];
                    }
                    cached[bank] = source_row;
                }
            }
        }

        for (int x = 0; x < model_size; ++x) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
            const int dx = x - geometry[pad_left];
            BgrPixel pixel = gray;
            if (row_in_content && dx >= 0 && dx < geometry[resized_width]) {
                const Sample sx = columns[dx];
                const BgrPixel tl = rows[sy.first & 1][sx.first];
                const BgrPixel tr = rows[sy.first & 1][sx.second];
                const BgrPixel bl = sy.first == sy.second ? tl : rows[sy.second & 1][sx.first];
                const BgrPixel br = sy.first == sy.second ? tr : rows[sy.second & 1][sx.second];
                pixel = blend(tl, tr, bl, br, sx.fraction, sy.fraction);
            }
            output[y * model_size + x] = pixel;
        }
    }
    return 0;
}

#ifdef YOLO_WIDE_EXPERIMENT
int letterbox_resize_wide(const WideBgrWord input[max_wide_image_words], int width, int height,
                               BgrPixel output[model_pixels], int metadata[letterbox_field_count]) {
    int geometry[letterbox_field_count];
    if (!set_geometry(width, height, geometry)) {
        return -1;
    }
    store_geometry(geometry, metadata);

    Sample columns[model_size];
    for (int x = 0; x < geometry[resized_width]; ++x) {
#ifdef __SYNTHESIS__
#if YOLO_INPUT_SIZE == 320
#pragma HLS LOOP_TRIPCOUNT min=1 max=320
#else
#pragma HLS LOOP_TRIPCOUNT min=1 max=640
#endif
#endif
        columns[x] = locate(x, width, geometry[resized_width]);
    }

    // A tight image can begin a row in any lane, so allow one extra word per row.
    constexpr int max_row_words = (max_image_side + 6) / 4;
    WideBgrWord rows[2][max_row_words];
#ifdef __SYNTHESIS__
#pragma HLS ARRAY_PARTITION variable=rows complete dim=1
#pragma HLS BIND_STORAGE variable=rows type=ram_2p impl=bram
#endif
    int cached[2] = {-1, -1};
    for (int y = 0; y < model_size; ++y) {
        const int dy = y - geometry[pad_top];
        const bool row_in_content = dy >= 0 && dy < geometry[resized_height];
        Sample sy{};
        if (row_in_content) {
            sy = locate(dy, height, geometry[resized_height]);
            for (int source_row = sy.first; source_row <= sy.second; ++source_row) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=1 max=2
#endif
                const int bank = source_row & 1;
                if (cached[bank] != source_row) {
                    const int start = source_row * width;
                    const int first_word = start / 4;
                    const int word_count = (start % 4 + width + 3) / 4;
                    for (int x = 0; x < word_count; ++x) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=481
#endif
                        rows[bank][x] = input[first_word + x];
                    }
                    cached[bank] = source_row;
                }
            }
        }

        const int top_lane = (sy.first * width) % 4;
        const int bottom_lane = (sy.second * width) % 4;
        for (int x = 0; x < model_size; ++x) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
            const int dx = x - geometry[pad_left];
            BgrPixel pixel = gray;
            if (row_in_content && dx >= 0 && dx < geometry[resized_width]) {
                const Sample sx = columns[dx];
                const bool top_is_even = (sy.first & 1) == 0;
                const bool one_row = sy.first == sy.second;
                const int even_lane = top_is_even ? top_lane : bottom_lane;
                const int odd_lane = top_is_even ? bottom_lane : top_lane;
                const int even_left = even_lane + sx.first;
                const int even_right = even_lane + sx.second;
                const int odd_left = odd_lane + sx.first;
                const int odd_right = odd_lane + sx.second;

                BgrPixel even_l = 0, even_r = 0, odd_l = 0, odd_r = 0;
                // Each BRAM bank has two fixed read ports. Skip the unused bank at a clamped edge.
                if (top_is_even || !one_row) {
                    even_l = get_wide_pixel(rows[0][even_left / 4], even_left % 4);
                    even_r = get_wide_pixel(rows[0][even_right / 4], even_right % 4);
                }
                if (!top_is_even || !one_row) {
                    odd_l = get_wide_pixel(rows[1][odd_left / 4], odd_left % 4);
                    odd_r = get_wide_pixel(rows[1][odd_right / 4], odd_right % 4);
                }

                const BgrPixel tl = top_is_even ? even_l : odd_l;
                const BgrPixel tr = top_is_even ? even_r : odd_r;
                const BgrPixel bl = one_row ? tl : top_is_even ? odd_l : even_l;
                const BgrPixel br = one_row ? tr : top_is_even ? odd_r : even_r;
                pixel = blend(tl, tr, bl, br, sx.fraction, sy.fraction);
            }
            output[y * model_size + x] = pixel;
        }
    }
    return 0;
}
#endif
