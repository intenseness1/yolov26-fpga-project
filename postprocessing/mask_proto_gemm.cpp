#include "postprocessing.h"

namespace {

using postprocessing::kMaskChannels;
using postprocessing::kMaxDetections;
using postprocessing::kPrototypePixels;

constexpr int kTilePixels = 128;
constexpr int kParallelPixels = 4;
constexpr int kGroupsPerTile = kTilePixels / kParallelPixels;

static_assert(kPrototypePixels % kTilePixels == 0, "prototype plane must contain whole tiles");
static_assert(kTilePixels % kParallelPixels == 0, "tile must contain whole pixel groups");

}  // namespace

extern "C" int mask_proto_gemm(const float* prototypes, const float* coefficients,
                               float* logits, int count) {
    if (count < 0 || count > kMaxDetections) {
        return -1;
    }

    for (int detection = 0; detection < count; ++detection) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=0 max=300
#endif
        for (int pixel = 0; pixel < kPrototypePixels; ++pixel) {
            float sum = 0.0f;
            for (int channel = 0; channel < kMaskChannels; ++channel) {
                sum += coefficients[detection * kMaskChannels + channel] *
                       prototypes[channel * kPrototypePixels + pixel];
            }
            logits[detection * kPrototypePixels + pixel] = sum;
        }
    }
    return 0;
}

extern "C" int mask_proto_gemm_optimized(const float* prototypes, const float* coefficients,
                                         float* logits, int count) {
    if (count < 0 || count > kMaxDetections) {
        return -1;
    }
    if (count == 0) {
        return 0;
    }

    float coefficient_cache[kMaxDetections * kMaskChannels];
    for (int value = 0; value < count * kMaskChannels; ++value) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=32 max=9600
#pragma HLS PIPELINE II=1
#endif
        coefficient_cache[value] = coefficients[value];
    }

    // Burst-read one contiguous span per prototype channel, then reuse it for
    // every detection. Each lane has its own RAM bank during the dot products.
    float prototype_tile[kMaskChannels][kGroupsPerTile][kParallelPixels];
#ifdef __SYNTHESIS__
#pragma HLS ARRAY_PARTITION variable=prototype_tile complete dim=3
#endif
    for (int tile = 0; tile < kPrototypePixels; tile += kTilePixels) {
        for (int channel = 0; channel < kMaskChannels; ++channel) {
            const int input_offset = channel * kPrototypePixels + tile;
            for (int pixel = 0; pixel < kTilePixels; ++pixel) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
                prototype_tile[channel][pixel / kParallelPixels][pixel % kParallelPixels] =
                    prototypes[input_offset + pixel];
            }
        }

        for (int detection = 0; detection < count; ++detection) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=1 max=300
#endif
            float partial[kGroupsPerTile][kParallelPixels];
#ifdef __SYNTHESIS__
#pragma HLS ARRAY_PARTITION variable=partial complete dim=2
#endif
            for (int group = 0; group < kGroupsPerTile; ++group) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
                for (int lane = 0; lane < kParallelPixels; ++lane) {
#ifdef __SYNTHESIS__
#pragma HLS UNROLL
#endif
                    partial[group][lane] = 0.0f;
                }
            }

            for (int channel = 0; channel < kMaskChannels; ++channel) {
                const float coefficient = coefficient_cache[detection * kMaskChannels + channel];
                // Consecutive iterations update different pixel groups. Each
                // pixel still accumulates the channels in baseline order.
                for (int group = 0; group < kGroupsPerTile; ++group) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=partial inter false
#endif
                    for (int lane = 0; lane < kParallelPixels; ++lane) {
#ifdef __SYNTHESIS__
#pragma HLS UNROLL
#endif
                        partial[group][lane] += coefficient * prototype_tile[channel][group][lane];
                    }
                }
            }

            const int output_offset = detection * kPrototypePixels + tile;
            for (int pixel = 0; pixel < kTilePixels; ++pixel) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
                logits[output_offset + pixel] = partial[pixel / kParallelPixels][pixel % kParallelPixels];
            }
        }
    }
    return 0;
}
