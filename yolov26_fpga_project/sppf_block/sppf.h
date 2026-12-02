#ifndef SPPF_H
#define SPPF_H

#include "../gemm_engine/gemm_engine.h"

constexpr int channels       = 128;
constexpr int height         = 10;
constexpr int width          = 10;
constexpr int spatial_size   = height * width;
constexpr int channel_blocks = channels / GEMM_IC_LANES; // 8 x 16-channel words per pixel
constexpr int sppf_words     = spatial_size * channel_blocks;

// Buffers are stored in packed NHWC-16 order (matching gemm_engine.h):
//   word_idx = (h * width + w) * num_ch_blocks + (ch / 16), lane = ch % 16.
void max_pool(const word128_t input[sppf_words], word128_t output[sppf_words]);

// Calls max_pool three times and concatenates [input, p1, p2, p3] along channels
// into a 512-channel (32 blocks/pixel) NHWC-16 tensor.
void sppf_pool_concat(const word128_t input[sppf_words], word128_t output[4 * sppf_words]);

// Runs the full INT8 SPPF block using conv1x1_gemm_engine for cv1 (256->128, linear)
// and cv2 (512->256, SiLU + fused residual shortcut from input).
void sppf(
    const word128_t        input[2 * sppf_words],
    const word256_t*       weights_ddr,
    const int32_t*         bias_folded,
    const uint16_t*        requant_m,
    const uint8_t*         requant_shift,
    const int8_t           silu_lut_cv1[EPI_SILU_LUT_SIZE],
    const int8_t           silu_lut_cv2[EPI_SILU_LUT_SIZE],
    const int16_t          res_lut_cv2[EPI_RES_LUT_SIZE],
    const Conv1x1LayerCfg& cfg1,
    const Conv1x1LayerCfg& cfg2,
    word128_t              output[2 * sppf_words]
);

#endif
