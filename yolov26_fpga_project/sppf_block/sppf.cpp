#include "sppf.h"

void max_pool(const word128_t input[sppf_words], word128_t output[sppf_words]) {
    // Fill each output element with the max in its 5x5 spatial window (16 channels per word)
    for (int h = 0; h < height; ++h) {
        for (int w = 0; w < width; ++w) {
            for (int cb = 0; cb < channel_blocks; ++cb) {
                const int ind1 = (h * width + w) * channel_blocks + cb;
                int8_t max_vals[GEMM_IC_LANES];
                for (int lane = 0; lane < GEMM_IC_LANES; ++lane) {
                    max_vals[lane] = get_lane_i8(input[ind1], lane);
                }

                for (int r = h - 2; r < h + 3; ++r) {
                    for (int c = w - 2; c < w + 3; ++c) {
                        if (0 <= r && r < height && 0 <= c && c < width) {
                            const int ind2 = (r * width + c) * channel_blocks + cb;
                            const word128_t cand = input[ind2];
                            for (int lane = 0; lane < GEMM_IC_LANES; ++lane) {
                                const int8_t v = get_lane_i8(cand, lane);
                                if (v > max_vals[lane]) {
                                    max_vals[lane] = v;
                                }
                            }
                        }
                    }
                }

                word128_t out_word = make_zero_word128();
                for (int lane = 0; lane < GEMM_IC_LANES; ++lane) {
                    set_lane_i8(out_word, lane, max_vals[lane]);
                }
                output[ind1] = out_word;
            }
        }
    }
}

void sppf_pool_concat(const word128_t input[sppf_words], word128_t output[4 * sppf_words]) {
    // Calls max_pool three times sequentially and concatenates [input, p1, p2, p3] along channels
    word128_t p1[sppf_words];
    word128_t p2[sppf_words];
    word128_t p3[sppf_words];

    max_pool(input, p1);
    max_pool(p1, p2);
    max_pool(p2, p3);

    for (int pix = 0; pix < spatial_size; ++pix) {
        const int src_base = pix * channel_blocks;
        const int dst_base = pix * (4 * channel_blocks);
        for (int cb = 0; cb < channel_blocks; ++cb) {
            output[dst_base + 0 * channel_blocks + cb] = input[src_base + cb];
            output[dst_base + 1 * channel_blocks + cb] = p1[src_base + cb];
            output[dst_base + 2 * channel_blocks + cb] = p2[src_base + cb];
            output[dst_base + 3 * channel_blocks + cb] = p3[src_base + cb];
        }
    }
}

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
) {
    // Full SPPF block: cv1 (256->128) -> 3x MaxPool + Concat (512) -> cv2 (512->256, SiLU + residual)
    word128_t projected[sppf_words];
    word128_t concat[4 * sppf_words];

    conv1x1_gemm_engine(
        input, input, input, projected,
        weights_ddr, bias_folded, requant_m, requant_shift,
        silu_lut_cv1, res_lut_cv2, cfg1
    );

    sppf_pool_concat(projected, concat);

    // Residual connection (output += input) is fused inside conv1x1_gemm_engine via cfg2.use_res_add
    conv1x1_gemm_engine(
        concat, input, input, output,
        weights_ddr, bias_folded, requant_m, requant_shift,
        silu_lut_cv2, res_lut_cv2, cfg2
    );
}
