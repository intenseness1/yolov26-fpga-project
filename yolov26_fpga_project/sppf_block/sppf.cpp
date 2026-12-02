#include "sppf.h"

void max_pool(const word128_t input[sppf_words], word128_t output[sppf_words]) {
    #pragma HLS INLINE off

    // Fill each output element with the max in its 5x5 spatial window (16 channels per word)
    MAXPOOL_H:
    for (int h = 0; h < height; ++h) {
        MAXPOOL_W:
        for (int w = 0; w < width; ++w) {
            MAXPOOL_CB:
            for (int cb = 0; cb < channel_blocks; ++cb) {
                const int ind1 = (h * width + w) * channel_blocks + cb;
                int8_t max_vals[GEMM_IC_LANES];
                #pragma HLS ARRAY_PARTITION variable=max_vals complete dim=1

                const word128_t center = input[ind1];
                MAXPOOL_INIT:
                for (int lane = 0; lane < GEMM_IC_LANES; ++lane) {
                    #pragma HLS UNROLL
                    max_vals[lane] = get_lane_i8(center, lane);
                }

                MAXPOOL_R:
                for (int r = h - 2; r < h + 3; ++r) {
                    MAXPOOL_C:
                    for (int c = w - 2; c < w + 3; ++c) {
                        #pragma HLS PIPELINE II=1
                        if (0 <= r && r < height && 0 <= c && c < width) {
                            const int ind2 = (r * width + c) * channel_blocks + cb;
                            const word128_t cand = input[ind2];
                            MAXPOOL_CMP:
                            for (int lane = 0; lane < GEMM_IC_LANES; ++lane) {
                                #pragma HLS UNROLL
                                const int8_t v = get_lane_i8(cand, lane);
                                if (v > max_vals[lane]) {
                                    max_vals[lane] = v;
                                }
                            }
                        }
                    }
                }

                word128_t out_word = make_zero_word128();
                MAXPOOL_PACK:
                for (int lane = 0; lane < GEMM_IC_LANES; ++lane) {
                    #pragma HLS UNROLL
                    set_lane_i8(out_word, lane, max_vals[lane]);
                }
                output[ind1] = out_word;
            }
        }
    }
}

void sppf_pool_concat(const word128_t input[sppf_words], word128_t output[4 * sppf_words]) {
    #pragma HLS INLINE off
    #pragma HLS ALLOCATION function instances=max_pool limit=1

    // Calls max_pool three times sequentially and concatenates [input, p1, p2, p3] along channels
    word128_t p1[sppf_words];
    word128_t p2[sppf_words];
    word128_t p3[sppf_words];

    max_pool(input, p1);
    max_pool(p1, p2);
    max_pool(p2, p3);

    // 1 read + 1 write per cycle -> guaranteed II=1 without output BRAM port contention
    SPPF_CONCAT_PIX:
    for (int pix = 0; pix < spatial_size; ++pix) {
        const int src_base = pix * channel_blocks;
        const int dst_base = pix * (4 * channel_blocks);
        SPPF_CONCAT_PART:
        for (int part = 0; part < 4; ++part) {
            SPPF_CONCAT_CB:
            for (int cb = 0; cb < channel_blocks; ++cb) {
                #pragma HLS PIPELINE II=1
                word128_t val = make_zero_word128();
                if (part == 0) {
                    val = input[src_base + cb];
                } else if (part == 1) {
                    val = p1[src_base + cb];
                } else if (part == 2) {
                    val = p2[src_base + cb];
                } else {
                    val = p3[src_base + cb];
                }
                output[dst_base + part * channel_blocks + cb] = val;
            }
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
    #pragma HLS ALLOCATION function instances=conv1x1_gemm_engine limit=1

    // Full SPPF block: cv1 (256->128) -> 3x MaxPool + Concat (512) -> cv2 (512->256, SiLU + residual)
    word128_t projected[sppf_words];
    word128_t concat[4 * sppf_words];
    #pragma HLS BIND_STORAGE variable=projected type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=concat type=ram_2p impl=bram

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
