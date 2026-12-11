#include "spatial_ops.h"

void dwconv3x3(
    const word128_t*    in_buf,
    word128_t*          out_buf,
    const word128_t*    weights_dw,
    const int32_t*      bias_folded,
    const uint16_t*     requant_m,
    const uint8_t*      requant_shift,
    const int8_t        silu_lut[EPI_SILU_LUT_SIZE],
    const SpatialOpCfg& cfg
) {
    #pragma HLS INLINE off

    const uint16_t H      = cfg.in_h;
    const uint16_t W      = cfg.in_w;
    const uint16_t c_blks = cfg.channels / GEMM_IC_LANES;

    // 2 dual-port SiLU LUT banks serve 4 parallel epilogue lanes (II=1, 4 cycles/word)
    int8_t local_silu_lut[2][EPI_SILU_LUT_SIZE];
    #pragma HLS ARRAY_PARTITION variable=local_silu_lut complete dim=1
    #pragma HLS BIND_STORAGE variable=local_silu_lut type=ram_2p impl=bram
    if (cfg.epi_mode == EPI_SILU_INT8) {
        DW_LOAD_SILU:
        for (int i = 0; i < EPI_SILU_LUT_SIZE; ++i) {
            #pragma HLS PIPELINE II=1
            const int8_t v = silu_lut[i];
            local_silu_lut[0][i] = v;
            local_silu_lut[1][i] = v;
        }
    }

    // Cache this layer's 3x3 depthwise weights and per-channel epilogue params on-chip
    word128_t local_w[SPATIAL_MAX_CH_BLKS][SPATIAL_DW_TAPS];
    int32_t   local_bias[SPATIAL_MAX_CH];
    uint16_t  local_m[SPATIAL_MAX_CH];
    uint8_t   local_sh[SPATIAL_MAX_CH];
    #pragma HLS ARRAY_PARTITION variable=local_bias cyclic factor=4 dim=1
    #pragma HLS ARRAY_PARTITION variable=local_m    cyclic factor=4 dim=1
    #pragma HLS ARRAY_PARTITION variable=local_sh   cyclic factor=4 dim=1

    DW_LOAD_W_CB:
    for (uint16_t cb = 0; cb < c_blks; ++cb) {
        #pragma HLS LOOP_TRIPCOUNT min=4 max=16
        DW_LOAD_W_TAP:
        for (int t = 0; t < SPATIAL_DW_TAPS; ++t) {
            #pragma HLS PIPELINE II=1
            local_w[cb][t] = weights_dw[cfg.weight_offset + cb * SPATIAL_DW_TAPS + t];
        }
    }

    DW_LOAD_PARAM:
    for (uint16_t c = 0; c < cfg.channels; ++c) {
        #pragma HLS LOOP_TRIPCOUNT min=64 max=256
        #pragma HLS PIPELINE II=1
        const uint32_t p = cfg.param_offset + c;
        local_bias[c] = bias_folded[p];
        local_m[c]    = requant_m[p];
        local_sh[c]   = requant_shift[p];
    }

    // Pre-build a 16-lane border-padding word filled with cfg.in_zp
    word128_t zp_word = make_zero_word128();
    DW_INIT_ZP:
    for (int l = 0; l < GEMM_IC_LANES; ++l) {
        #pragma HLS UNROLL
        set_lane_i8(zp_word, l, cfg.in_zp);
    }

    // Main 3x3 depthwise convolution loop (16 independent channels in parallel per cycle)
    DW_H:
    for (uint16_t h = 0; h < H; ++h) {
        #pragma HLS LOOP_TRIPCOUNT min=10 max=40
        DW_W:
        for (uint16_t w = 0; w < W; ++w) {
            #pragma HLS LOOP_TRIPCOUNT min=10 max=40
            DW_CB:
            for (uint16_t cb = 0; cb < c_blks; ++cb) {
                #pragma HLS LOOP_TRIPCOUNT min=4 max=16
                #pragma HLS LOOP_FLATTEN off
                int32_t acc[GEMM_IC_LANES];
                #pragma HLS ARRAY_PARTITION variable=acc complete dim=1
                DW_ACC_ZERO:
                for (int l = 0; l < GEMM_IC_LANES; ++l) {
                    #pragma HLS UNROLL
                    acc[l] = 0;
                }

                DW_KY:
                for (int ky = 0; ky < 3; ++ky) {
                    DW_KX:
                    for (int kx = 0; kx < 3; ++kx) {
                        #pragma HLS PIPELINE II=1
                        const int iy = static_cast<int>(h) + ky - 1;
                        const int ix = static_cast<int>(w) + kx - 1;
                        word128_t act_word = zp_word;
                        if (iy >= 0 && iy < static_cast<int>(H) &&
                            ix >= 0 && ix < static_cast<int>(W)) {
                            act_word = in_buf[(iy * W + ix) * c_blks + cb];
                        }
                        const word128_t w_word = local_w[cb][ky * 3 + kx];

                        DW_MAC_16:
                        for (int l = 0; l < GEMM_IC_LANES; ++l) {
                            #pragma HLS UNROLL
                            acc[l] += static_cast<int32_t>(get_lane_i8(act_word, l)) *
                                      static_cast<int32_t>(get_lane_i8(w_word, l));
                        }
                    }
                }

                // 4-lane parallel INT8 epilogue (II=1, 4 cycles per 16-ch word):
                // bias -> per-channel requant -> SiLU LUT or Linear
                int8_t y_out[GEMM_IC_LANES];
                #pragma HLS ARRAY_PARTITION variable=y_out complete dim=1
                const uint16_t ch_base = static_cast<uint16_t>(cb * GEMM_IC_LANES);
                DW_EPI_4:
                for (int g = 0; g < GEMM_IC_LANES; g += 4) {
                    #pragma HLS PIPELINE II=1
                    for (int k = 0; k < 4; ++k) {
                        #pragma HLS UNROLL
                        const int l = g + k;
                        const uint16_t c = static_cast<uint16_t>(ch_base + l);
                        const int32_t biased  = epilogue_add_bias_lane(acc[l], local_bias[c]);
                        const int32_t shifted = epilogue_requant_lane(biased, local_m[c], local_sh[c]);
                        if (cfg.epi_mode == EPI_SILU_INT8) {
                            y_out[l] = epilogue_silu_i8_lane(shifted, local_silu_lut[k >> 1]);
                        } else {
                            y_out[l] = epilogue_linear_i8_lane(shifted, cfg.out_zp);
                        }
                    }
                }

                word128_t out_word = make_zero_word128();
                DW_PACK_16:
                for (int l = 0; l < GEMM_IC_LANES; ++l) {
                    #pragma HLS UNROLL
                    set_lane_i8(out_word, l, y_out[l]);
                }
                out_buf[(h * W + w) * c_blks + cb] = out_word;
            }
        }
    }
}

void upsample_nearest(
    const word128_t* in_buf,
    word128_t*       out_buf,
    uint16_t         in_h,
    uint16_t         in_w,
    uint16_t         channels,
    uint8_t          scale_shift
) {
    #pragma HLS INLINE off

    const uint16_t out_h  = static_cast<uint16_t>(in_h << scale_shift);
    const uint16_t out_w  = static_cast<uint16_t>(in_w << scale_shift);
    const uint16_t c_blks = channels / GEMM_IC_LANES;

    UP_OH:
    for (uint16_t oh = 0; oh < out_h; ++oh) {
        #pragma HLS LOOP_TRIPCOUNT min=20 max=40
        const uint16_t ih = static_cast<uint16_t>(oh >> scale_shift);
        UP_OW:
        for (uint16_t ow = 0; ow < out_w; ++ow) {
            #pragma HLS LOOP_TRIPCOUNT min=20 max=40
            const uint16_t iw = static_cast<uint16_t>(ow >> scale_shift);
            const uint32_t src_base = static_cast<uint32_t>(ih * in_w + iw) * c_blks;
            const uint32_t dst_base = static_cast<uint32_t>(oh * out_w + ow) * c_blks;
            UP_CB:
            for (uint16_t cb = 0; cb < c_blks; ++cb) {
                #pragma HLS LOOP_TRIPCOUNT min=4 max=16
                #pragma HLS PIPELINE II=1
                out_buf[dst_base + cb] = in_buf[src_base + cb];
            }
        }
    }
}

void elem_add_rescaled(
    const word128_t* in_a,
    const word128_t* in_b,
    word128_t*       out_buf,
    const int16_t    res_lut[EPI_RES_LUT_SIZE],
    uint16_t         in_h,
    uint16_t         in_w,
    uint16_t         channels
) {
    #pragma HLS INLINE off

    int16_t res_lut_banks[EPI_LUT_BANKS][EPI_RES_LUT_SIZE];
    #pragma HLS ARRAY_PARTITION variable=res_lut_banks complete dim=1
    epilogue_load_res_lut(res_lut, res_lut_banks);

    const uint32_t total_words =
        static_cast<uint32_t>(in_h) * static_cast<uint32_t>(in_w) * (channels / GEMM_IC_LANES);

    EADD_LOOP:
    for (uint32_t idx = 0; idx < total_words; ++idx) {
        #pragma HLS LOOP_TRIPCOUNT min=400 max=6400
        #pragma HLS PIPELINE II=1
        const word128_t wa = in_a[idx];
        const word128_t wb = in_b[idx];
        int8_t a_lanes[GEMM_IC_LANES];
        int8_t b_lanes[GEMM_IC_LANES];
        int8_t y_lanes[GEMM_IC_LANES];
        #pragma HLS ARRAY_PARTITION variable=a_lanes complete dim=1
        #pragma HLS ARRAY_PARTITION variable=b_lanes complete dim=1
        #pragma HLS ARRAY_PARTITION variable=y_lanes complete dim=1

        EADD_UNPACK:
        for (int l = 0; l < GEMM_IC_LANES; ++l) {
            #pragma HLS UNROLL
            a_lanes[l] = get_lane_i8(wa, l);
            b_lanes[l] = get_lane_i8(wb, l);
        }

        epilogue_res_add_16(a_lanes, b_lanes, res_lut_banks, y_lanes);

        word128_t out_word = make_zero_word128();
        EADD_PACK:
        for (int l = 0; l < GEMM_IC_LANES; ++l) {
            #pragma HLS UNROLL
            set_lane_i8(out_word, l, y_lanes[l]);
        }
        out_buf[idx] = out_word;
    }
}

void spatial_ops_engine(
    const word128_t*    in_a,
    const word128_t*    in_b,
    word128_t*          out_buf,
    const word128_t*    weights_dw,
    const int32_t*      bias_folded,
    const uint16_t*     requant_m,
    const uint8_t*      requant_shift,
    const int8_t        silu_lut[EPI_SILU_LUT_SIZE],
    const int16_t       res_lut[EPI_RES_LUT_SIZE],
    const SpatialOpCfg& cfg
) {
    #pragma HLS INLINE off

    if (cfg.mode == SPATIAL_DWCONV3X3) {
        dwconv3x3(in_a, out_buf, weights_dw, bias_folded, requant_m, requant_shift, silu_lut, cfg);
    } else if (cfg.mode == SPATIAL_UPSAMPLE_2X) {
        upsample_nearest(in_a, out_buf, cfg.in_h, cfg.in_w, cfg.channels, 1);
    } else if (cfg.mode == SPATIAL_UPSAMPLE_4X) {
        upsample_nearest(in_a, out_buf, cfg.in_h, cfg.in_w, cfg.channels, 2);
    } else if (cfg.mode == SPATIAL_ELEM_ADD) {
        elem_add_rescaled(in_a, in_b, out_buf, res_lut, cfg.in_h, cfg.in_w, cfg.channels);
    }
}
