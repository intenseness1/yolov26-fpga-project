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

    // Flattened 13-step II=1 pipeline per 16-ch word (steps 0..8 = 3x3 MAC, 9..12 = 4-lane epilogue).
    // Eliminates the ~20-cycle per-word pipeline flush (33.5 -> 13 cycles/word, 0 extra BRAM/DSP).
    static const int8_t DY_LUT[9] = {-1, -1, -1, 0, 0, 0, 1, 1, 1};
    static const int8_t DX_LUT[9] = {-1, 0, 1, -1, 0, 1, -1, 0, 1};
    #pragma HLS ARRAY_PARTITION variable=DY_LUT complete
    #pragma HLS ARRAY_PARTITION variable=DX_LUT complete

    int32_t acc[GEMM_IC_LANES];
    int8_t  y_out[GEMM_IC_LANES];
    #pragma HLS ARRAY_PARTITION variable=acc complete dim=1
    #pragma HLS ARRAY_PARTITION variable=y_out complete dim=1

    uint16_t h = 0, w = 0, cb = 0;
    uint8_t  step = 0;
    uint32_t out_idx = 0;
    const uint32_t total_steps = static_cast<uint32_t>(H) * W * c_blks * 13u;

    DW_FLAT:
    for (uint32_t it = 0; it < total_steps; ++it) {
        #pragma HLS LOOP_TRIPCOUNT min=5200 max=104000
        #pragma HLS PIPELINE II=1

        if (step < 9u) {
            const int iy = static_cast<int>(h) + static_cast<int>(DY_LUT[step]);
            const int ix = static_cast<int>(w) + static_cast<int>(DX_LUT[step]);
            const bool inside = (iy >= 0) && (iy < static_cast<int>(H)) &&
                                (ix >= 0) && (ix < static_cast<int>(W));
            const uint32_t in_idx = inside
                ? (static_cast<uint32_t>(iy * W + ix) * c_blks + cb)
                : 0u;
            const word128_t act_word = inside ? in_buf[in_idx] : zp_word;
            const word128_t w_word   = local_w[cb][step];

            DW_MAC_16:
            for (int l = 0; l < GEMM_IC_LANES; ++l) {
                #pragma HLS UNROLL
                const int32_t prod = static_cast<int32_t>(get_lane_i8(act_word, l)) *
                                     static_cast<int32_t>(get_lane_i8(w_word, l));
                acc[l] = (step == 0u) ? prod : (acc[l] + prod);
            }
        } else {
            const uint8_t  grp     = static_cast<uint8_t>((step - 9u) << 2);
            const uint16_t ch_base = static_cast<uint16_t>(cb * GEMM_IC_LANES);
            DW_EPI_4:
            for (int k = 0; k < 4; ++k) {
                #pragma HLS UNROLL
                const uint8_t  l = static_cast<uint8_t>(grp + k);
                const uint16_t c = static_cast<uint16_t>(ch_base + l);
                const int32_t biased  = epilogue_add_bias_lane(acc[l], local_bias[c]);
                const int32_t shifted = epilogue_requant_lane(biased, local_m[c], local_sh[c]);
                if (cfg.epi_mode == EPI_SILU_INT8) {
                    y_out[l] = epilogue_silu_i8_lane(shifted, local_silu_lut[k >> 1]);
                } else {
                    y_out[l] = epilogue_linear_i8_lane(shifted, cfg.out_zp);
                }
            }
            if (step == 12u) {
                word128_t out_word = make_zero_word128();
                DW_PACK_16:
                for (int l = 0; l < GEMM_IC_LANES; ++l) {
                    #pragma HLS UNROLL
                    set_lane_i8(out_word, l, y_out[l]);
                }
                out_buf[out_idx] = out_word;
            }
        }

        if (step == 12u) {
            step = 0u;
            ++out_idx;
            if (cb + 1u == c_blks) {
                cb = 0u;
                if (w + 1u == W) {
                    w = 0u;
                    ++h;
                } else {
                    ++w;
                }
            } else {
                ++cb;
            }
        } else {
            ++step;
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
