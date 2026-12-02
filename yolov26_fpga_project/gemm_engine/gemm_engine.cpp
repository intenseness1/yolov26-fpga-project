#include "gemm_engine.h"

// Loads a single oc_tile (16 output channels x all ic_blks, up to 8 KB) into
// `weight_buf[GEMM_OC_LANES][GEMM_MAX_IC_BLKS]`.
//
// Expects the caller's ping-pong buffer to be completely partitioned along
// GEMM_OC_LANES (16 parallel BRAM banks) so 2 oc_lanes can be written per cycle
// here and all 16 oc_lanes can be read simultaneously during MAC execution.
void load_weights_1x1(
    const word256_t*       weights_ddr,
    const word128_t*       attn_rhs_buf,
    word128_t              weight_buf[GEMM_OC_LANES][GEMM_MAX_IC_BLKS],
    uint16_t               oc_tile,
    const Conv1x1LayerCfg& cfg
) {
    #pragma HLS INLINE off

    const uint16_t ic_blks = (cfg.ic + GEMM_IC_LANES - 1) / GEMM_IC_LANES;

    if (cfg.mode == MODE_ATTN_QK || cfg.mode == MODE_ATTN_AV) {
        // On-chip URAM path: load K (32x100 = 3.2 KB) or V (100x64 = 6.4 KB)
        // Expected attn_rhs_buf layout: [oc][ic_blk] where each word128_t = 16 int8s.
        ATTN_OC_LOOP:
        for (uint8_t oc_lane = 0; oc_lane < GEMM_OC_LANES; ++oc_lane) {
            const uint16_t global_oc = static_cast<uint16_t>(oc_tile * GEMM_OC_LANES + oc_lane);
            const bool valid_oc = (global_oc < cfg.oc);
            const uint32_t row_base = static_cast<uint32_t>(global_oc) * ic_blks;

            ATTN_IC_LOOP:
            for (uint16_t ic_blk = 0; ic_blk < ic_blks; ++ic_blk) {
                #pragma HLS PIPELINE II=1
                #pragma HLS LOOP_TRIPCOUNT min=2 max=7
                weight_buf[oc_lane][ic_blk] = valid_oc ? attn_rhs_buf[row_base + ic_blk]
                                                       : make_zero_word128();
            }
        }
    } else {
        // DDR4 256-bit AXI burst path (MODE_CONV1X1 & MODE_DECONV2X2):
        // Packed order: [oc_tile][ic_blk][oc_lane = 0..15][ic_lane = 0..15]
        // Each 16x16 block = 256 bytes = 8 consecutive 256-bit beats.
        // Beat `pair` (0..7) holds oc_lane = 2*pair (lo128) and 2*pair+1 (hi128).
        const uint32_t tile_base = cfg.weight_offset_256
                                 + static_cast<uint32_t>(oc_tile) * ic_blks * GEMM_BEATS_PER_BLK;

        DDR_IC_LOOP:
        for (uint16_t ic_blk = 0; ic_blk < ic_blks; ++ic_blk) {
            #pragma HLS LOOP_TRIPCOUNT min=1 max=32
            const uint32_t blk_base = tile_base + static_cast<uint32_t>(ic_blk) * GEMM_BEATS_PER_BLK;

            DDR_PAIR_LOOP:
            for (uint8_t pair = 0; pair < GEMM_BEATS_PER_BLK; ++pair) {
                #pragma HLS PIPELINE II=1
                const word256_t beat = weights_ddr[blk_base + pair];
                weight_buf[pair * 2][ic_blk]     = get_lo128(beat);
                weight_buf[pair * 2 + 1][ic_blk] = get_hi128(beat);
            }
        }
    }
}

// Computes the 16-wide dot product between one 128-bit activation word and one
// 128-bit weight word using a balanced binary adder tree (16 -> 8 -> 4 -> 2 -> 1).
static acc32_t mac16_pe(
    const word128_t& act_word,
    const word128_t& w_word,
    bool             is_unsigned_act
) {
    #pragma HLS INLINE

    int32_t prod[GEMM_IC_LANES];
    #pragma HLS ARRAY_PARTITION variable=prod complete

    MAC_IC_UNROLL:
    for (int ic = 0; ic < GEMM_IC_LANES; ++ic) {
        #pragma HLS UNROLL
        const int9_t a = unpack_act_i9(act_word, ic, is_unsigned_act);
        const int8_t w = get_lane_i8(w_word, ic);
        prod[ic] = static_cast<int32_t>(a * w);
    }

    // Explicit balanced binary reduction tree for shallow critical path at 250 MHz
    int32_t s1[8];
    #pragma HLS ARRAY_PARTITION variable=s1 complete
    for (int i = 0; i < 8; ++i) {
        #pragma HLS UNROLL
        s1[i] = prod[2 * i] + prod[2 * i + 1];
    }

    int32_t s2[4];
    #pragma HLS ARRAY_PARTITION variable=s2 complete
    for (int i = 0; i < 4; ++i) {
        #pragma HLS UNROLL
        s2[i] = s1[2 * i] + s1[2 * i + 1];
    }

    const int32_t s3_0 = s2[0] + s2[1];
    const int32_t s3_1 = s2[2] + s2[3];
    return static_cast<acc32_t>(s3_0 + s3_1);
}

// Loads 16 channels of per-channel epilogue parameters into partitioned
// register arrays once per oc_tile, zero-padding lanes >= cfg.oc.
static void load_epilogue_params_tile(
    const int32_t*         bias_folded,
    const uint16_t*        requant_m,
    const uint8_t*         requant_shift,
    int32_t                bias_tile[EPI_OC_LANES],
    uint16_t               m_tile[EPI_OC_LANES],
    uint8_t                shift_tile[EPI_OC_LANES],
    uint16_t               oc_tile,
    const Conv1x1LayerCfg& cfg
) {
    #pragma HLS INLINE

    LOAD_EPI_PARAMS:
    for (int oc = 0; oc < EPI_OC_LANES; ++oc) {
        #pragma HLS PIPELINE II=1
        const uint16_t global_oc = static_cast<uint16_t>(oc_tile * EPI_OC_LANES + oc);
        if (global_oc < cfg.oc && cfg.epi_mode != EPI_RAW_INT32) {
            const uint32_t idx = cfg.param_offset + global_oc;
            bias_tile[oc]  = bias_folded[idx];
            m_tile[oc]     = requant_m[idx];
            shift_tile[oc] = requant_shift[idx];
        } else {
            bias_tile[oc]  = 0;
            m_tile[oc]     = 0;
            shift_tile[oc] = 0;
        }
    }
}

// Packet streamed from mac_core_1x1 to epilogue_writer_1x1 once per finished pixel
struct MacPixelPacket {
    uint32_t out_tile_idx;
    int32_t  acc[EPI_OC_LANES];
};

// Applies bias, fixed-point requantization, and non-raw epilogue modes
// (EPI_HEAD_FX16, EPI_SILU_INT8, EPI_LINEAR_INT8 + optional residual add),
// writing at most 2 words per cycle to match dual-port out_buf at II=1.
static void epilogue_store_nonraw_pixel(
    const int32_t          acc_in[EPI_OC_LANES],
    const int32_t          bias_tile[EPI_OC_LANES],
    const uint16_t         m_tile[EPI_OC_LANES],
    const uint8_t          shift_tile[EPI_OC_LANES],
    const int8_t           silu_lut_banks[EPI_LUT_BANKS][EPI_SILU_LUT_SIZE],
    const int16_t          res_lut_banks[EPI_LUT_BANKS][EPI_RES_LUT_SIZE],
    const word128_t*       res_buf,
    word128_t*             out_buf,
    uint32_t               out_tile_idx,
    const Conv1x1LayerCfg& cfg
) {
    #pragma HLS INLINE

    int32_t biased[EPI_OC_LANES];
    int32_t shifted[EPI_OC_LANES];
    #pragma HLS ARRAY_PARTITION variable=biased complete
    #pragma HLS ARRAY_PARTITION variable=shifted complete

    epilogue_add_bias_16(acc_in, bias_tile, biased);
    epilogue_requant_16(biased, m_tile, shift_tile, shifted);

    if (cfg.epi_mode == EPI_HEAD_FX16) {
        int16_t fx16_out[EPI_OC_LANES];
        #pragma HLS ARRAY_PARTITION variable=fx16_out complete
        epilogue_head_fx16_16(shifted, fx16_out);

        PACK_HEAD_FX16:
        for (int b = 0; b < 2; ++b) {
            #pragma HLS UNROLL
            word128_t w = make_zero_word128();
            for (int lane = 0; lane < 8; ++lane) {
                #pragma HLS UNROLL
                set_lane_i16(w, lane, fx16_out[b * 8 + lane]);
            }
            out_buf[out_tile_idx * 2 + b] = w;
        }
        return;
    }

    int8_t y_act[EPI_OC_LANES];
    int8_t y_final[EPI_OC_LANES];
    #pragma HLS ARRAY_PARTITION variable=y_act complete
    #pragma HLS ARRAY_PARTITION variable=y_final complete

    if (cfg.epi_mode == EPI_SILU_INT8) {
        epilogue_silu_i8_16(shifted, silu_lut_banks, y_act);
    } else {
        epilogue_linear_i8_16(shifted, cfg.out_zp, y_act);
    }

    if (cfg.use_res_add) {
        const word128_t res_word = res_buf[out_tile_idx];
        int8_t res_i8[EPI_OC_LANES];
        #pragma HLS ARRAY_PARTITION variable=res_i8 complete
        UNPACK_RES_I8:
        for (int oc = 0; oc < EPI_OC_LANES; ++oc) {
            #pragma HLS UNROLL
            res_i8[oc] = get_lane_i8(res_word, oc);
        }
        epilogue_res_add_16(y_act, res_i8, res_lut_banks, y_final);
    } else {
        COPY_Y_FINAL:
        for (int oc = 0; oc < EPI_OC_LANES; ++oc) {
            #pragma HLS UNROLL
            y_final[oc] = y_act[oc];
        }
    }

    word128_t out_word = make_zero_word128();
    PACK_OUT_I8:
    for (int oc = 0; oc < EPI_OC_LANES; ++oc) {
        #pragma HLS UNROLL
        set_lane_i8(out_word, oc, y_final[oc]);
    }
    out_buf[out_tile_idx] = out_word;
}

// Producer: runs the 16x16 MAC array at II=1 and pushes each completed
// 16-channel pixel packet into `pixel_stream` without touching `out_buf`.
static void mac_core_1x1(
    const word128_t*             in_buf,
    const word128_t              weight_buf[GEMM_OC_LANES][GEMM_MAX_IC_BLKS],
    hls::stream<MacPixelPacket>& pixel_stream,
    uint16_t                     oc_tile,
    bool                         do_compute,
    const Conv1x1LayerCfg&       cfg
) {
    #pragma HLS INLINE off

    if (!do_compute) {
        return;
    }

    const uint16_t ic_blks     = (cfg.ic + GEMM_IC_LANES - 1) / GEMM_IC_LANES;
    const uint16_t oc_tiles    = (cfg.oc + GEMM_OC_LANES - 1) / GEMM_OC_LANES;
    const uint32_t num_pixels  = static_cast<uint32_t>(cfg.in_h) * cfg.in_w;
    const uint32_t total_steps = num_pixels * ic_blks;
    const uint32_t flush_steps = GEMM_SHIFT_STAGES - 1;

    const uint32_t dy = (cfg.deconv_phase >> 1) & 1u;
    const uint32_t dx = cfg.deconv_phase & 1u;
    const uint32_t deconv_out_w = static_cast<uint32_t>(cfg.in_w) << 1;

    word128_t act_pipe[GEMM_SHIFT_STAGES];
    uint16_t  ic_blk_pipe[GEMM_SHIFT_STAGES];
    uint32_t  out_p_pipe[GEMM_SHIFT_STAGES];
    bool      valid_pipe[GEMM_SHIFT_STAGES];
    bool      first_pipe[GEMM_SHIFT_STAGES];
    bool      last_pipe[GEMM_SHIFT_STAGES];
    #pragma HLS ARRAY_PARTITION variable=act_pipe complete
    #pragma HLS ARRAY_PARTITION variable=ic_blk_pipe complete
    #pragma HLS ARRAY_PARTITION variable=out_p_pipe complete
    #pragma HLS ARRAY_PARTITION variable=valid_pipe complete
    #pragma HLS ARRAY_PARTITION variable=first_pipe complete
    #pragma HLS ARRAY_PARTITION variable=last_pipe complete

    acc32_t acc[GEMM_OC_LANES];
    #pragma HLS ARRAY_PARTITION variable=acc complete

    acc32_t deskew[GEMM_SHIFT_STAGES][GEMM_SHIFT_STAGES][GEMM_PE_PER_STAGE];
    #pragma HLS ARRAY_PARTITION variable=deskew complete dim=0

    FUSED_INIT_PIPE:
    for (int s = 0; s < GEMM_SHIFT_STAGES; ++s) {
        #pragma HLS UNROLL
        act_pipe[s]    = make_zero_word128();
        ic_blk_pipe[s] = 0;
        out_p_pipe[s]  = 0;
        valid_pipe[s]  = false;
        first_pipe[s]  = false;
        last_pipe[s]   = false;
    }

    FUSED_INIT_ACC:
    for (int oc = 0; oc < GEMM_OC_LANES; ++oc) {
        #pragma HLS UNROLL
        acc[oc] = 0;
    }

    uint16_t cur_y      = 0;
    uint16_t cur_x      = 0;
    uint16_t cur_ic_blk = 0;
    uint32_t cur_in_p   = 0;

    FUSED_MAIN_LOOP:
    for (uint32_t step = 0; step < total_steps + flush_steps; ++step) {
        #pragma HLS PIPELINE II=1
        #pragma HLS LOOP_TRIPCOUNT min=100 max=204800

        FUSED_SHIFT_PIPE:
        for (int s = GEMM_SHIFT_STAGES - 1; s > 0; --s) {
            #pragma HLS UNROLL
            act_pipe[s]    = act_pipe[s - 1];
            ic_blk_pipe[s] = ic_blk_pipe[s - 1];
            out_p_pipe[s]  = out_p_pipe[s - 1];
            valid_pipe[s]  = valid_pipe[s - 1];
            first_pipe[s]  = first_pipe[s - 1];
            last_pipe[s]   = last_pipe[s - 1];
        }

        FUSED_SHIFT_DESKEW:
        for (int s = 0; s < GEMM_SHIFT_STAGES - 1; ++s) {
            #pragma HLS UNROLL
            for (int d = GEMM_SHIFT_STAGES - 1 - s; d > 0; --d) {
                #pragma HLS UNROLL
                for (int k = 0; k < GEMM_PE_PER_STAGE; ++k) {
                    #pragma HLS UNROLL
                    deskew[s][d][k] = deskew[s][d - 1][k];
                }
            }
        }

        if (step < total_steps) {
            act_pipe[0]    = in_buf[cur_in_p * ic_blks + cur_ic_blk];
            ic_blk_pipe[0] = cur_ic_blk;
            valid_pipe[0]  = true;
            first_pipe[0]  = (cur_ic_blk == 0);
            last_pipe[0]   = (cur_ic_blk + 1 == ic_blks);

            if (cfg.mode == MODE_DECONV2X2) {
                const uint32_t out_y = (static_cast<uint32_t>(cur_y) << 1) | dy;
                const uint32_t out_x = (static_cast<uint32_t>(cur_x) << 1) | dx;
                out_p_pipe[0] = out_y * deconv_out_w + out_x;
            } else {
                out_p_pipe[0] = cur_in_p;
            }

            if (cur_ic_blk + 1 == ic_blks) {
                cur_ic_blk = 0;
                ++cur_in_p;
                if (cur_x + 1 == cfg.in_w) {
                    cur_x = 0;
                    ++cur_y;
                } else {
                    ++cur_x;
                }
            } else {
                ++cur_ic_blk;
            }
        } else {
            act_pipe[0]    = make_zero_word128();
            ic_blk_pipe[0] = 0;
            out_p_pipe[0]  = 0;
            valid_pipe[0]  = false;
            first_pipe[0]  = false;
            last_pipe[0]   = false;
        }

        FUSED_PE_LOOP:
        for (int s = 0; s < GEMM_SHIFT_STAGES; ++s) {
            #pragma HLS UNROLL
            for (int k = 0; k < GEMM_PE_PER_STAGE; ++k) {
                #pragma HLS UNROLL
                const int oc = s * GEMM_PE_PER_STAGE + k;
                if (valid_pipe[s]) {
                    const acc32_t dot = mac16_pe(
                        act_pipe[s],
                        weight_buf[oc][ic_blk_pipe[s]],
                        cfg.is_unsigned_act
                    );
                    const acc32_t next_acc = first_pipe[s] ? dot : static_cast<acc32_t>(acc[oc] + dot);
                    acc[oc] = next_acc;
                    if (last_pipe[s]) {
                        deskew[s][0][k] = next_acc;
                    }
                }
            }
        }

        if (valid_pipe[GEMM_SHIFT_STAGES - 1] && last_pipe[GEMM_SHIFT_STAGES - 1]) {
            MacPixelPacket pkt;
            #pragma HLS ARRAY_PARTITION variable=pkt.acc complete
            pkt.out_tile_idx = out_p_pipe[GEMM_SHIFT_STAGES - 1] * oc_tiles + oc_tile;

            FUSED_COLLECT:
            for (int s = 0; s < GEMM_SHIFT_STAGES; ++s) {
                #pragma HLS UNROLL
                const int delay = (GEMM_SHIFT_STAGES - 1) - s;
                for (int k = 0; k < GEMM_PE_PER_STAGE; ++k) {
                    #pragma HLS UNROLL
                    pkt.acc[s * GEMM_PE_PER_STAGE + k] = static_cast<int32_t>(deskew[s][delay][k]);
                }
            }
            pixel_stream.write(pkt);
        }
    }
}

// Consumer: pops completed pixel packets, runs the epilogue, and writes to
// dual-port out_buf (1-2 writes/cycle at II=1; raw int32 drains over 2 cycles).
static void epilogue_writer_1x1(
    hls::stream<MacPixelPacket>& pixel_stream,
    const word128_t*             res_buf,
    word128_t*                   out_buf,
    const int32_t*               bias_folded,
    const uint16_t*              requant_m,
    const uint8_t*               requant_shift,
    const int8_t                 silu_lut_banks[EPI_LUT_BANKS][EPI_SILU_LUT_SIZE],
    const int16_t                res_lut_banks[EPI_LUT_BANKS][EPI_RES_LUT_SIZE],
    uint16_t                     oc_tile,
    bool                         do_compute,
    const Conv1x1LayerCfg&       cfg
) {
    #pragma HLS INLINE off

    if (!do_compute) {
        return;
    }

    int32_t  bias_tile[EPI_OC_LANES];
    uint16_t m_tile[EPI_OC_LANES];
    uint8_t  shift_tile[EPI_OC_LANES];
    #pragma HLS ARRAY_PARTITION variable=bias_tile complete
    #pragma HLS ARRAY_PARTITION variable=m_tile complete
    #pragma HLS ARRAY_PARTITION variable=shift_tile complete

    load_epilogue_params_tile(
        bias_folded, requant_m, requant_shift,
        bias_tile, m_tile, shift_tile,
        oc_tile, cfg
    );

    const uint32_t num_pixels = static_cast<uint32_t>(cfg.in_h) * cfg.in_w;

    if (cfg.epi_mode == EPI_RAW_INT32) {
        EPI_RAW_PIXEL_LOOP:
        for (uint32_t p = 0; p < num_pixels; ++p) {
            #pragma HLS LOOP_TRIPCOUNT min=100 max=100
            const MacPixelPacket pkt = pixel_stream.read();
            int32_t raw_out[EPI_OC_LANES];
            #pragma HLS ARRAY_PARTITION variable=raw_out complete
            epilogue_raw_i32_16(pkt.acc, raw_out);

            // 2 words/cycle x 2 cycles = 4 words, matching 2-port out_buf at II=1
            EPI_RAW_WRITE_HALF:
            for (int half = 0; half < 2; ++half) {
                #pragma HLS PIPELINE II=1
                word128_t w0 = make_zero_word128();
                word128_t w1 = make_zero_word128();
                for (int lane = 0; lane < 4; ++lane) {
                    #pragma HLS UNROLL
                    set_lane_i32(w0, lane, raw_out[(half * 2) * 4 + lane]);
                    set_lane_i32(w1, lane, raw_out[(half * 2 + 1) * 4 + lane]);
                }
                out_buf[pkt.out_tile_idx * 4 + half * 2]     = w0;
                out_buf[pkt.out_tile_idx * 4 + half * 2 + 1] = w1;
            }
        }
    } else {
        EPI_PIXEL_LOOP:
        for (uint32_t p = 0; p < num_pixels; ++p) {
            #pragma HLS PIPELINE II=1
            #pragma HLS LOOP_TRIPCOUNT min=100 max=6400
            const MacPixelPacket pkt = pixel_stream.read();
            epilogue_store_nonraw_pixel(
                pkt.acc, bias_tile, m_tile, shift_tile,
                silu_lut_banks, res_lut_banks,
                res_buf, out_buf, pkt.out_tile_idx, cfg
            );
        }
    }
}

// Guarded weight loader for canonical DATAFLOW inside conv1x1_pingpong_step
static void load_weights_1x1_step(
    const word256_t*       weights_ddr,
    const word128_t*       attn_rhs_buf,
    word128_t              weight_buf[GEMM_OC_LANES][GEMM_MAX_IC_BLKS],
    uint16_t               oc_tile,
    bool                   do_load,
    const Conv1x1LayerCfg& cfg
) {
    #pragma HLS INLINE off

    if (!do_load) {
        return;
    }
    load_weights_1x1(weights_ddr, attn_rhs_buf, weight_buf, oc_tile, cfg);
}

// Concurrent ping-pong step: runs mac_core_1x1 -> pixel_stream -> epilogue_writer_1x1
// in parallel with load_weights_1x1_step in a single flat DATAFLOW region.
static void conv1x1_pingpong_step(
    const word128_t*       in_buf,
    const word128_t*       res_buf,
    const word128_t*       attn_rhs_buf,
    const word256_t*       weights_ddr,
    const word128_t        compute_buf[GEMM_OC_LANES][GEMM_MAX_IC_BLKS],
    word128_t              load_buf[GEMM_OC_LANES][GEMM_MAX_IC_BLKS],
    word128_t*             out_buf,
    const int32_t*         bias_folded,
    const uint16_t*        requant_m,
    const uint8_t*         requant_shift,
    const int8_t           silu_lut_banks[EPI_LUT_BANKS][EPI_SILU_LUT_SIZE],
    const int16_t          res_lut_banks[EPI_LUT_BANKS][EPI_RES_LUT_SIZE],
    uint16_t               compute_tile,
    uint16_t               load_tile,
    bool                   do_compute,
    bool                   do_load,
    const Conv1x1LayerCfg& cfg
) {
    #pragma HLS INLINE off
    #pragma HLS DATAFLOW

    hls::stream<MacPixelPacket> pixel_stream;
    #pragma HLS STREAM variable=pixel_stream depth=4

    mac_core_1x1(in_buf, compute_buf, pixel_stream, compute_tile, do_compute, cfg);
    epilogue_writer_1x1(
        pixel_stream, res_buf, out_buf,
        bias_folded, requant_m, requant_shift,
        silu_lut_banks, res_lut_banks,
        compute_tile, do_compute, cfg
    );
    load_weights_1x1_step(weights_ddr, attn_rhs_buf, load_buf, load_tile, do_load, cfg);
}

void conv1x1_gemm_engine(
    const word128_t*       in_buf,
    const word128_t*       res_buf,
    const word128_t*       attn_rhs_buf,
    word128_t*             out_buf,
    const word256_t*       weights_ddr,
    const int32_t*         bias_folded,
    const uint16_t*        requant_m,
    const uint8_t*         requant_shift,
    const int8_t           silu_lut[EPI_SILU_LUT_SIZE],
    const int16_t          res_lut[EPI_RES_LUT_SIZE],
    const Conv1x1LayerCfg& cfg
) {
    #pragma HLS INLINE off

    const uint16_t oc_tiles = (cfg.oc + GEMM_OC_LANES - 1) / GEMM_OC_LANES;
    if (oc_tiles == 0) {
        return;
    }

    int8_t  silu_lut_banks[EPI_LUT_BANKS][EPI_SILU_LUT_SIZE];
    int16_t res_lut_banks[EPI_LUT_BANKS][EPI_RES_LUT_SIZE];
    #pragma HLS ARRAY_PARTITION variable=silu_lut_banks complete dim=1
    #pragma HLS ARRAY_PARTITION variable=res_lut_banks complete dim=1

    if (cfg.epi_mode == EPI_SILU_INT8) {
        epilogue_load_silu_lut(silu_lut, silu_lut_banks);
    }
    if (cfg.use_res_add && (cfg.epi_mode == EPI_LINEAR_INT8 || cfg.epi_mode == EPI_SILU_INT8)) {
        epilogue_load_res_lut(res_lut, res_lut_banks);
    }

    // Bind tiny 32-deep x 128-bit weight banks to LUTRAM to save 128 BRAM_18Ks
    word128_t weight_buf0[GEMM_OC_LANES][GEMM_MAX_IC_BLKS];
    word128_t weight_buf1[GEMM_OC_LANES][GEMM_MAX_IC_BLKS];
    #pragma HLS ARRAY_PARTITION variable=weight_buf0 complete dim=1
    #pragma HLS ARRAY_PARTITION variable=weight_buf1 complete dim=1
    #pragma HLS BIND_STORAGE variable=weight_buf0 type=ram_s2p impl=lutram
    #pragma HLS BIND_STORAGE variable=weight_buf1 type=ram_s2p impl=lutram

    // Unified prologue + steady-state + epilogue ping-pong loop:
    //   ot == 0        : prefetch tile 0 into weight_buf0
    //   1..oc_tiles-1  : compute tile (ot - 1) while prefetching tile ot
    //   ot == oc_tiles : compute final tile (oc_tiles - 1)
    ENGINE_OC_TILE_LOOP:
    for (uint16_t ot = 0; ot <= oc_tiles; ++ot) {
        #pragma HLS LOOP_TRIPCOUNT min=2 max=17
        const bool do_compute = (ot > 0);
        const bool do_load    = (ot < oc_tiles);
        const uint16_t compute_tile = do_compute ? static_cast<uint16_t>(ot - 1) : static_cast<uint16_t>(0);

        if (ot & 1u) {
            conv1x1_pingpong_step(
                in_buf, res_buf, attn_rhs_buf, weights_ddr,
                weight_buf0, weight_buf1, out_buf,
                bias_folded, requant_m, requant_shift,
                silu_lut_banks, res_lut_banks,
                compute_tile, ot, do_compute, do_load, cfg
            );
        } else {
            conv1x1_pingpong_step(
                in_buf, res_buf, attn_rhs_buf, weights_ddr,
                weight_buf1, weight_buf0, out_buf,
                bias_folded, requant_m, requant_shift,
                silu_lut_banks, res_lut_banks,
                compute_tile, ot, do_compute, do_load, cfg
            );
        }
    }
}
