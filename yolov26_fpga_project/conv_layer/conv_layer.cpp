#include "../gemm_engine/gemm_engine.h"  // word types, lane helpers, epilogue

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

// Narrow MAC datapath types; plain int32 on the host (as int48_t in epilogue_int8.h).
#ifdef __SYNTHESIS__
typedef ap_int<16> prod_t;  // int8 x int8
typedef ap_int<20> mac_t;   // 16 products, up to 2^18
typedef ap_int<27> acc_t;   // 256 ic x 9 taps x 2^14 < 2^26
#else
typedef int32_t prod_t;
typedef int32_t mac_t;
typedef int32_t acc_t;
#endif

// Fixed hardware shape. Channel counts, stride, and image sizes come from Conv3x3Cfg.
constexpr uint8_t KERNEL      = 3;
constexpr uint8_t MAX_STRIDE  = 2;
constexpr uint8_t TILE_FACTOR = 4;
constexpr uint8_t KERNEL_TAPS = KERNEL * KERNEL;                         // 9

constexpr uint16_t CONV_MAX_CH      = 256;                               // max input / output channels
constexpr uint8_t  CONV_MAX_IC_BLKS = CONV_MAX_CH / GEMM_IC_LANES;       // 16

// On-chip buffers are [word][lane], partitioned on the lane dimension.
constexpr uint8_t  TILE_PIXELS  = TILE_FACTOR * TILE_FACTOR;              // 16
constexpr uint16_t WEIGHT_WORDS = KERNEL_TAPS * CONV_MAX_IC_BLKS;         // 144

// Input window of one output tile: up to WIN_DIM x WIN_DIM pixels, CONV_MAX_IC_BLKS words each.
constexpr uint8_t WIN_DIM    = MAX_STRIDE * (TILE_FACTOR - 1) + KERNEL;   // 9
constexpr uint8_t WIN_PIXELS = WIN_DIM * WIN_DIM;                         // 81

// The epilogue is folded: EPI_PAR channels per cycle, 128 cycles per tile.
constexpr uint8_t EPI_PAR   = 2;
constexpr uint8_t EPI_BEATS = EPI_OC_LANES / EPI_PAR;                     // 8

// static_assert(GEMM_OC_LANES == EPI_OC_LANES, "MAC and epilogue lane counts must match");

// ============================================================================
// Design Under Test: Conv3x3 -> Bias -> Requant -> SiLU (INT8)
// ============================================================================

// Reads the weights of one 16-channel output tile into on-chip
// `weight_buf[tap*ic_blks + ic_blk][oc_lane]`, two output lanes per beat.
void conv3x3_load_weights(
    const word256_t*  weights,
    word128_t         weight_buf[WEIGHT_WORDS][GEMM_OC_LANES],
    uint32_t          oc_tile,
    const Conv3x3Cfg& cfg
) {
#pragma HLS INLINE off

    const uint32_t ic_blks    = (cfg.ic + GEMM_IC_LANES - 1) / GEMM_IC_LANES;
    const uint32_t tile_words = KERNEL_TAPS * ic_blks;
    const uint32_t tile_base  = oc_tile * tile_words * GEMM_BEATS_PER_BLK;

    for (uint32_t word = 0; word < tile_words; ++word) {
        for (uint8_t pair = 0; pair < GEMM_BEATS_PER_BLK; ++pair) {
#pragma HLS PIPELINE II=1
            const word256_t beat = weights[tile_base + word * GEMM_BEATS_PER_BLK + pair];
            weight_buf[word][pair * 2]     = get_lo128(beat);
            weight_buf[word][pair * 2 + 1] = get_hi128(beat);
        }
    }
}

// Loads the 16 per-channel epilogue parameters of one output tile, zero-padding
// lanes >= cfg.oc (as load_epilogue_params_tile does in gemm_engine.cpp).
void conv3x3_load_params(
    const int32_t*    bias_folded,
    const uint16_t*   requant_m,
    const uint8_t*    requant_shift,
    int32_t           bias_tile[EPI_OC_LANES],
    uint16_t          m_tile[EPI_OC_LANES],
    uint8_t           shift_tile[EPI_OC_LANES],
    uint32_t          oc_tile,
    const Conv3x3Cfg& cfg
) {
#pragma HLS INLINE

    for (uint8_t lane = 0; lane < EPI_OC_LANES; ++lane) {
#pragma HLS PIPELINE II=1
        const uint32_t global_oc = oc_tile * EPI_OC_LANES + lane;
        const bool     valid     = (global_oc < cfg.oc);
        bias_tile[lane]  = valid ? bias_folded[global_oc] : 0;
        m_tile[lane]     = valid ? requant_m[global_oc] : static_cast<uint16_t>(0);
        shift_tile[lane] = valid ? requant_shift[global_oc] : static_cast<uint8_t>(0);
    }
}

// 16-wide dual-pixel dot product using UltraScale+ DSP48E2 double-MAC packing:
// packs two signed int8 activations (a0, a1) into a single 27-bit pre-adder operand
// `(a1 << 18) + a0` multiplied by one shared int8 weight `w` -> 2 INT8 MACs per DSP!
// Exhaustively verified bit-exact across all 256^3 = 16,777,216 (a0, a1, w) triples.
void conv_mac16_x2(
    const word128_t& in_word0,
    const word128_t& in_word1,
    const word128_t& w_word,
    mac_t&           sum0,
    mac_t&           sum1
) {
#pragma HLS INLINE
    mac_t s0 = 0;
    mac_t s1 = 0;
    for (uint8_t lane = 0; lane < GEMM_IC_LANES; ++lane) {
#pragma HLS UNROLL
        const int8_t a0 = get_lane_i8(in_word0, lane);
        const int8_t a1 = get_lane_i8(in_word1, lane);
        const int8_t w  = get_lane_i8(w_word, lane);
#ifdef __SYNTHESIS__
        const ap_int<27> packed_a = (static_cast<ap_int<27>>(a1) << 18) + static_cast<ap_int<27>>(a0);
        const ap_int<35> prod     = packed_a * static_cast<ap_int<8>>(w);
#pragma HLS BIND_OP variable=prod op=mul impl=dsp
        const prod_t p0 = prod.range(15, 0);
        const ap_int<35> p1_corr = prod + (prod[15] ? (static_cast<ap_int<35>>(1) << 18) : static_cast<ap_int<35>>(0));
        const prod_t p1 = p1_corr.range(33, 18);
#else
        const prod_t p0 = static_cast<prod_t>(a0) * static_cast<prod_t>(w);
        const prod_t p1 = static_cast<prod_t>(a1) * static_cast<prod_t>(w);
#endif
        s0 += p0;
        s1 += p1;
    }
    sum0 = s0;
    sum1 = s1;
}

static constexpr uint32_t STRIP_ROW_WORDS = 320u;
static constexpr uint32_t STRIP_WORDS     = WIN_DIM * STRIP_ROW_WORDS; // 9 * 320 = 2880 words (2 URAMs)

// Burst-loads `win_dim` contiguous input rows for a tile row into on-chip `strip_buf`.
// Eliminates per-tile random DDR4 reads on L0 (320x320x3): 40 tile rows -> ~360 320-word AXI bursts
// instead of 129,600 single-word DDR4 reads.
void conv3x3_load_strip(
    const word128_t*  input,
    word128_t         strip_buf[STRIP_WORDS],
    uint16_t          row,
    const Conv3x3Cfg& cfg
) {
#pragma HLS INLINE off
    const uint32_t ic_blks   = (cfg.ic + GEMM_IC_LANES - 1u) / GEMM_IC_LANES;
    const uint32_t row_words = static_cast<uint32_t>(cfg.in_dim) * ic_blks;
    const uint8_t  win_dim   = cfg.stride * (TILE_FACTOR - 1) + KERNEL;

    STRIP_WY:
    for (uint8_t wy = 0; wy < win_dim; ++wy) {
#pragma HLS LOOP_TRIPCOUNT min=6 max=9
        const int iy = static_cast<int>(cfg.stride * row) + static_cast<int>(wy) - 1;
        if (iy >= 0 && iy < static_cast<int>(cfg.in_dim)) {
            const uint32_t ddr_base = static_cast<uint32_t>(iy) * row_words;
            const uint32_t dst_base = static_cast<uint32_t>(wy) * STRIP_ROW_WORDS;
            STRIP_BURST:
            for (uint32_t x = 0; x < row_words; ++x) {
#pragma HLS LOOP_TRIPCOUNT min=64 max=320
#pragma HLS PIPELINE II=1
                strip_buf[dst_base + x] = input[ddr_base + x];
            }
        }
    }
}

// Copies the input window of the output tile at (row, col) into on-chip
// `in_win[wy*WIN_DIM + wx][ic_blk]`, so each input word is read once per tile.
// Guarded by `do_load` so it runs concurrently with MAC in `conv3x3_pingpong_step`.
void conv3x3_load_window(
    const word128_t*  input,
    const word128_t*  uram_input,
    const word128_t   strip_buf[STRIP_WORDS],
    word128_t         in_win[WIN_PIXELS][CONV_MAX_IC_BLKS],
    uint16_t          row,
    uint16_t          col,
    bool              do_load,
    bool              use_strip,
    const Conv3x3Cfg& cfg
) {
#pragma HLS INLINE off

    if (!do_load) {
        return;
    }

    const uint8_t ic_blks = (cfg.ic + GEMM_IC_LANES - 1) / GEMM_IC_LANES;
    const uint8_t win_dim = cfg.stride * (TILE_FACTOR - 1) + KERNEL;

    word128_t zp_word = make_zero_word128();
    for (uint8_t l = 0; l < GEMM_IC_LANES; ++l) {
#pragma HLS UNROLL
        set_lane_i8(zp_word, l, cfg.in_zp);
    }

    if (cfg.use_uram_in) {
        for (uint8_t wy = 0; wy < win_dim; ++wy) {
#pragma HLS LOOP_TRIPCOUNT min=6 max=9
            for (uint8_t wx = 0; wx < win_dim; ++wx) {
#pragma HLS LOOP_TRIPCOUNT min=6 max=9
                for (uint8_t ic_blk = 0; ic_blk < ic_blks; ++ic_blk) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=16
                    const int iy = static_cast<int>(cfg.stride * row) + static_cast<int>(wy) - 1;
                    const int ix = static_cast<int>(cfg.stride * col) + static_cast<int>(wx) - 1;
                    const bool inside = (iy >= 0) && (iy < static_cast<int>(cfg.in_dim)) &&
                                        (ix >= 0) && (ix < static_cast<int>(cfg.in_dim));
                    const uint32_t pix_idx =
                        inside ? (static_cast<uint32_t>(iy) * cfg.in_dim + static_cast<uint32_t>(ix)) : 0;
                    in_win[wy * WIN_DIM + wx][ic_blk] =
                        inside ? uram_input[pix_idx * ic_blks + ic_blk] : zp_word;
                }
            }
        }
    } else if (use_strip) {
        for (uint8_t wy = 0; wy < win_dim; ++wy) {
#pragma HLS LOOP_TRIPCOUNT min=6 max=9
            const uint32_t strip_row_base = static_cast<uint32_t>(wy) * STRIP_ROW_WORDS;
            for (uint8_t wx = 0; wx < win_dim; ++wx) {
#pragma HLS LOOP_TRIPCOUNT min=6 max=9
                for (uint8_t ic_blk = 0; ic_blk < ic_blks; ++ic_blk) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=4
                    const int iy = static_cast<int>(cfg.stride * row) + static_cast<int>(wy) - 1;
                    const int ix = static_cast<int>(cfg.stride * col) + static_cast<int>(wx) - 1;
                    const bool inside = (iy >= 0) && (iy < static_cast<int>(cfg.in_dim)) &&
                                        (ix >= 0) && (ix < static_cast<int>(cfg.in_dim));
                    const uint32_t strip_idx =
                        strip_row_base + (inside ? (static_cast<uint32_t>(ix) * ic_blks + ic_blk) : 0u);
                    in_win[wy * WIN_DIM + wx][ic_blk] = inside ? strip_buf[strip_idx] : zp_word;
                }
            }
        }
    } else {
        for (uint8_t wy = 0; wy < win_dim; ++wy) {
#pragma HLS LOOP_TRIPCOUNT min=6 max=9
            for (uint8_t wx = 0; wx < win_dim; ++wx) {
#pragma HLS LOOP_TRIPCOUNT min=6 max=9
                const int iy = static_cast<int>(cfg.stride * row) + static_cast<int>(wy) - 1;
                const int ix = static_cast<int>(cfg.stride * col) + static_cast<int>(wx) - 1;
                const bool inside = (iy >= 0) && (iy < static_cast<int>(cfg.in_dim)) &&
                                    (ix >= 0) && (ix < static_cast<int>(cfg.in_dim));
                if (inside) {
                    const uint32_t pix_idx = static_cast<uint32_t>(iy) * cfg.in_dim + static_cast<uint32_t>(ix);
                    for (uint8_t ic_blk = 0; ic_blk < ic_blks; ++ic_blk) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=16
                        in_win[wy * WIN_DIM + wx][ic_blk] = input[pix_idx * ic_blks + ic_blk];
                    }
                } else {
                    for (uint8_t ic_blk = 0; ic_blk < ic_blks; ++ic_blk) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=16
                        in_win[wy * WIN_DIM + wx][ic_blk] = zp_word;
                    }
                }
            }
        }
    }
}

// Convolution only, for 16 output channels of the TILE_FACTOR x TILE_FACTOR tile
// already loaded into `in_win`. Runs concurrently with `conv3x3_load_window` for the next tile.
void conv3x3_tile(
    const word128_t   in_win[WIN_PIXELS][CONV_MAX_IC_BLKS],
    const word128_t   weight_buf[WEIGHT_WORDS][GEMM_OC_LANES],
    acc_t             acc_tile[TILE_PIXELS][GEMM_OC_LANES],
    bool              do_compute,
    const Conv3x3Cfg& cfg
) {
#pragma HLS INLINE off

    if (!do_compute) {
        return;
    }

    const uint8_t ic_blks = (cfg.ic + GEMM_IC_LANES - 1) / GEMM_IC_LANES;

    acc_t acc_reg0[GEMM_OC_LANES];
    acc_t acc_reg1[GEMM_OC_LANES];
#pragma HLS ARRAY_PARTITION variable=acc_reg0 complete
#pragma HLS ARRAY_PARTITION variable=acc_reg1 complete

    uint16_t w_idx = 0;  // tap*ic_blks + ic_blk

    for (uint8_t r = 0; r < TILE_FACTOR; ++r) {
        for (uint8_t c = 0; c < TILE_FACTOR; c += 2) {
            for (uint8_t ky = 0; ky < KERNEL; ++ky) {
                for (uint8_t kx = 0; kx < KERNEL; ++kx) {
                    for (uint8_t ic_blk = 0; ic_blk < ic_blks; ++ic_blk) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=16
                        const bool first = (ky == 0) && (kx == 0) && (ic_blk == 0);
                        const bool last  = (ky == KERNEL - 1) && (kx == KERNEL - 1) && (ic_blk == ic_blks - 1);

                        // Positions of the two adjacent output pixels inside the input window.
                        const uint8_t   wy  = cfg.stride * r + ky;
                        const uint8_t   wx0 = cfg.stride * c + kx;
                        const uint8_t   wx1 = wx0 + cfg.stride;
                        const word128_t in_word0 = in_win[wy * WIN_DIM + wx0][ic_blk];
                        const word128_t in_word1 = in_win[wy * WIN_DIM + wx1][ic_blk];

                        if (first) {
                            w_idx = 0;
                        }

                        for (uint8_t lane = 0; lane < GEMM_OC_LANES; ++lane) {
#pragma HLS UNROLL
                            mac_t dot0, dot1;
                            conv_mac16_x2(in_word0, in_word1, weight_buf[w_idx][lane], dot0, dot1);
                            const acc_t next0 = (first ? static_cast<acc_t>(0) : acc_reg0[lane]) + dot0;
                            const acc_t next1 = (first ? static_cast<acc_t>(0) : acc_reg1[lane]) + dot1;
                            acc_reg0[lane] = next0;
                            acc_reg1[lane] = next1;
                            if (last) {
                                acc_tile[r * TILE_FACTOR + c][lane]     = next0;
                                acc_tile[r * TILE_FACTOR + c + 1][lane] = next1;
                            }
                        }
                        ++w_idx;
                    }
                }
            }
        }
    }
}

// Bias -> requant -> SiLU for one finished tile, EPI_PAR channels of one pixel per cycle.
// Results are packed into one word per pixel in the on-chip `out_tile` buffer.
void conv3x3_epilogue_tile(
    const acc_t    acc_tile[TILE_PIXELS][GEMM_OC_LANES],
    const int32_t  bias_tile[EPI_OC_LANES],
    const uint16_t m_tile[EPI_OC_LANES],
    const uint8_t  shift_tile[EPI_OC_LANES],
    const int8_t   silu_buf[EPI_SILU_LUT_SIZE],
    word128_t      out_tile[TILE_PIXELS],
    bool           do_drain
) {
#pragma HLS INLINE off

    if (!do_drain) {
        return;
    }

    int8_t y_pix[EPI_OC_LANES];
#pragma HLS ARRAY_PARTITION variable=y_pix complete

    for (uint8_t pix = 0; pix < TILE_PIXELS; ++pix) {
        for (uint8_t beat = 0; beat < EPI_BEATS; ++beat) {
#pragma HLS PIPELINE II=1

            for (uint8_t p = 0; p < EPI_PAR; ++p) {
#pragma HLS UNROLL
                const uint8_t oc = beat * EPI_PAR + p;
                const int32_t biased =
                    epilogue_add_bias_lane(static_cast<int32_t>(acc_tile[pix][oc]), bias_tile[oc]);
                const int32_t shifted = epilogue_requant_lane(biased, m_tile[oc], shift_tile[oc]);
                y_pix[oc] = epilogue_silu_i8_lane(shifted, silu_buf);
            }

            if (beat == EPI_BEATS - 1) {
                word128_t out_word = make_zero_word128();
                for (uint8_t oc = 0; oc < EPI_OC_LANES; ++oc) {
#pragma HLS UNROLL
                    set_lane_i8(out_word, oc, y_pix[oc]);
                }
                out_tile[pix] = out_word;
            }
        }
    }
}

// Writes each pixel word of one finished tile to the output buffer.
// (row, col) is the tile origin; pixels outside the image are skipped.
void conv3x3_writeback_tile(
    const word128_t   out_tile[TILE_PIXELS],
    word128_t*        output,
    uint16_t          row,
    uint16_t          col,
    uint32_t          oc_tile,
    bool              do_write,
    const Conv3x3Cfg& cfg
) {
#pragma HLS INLINE off

    if (!do_write) {
        return;
    }

    const uint8_t oc_tiles = (cfg.oc + GEMM_OC_LANES - 1) / GEMM_OC_LANES;

    for (uint8_t r = 0; r < TILE_FACTOR; ++r) {
        for (uint8_t c = 0; c < TILE_FACTOR; ++c) {
#pragma HLS PIPELINE II=1
            const uint16_t y = row + r;
            const uint16_t x = col + c;
            if (y >= cfg.out_dim || x >= cfg.out_dim) {
                continue;
            }
            const uint32_t pix_idx = static_cast<uint32_t>(y) * cfg.out_dim + x;
            const uint32_t out_idx = pix_idx * oc_tiles + oc_tile;
            word128_t out_word = out_tile[r * TILE_FACTOR + c];
            if (cfg.use_res_add) {
                const word128_t prev = output[out_idx];
                for (uint8_t l = 0; l < GEMM_OC_LANES; ++l) {
#pragma HLS UNROLL
                    set_lane_i8(out_word, l, epilogue_clamp_i8(
                        static_cast<int32_t>(get_lane_i8(prev, l)) +
                        static_cast<int32_t>(get_lane_i8(out_word, l))));
                }
            }
            output[out_idx] = out_word;
        }
    }
}

// 4-stage ping-pong step running concurrently in DATAFLOW:
//   load tile t into load_win
//   convolve tile t - 1 from compute_win -> fill_buf
//   epilogue tile t - 2 from drain_buf -> fill_out
//   write back tile t - 3 from flush_out -> output
void conv3x3_pingpong_step(
    const word128_t*   input,
    const word128_t*   uram_input,
    const word128_t    strip_buf[STRIP_WORDS],
    word128_t          load_win[WIN_PIXELS][CONV_MAX_IC_BLKS],
    const word128_t    compute_win[WIN_PIXELS][CONV_MAX_IC_BLKS],
    const word128_t    weight_buf[WEIGHT_WORDS][GEMM_OC_LANES],
    acc_t              fill_buf[TILE_PIXELS][GEMM_OC_LANES],
    const acc_t        drain_buf[TILE_PIXELS][GEMM_OC_LANES],
    const int32_t      bias_tile[EPI_OC_LANES],
    const uint16_t     m_tile[EPI_OC_LANES],
    const uint8_t      shift_tile[EPI_OC_LANES],
    const int8_t       silu_buf[EPI_SILU_LUT_SIZE],
    word128_t          fill_out[TILE_PIXELS],
    const word128_t    flush_out[TILE_PIXELS],
    word128_t*         output,
    uint32_t           oc_tile,
    uint16_t           load_row,
    uint16_t           load_col,
    uint16_t           write_row,
    uint16_t           write_col,
    bool               do_load,
    bool               do_fill,
    bool               do_drain,
    bool               do_write,
    bool               use_strip,
    const Conv3x3Cfg&  cfg
) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW

    conv3x3_load_window(input, uram_input, strip_buf, load_win, load_row, load_col, do_load, use_strip, cfg);
    conv3x3_tile(compute_win, weight_buf, fill_buf, do_fill, cfg);
    conv3x3_epilogue_tile(
        drain_buf, bias_tile, m_tile, shift_tile, silu_buf, fill_out,
        do_drain
    );
    conv3x3_writeback_tile(flush_out, output, write_row, write_col, oc_tile, do_write, cfg);
}

// Full conv3x3 block: int8 activations in, int8 activations out.
void conv3x3_silu(
    const word128_t*  input,
    const word256_t*  weights,
    const int32_t*    bias_folded,
    const uint16_t*   requant_m,
    const uint8_t*    requant_shift,
    const int8_t      silu_lut[EPI_SILU_LUT_SIZE],
    word128_t*        output,
    const Conv3x3Cfg& cfg,
    const word128_t*  uram_input
) {
// One datapath shared by the two ping-pong call sites below.
#pragma HLS ALLOCATION function instances=conv3x3_pingpong_step limit=1

    if (cfg.ic == 0 || cfg.ic > CONV_MAX_CH || cfg.oc == 0 || cfg.oc > CONV_MAX_CH ||
        cfg.out_dim == 0 || (cfg.stride != 1 && cfg.stride != 2)) {
        return;
    }

    // One dual-port copy of the SiLU table serves the EPI_PAR = 2 epilogue lanes.
    int8_t silu_buf[EPI_SILU_LUT_SIZE];
#pragma HLS BIND_STORAGE variable=silu_buf type=ram_2p impl=bram
    for (uint16_t i = 0; i < EPI_SILU_LUT_SIZE; ++i) {
#pragma HLS PIPELINE II=1
        silu_buf[i] = silu_lut[i];
    }

    word128_t weight_buf[WEIGHT_WORDS][GEMM_OC_LANES];
#pragma HLS ARRAY_PARTITION variable=weight_buf complete dim=2
// #pragma HLS BIND_STORAGE variable=weight_buf type=ram_s2p impl=lutram

    // Ping-pong input windows so load_window(t) overlaps 100% with MAC(t-1).
    word128_t in_win0[WIN_PIXELS][CONV_MAX_IC_BLKS];
    word128_t in_win1[WIN_PIXELS][CONV_MAX_IC_BLKS];
#pragma HLS ARRAY_PARTITION variable=in_win0 cyclic factor=3 dim=1
#pragma HLS ARRAY_PARTITION variable=in_win1 cyclic factor=3 dim=1

    // Ping-pong accumulators: one output tile each, one bank per output channel lane.
    acc_t acc_buf0[TILE_PIXELS][GEMM_OC_LANES];
    acc_t acc_buf1[TILE_PIXELS][GEMM_OC_LANES];
#pragma HLS ARRAY_PARTITION variable=acc_buf0 cyclic factor=2 dim=1
#pragma HLS ARRAY_PARTITION variable=acc_buf1 cyclic factor=2 dim=1
#pragma HLS ARRAY_PARTITION variable=acc_buf0 complete dim=2
#pragma HLS ARRAY_PARTITION variable=acc_buf1 complete dim=2

    // Ping-pong output tiles: filled by the epilogue, emptied by writeback.
    word128_t out_buf0[TILE_PIXELS];
    word128_t out_buf1[TILE_PIXELS];
// #pragma HLS BIND_STORAGE variable=out_buf0 type=ram_s2p impl=lutram
// #pragma HLS BIND_STORAGE variable=out_buf1 type=ram_s2p impl=lutram

    int32_t  bias_tile[EPI_OC_LANES];
    uint16_t m_tile[EPI_OC_LANES];
    uint8_t  shift_tile[EPI_OC_LANES];
#pragma HLS ARRAY_PARTITION variable=bias_tile cyclic factor=2
#pragma HLS ARRAY_PARTITION variable=m_tile cyclic factor=2
#pragma HLS ARRAY_PARTITION variable=shift_tile cyclic factor=2

    // On-chip 9-row horizontal strip buffer for DDR-input conv3x3 (L0: 320x320x3) -> 2 URAMs.
    word128_t strip_buf[STRIP_WORDS];
#pragma HLS BIND_STORAGE variable=strip_buf type=ram_2p impl=uram

    const uint32_t ic_blks       = (cfg.ic + GEMM_IC_LANES - 1u) / GEMM_IC_LANES;
    const bool     use_strip     = (!cfg.use_uram_in) && (static_cast<uint32_t>(cfg.in_dim) * ic_blks <= STRIP_ROW_WORDS);
    const uint32_t oc_tiles      = (cfg.oc + GEMM_OC_LANES - 1) / GEMM_OC_LANES;
    const uint32_t tiles_per_dim = (cfg.out_dim + TILE_FACTOR - 1) / TILE_FACTOR;
    const uint32_t num_tiles     = tiles_per_dim * tiles_per_dim;

    for (uint32_t oc_tile = 0; oc_tile < oc_tiles; ++oc_tile) {
        conv3x3_load_params(
            bias_folded, requant_m, requant_shift,
            bias_tile, m_tile, shift_tile,
            oc_tile, cfg
        );
        conv3x3_load_weights(weights, weight_buf, oc_tile, cfg);

        // Origins of tiles t, t - 1, t - 2, and t - 3, stepped in raster order (no divider).
        uint16_t load_row = 0, load_col = 0;
        uint16_t fill_row = 0, fill_col = 0;
        uint16_t drain_row = 0, drain_col = 0;
        uint16_t write_row = 0, write_col = 0;

        //   t == 0             : load tile 0
        //   t == 1             : load tile 1, convolve tile 0
        //   t == 2             : load tile 2, convolve tile 1, epilogue tile 0
        //   3..num_tiles-1     : load t, convolve t-1, epilogue t-2, write back t-3
        //   t == num_tiles..+2 : pipeline drain
        for (uint32_t t = 0; t <= num_tiles + 2; ++t) {
            const bool do_load  = (t < num_tiles);
            const bool do_fill  = (t > 0) && (t <= num_tiles);
            const bool do_drain = (t > 1) && (t <= num_tiles + 1);
            const bool do_write = (t > 2);

            if (use_strip && do_load && (load_col == 0)) {
                conv3x3_load_strip(input, strip_buf, load_row, cfg);
            }

            if (t & 1) {
                conv3x3_pingpong_step(
                    input, uram_input, strip_buf, in_win1, in_win0,
                    weight_buf, acc_buf1, acc_buf0,
                    bias_tile, m_tile, shift_tile, silu_buf,
                    out_buf0, out_buf1, output,
                    oc_tile, load_row, load_col, write_row, write_col,
                    do_load, do_fill, do_drain, do_write, use_strip, cfg
                );
            } else {
                conv3x3_pingpong_step(
                    input, uram_input, strip_buf, in_win0, in_win1,
                    weight_buf, acc_buf0, acc_buf1,
                    bias_tile, m_tile, shift_tile, silu_buf,
                    out_buf1, out_buf0, output,
                    oc_tile, load_row, load_col, write_row, write_col,
                    do_load, do_fill, do_drain, do_write, use_strip, cfg
                );
            }

            write_row = drain_row;
            write_col = drain_col;
            drain_row = fill_row;
            drain_col = fill_col;
            fill_row  = load_row;
            fill_col  = load_col;
            if (load_col + TILE_FACTOR >= cfg.out_dim) {
                load_col = 0;
                load_row += TILE_FACTOR;
            } else {
                load_col += TILE_FACTOR;
            }
        }
    }
}
