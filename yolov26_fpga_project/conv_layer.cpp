#include "gemm_engine.h"  // word types, lane helpers, epilogue

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

// Host stand-ins for the ap_int types used in conv_layer.cpp
typedef int32_t acc_int32_t;  // 128 ic x 9 taps x 2^14 < 2^31

// Fixed hardware shape. Channel counts and image sizes come from Conv3x3Cfg.
constexpr uint8_t KERNEL      = 3;
constexpr uint8_t STRIDE      = 2;
constexpr uint8_t TILE_FACTOR = 4;
constexpr uint8_t KERNEL_TAPS = KERNEL * KERNEL;                         // 9

constexpr uint8_t CONV_MAX_CH      = 128;                                // max input / output channels
constexpr uint8_t CONV_MAX_IC_BLKS = CONV_MAX_CH / GEMM_IC_LANES;        // 8

// On-chip buffers are flat arrays indexed [word * 16 + lane]
constexpr uint8_t TILE_PIXELS     = TILE_FACTOR * TILE_FACTOR;                          // 16
constexpr uint16_t TILE_BUF_SIZE   = TILE_PIXELS * GEMM_OC_LANES;                        // 256
constexpr uint16_t WEIGHT_BUF_SIZE = KERNEL_TAPS * CONV_MAX_IC_BLKS * GEMM_OC_LANES;     // 1152

// Input window of one output tile: WIN_DIM x WIN_DIM pixels, ic_blks words each.
constexpr uint8_t  WIN_DIM      = STRIDE * (TILE_FACTOR - 1) + KERNEL;                   // 9
constexpr uint16_t WIN_BUF_SIZE = WIN_DIM * WIN_DIM * CONV_MAX_IC_BLKS;                  // 648 words

// static_assert(GEMM_OC_LANES == EPI_OC_LANES, "MAC and epilogue lane counts must match");

// Square images. Channels are processed 16 at a time; unused lanes are zero.
//   ic_blks = ceil(ic / 16), oc_tiles = ceil(oc / 16), tap = ky*KERNEL + kx
//   input  [(y*in_dim + x)*ic_blks + ic_blk]
//   output [(y*out_dim + x)*oc_tiles + oc_tile]
//   weights[((oc_tile*KERNEL_TAPS + tap)*ic_blks + ic_blk)*GEMM_BEATS_PER_BLK + pair]
//          lo128 = oc lane 2*pair, hi128 = oc lane 2*pair+1
struct Conv3x3Cfg {
    uint16_t in_dim;
    uint16_t out_dim;
    uint16_t ic;    // 1..CONV_MAX_CH
    uint16_t oc;    // 1..CONV_MAX_CH
};

// ============================================================================
// Design Under Test: Conv3x3 -> Bias -> Requant -> SiLU (INT8)
// ============================================================================

// Reads the weights of one 16-channel output tile into on-chip
// `weight_buf[(tap*ic_blks + ic_blk)*16 + oc_lane]`, two output lanes per beat.
void conv3x3_load_weights(
    const word256_t*  weights,
    word128_t*        weight_buf,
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
            weight_buf[word * GEMM_OC_LANES + pair * 2]     = get_lo128(beat);
            weight_buf[word * GEMM_OC_LANES + pair * 2 + 1] = get_hi128(beat);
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

// 16-wide dot product between one input word and one weight word.
int32_t conv_mac16(const word128_t& in_word, const word128_t& w_word) {
#pragma HLS INLINE
    int32_t sum = 0;
    for (uint8_t lane = 0; lane < GEMM_IC_LANES; ++lane) {
#pragma HLS UNROLL
        sum += static_cast<int32_t>(get_lane_i8(in_word, lane))
             * static_cast<int32_t>(get_lane_i8(w_word, lane));
    }
    return sum;
}

// Copies the input window of the output tile at (row, col) into on-chip
// `in_win[(wy*WIN_DIM + wx)*ic_blks + ic_blk]`, so each input word is read once per tile.
// Positions past the bottom/right edge of the image are zero.
void conv3x3_load_window(
    const word128_t*  input,
    word128_t*        in_win,
    uint32_t          row,
    uint32_t          col,
    const Conv3x3Cfg& cfg
) {
#pragma HLS INLINE off

    const uint32_t ic_blks = (cfg.ic + GEMM_IC_LANES - 1) / GEMM_IC_LANES;

    for (uint8_t wy = 0; wy < WIN_DIM; ++wy) {
        for (uint8_t wx = 0; wx < WIN_DIM; ++wx) {
            for (uint8_t ic_blk = 0; ic_blk < ic_blks; ++ic_blk) {
#pragma HLS PIPELINE II=1
                const uint32_t iy = STRIDE * row + wy;
                const uint32_t ix = STRIDE * col + wx;
                const bool     inside = (iy < cfg.in_dim) && (ix < cfg.in_dim);

                in_win[(wy * WIN_DIM + wx) * ic_blks + ic_blk] =
                    inside ? input[(iy * cfg.in_dim + ix) * ic_blks + ic_blk] : make_zero_word128();
            }
        }
    }
}

// Convolution only, for 16 output channels of the TILE_FACTOR x TILE_FACTOR tile whose
// top-left pixel is (row, col): clears `acc_tile`, then accumulates raw int8 x int8 products.
// Pixels outside the output are computed too; writeback discards them.
void conv3x3_tile(
    const word128_t*  input,
    const word128_t*  weight_buf,
    acc_int32_t*      acc_tile,
    uint32_t          row,
    uint32_t          col,
    bool              do_compute,
    const Conv3x3Cfg& cfg
) {
#pragma HLS INLINE off

    if (!do_compute) {
        return;
    }

    const uint32_t ic_blks = (cfg.ic + GEMM_IC_LANES - 1) / GEMM_IC_LANES;

    for (uint16_t n = 0; n < TILE_BUF_SIZE; ++n) {
#pragma HLS UNROLL factor=16
#pragma HLS PIPELINE II=1
        acc_tile[n] = 0;
    }

    word128_t in_win[WIN_BUF_SIZE];
    conv3x3_load_window(input, in_win, row, col, cfg);

    for (uint8_t ky = 0; ky < KERNEL; ++ky) {
        for (uint8_t kx = 0; kx < KERNEL; ++kx) {
            for (uint8_t r = 0; r < TILE_FACTOR; ++r) {
                for (uint8_t c = 0; c < TILE_FACTOR; ++c) {
                    // Position of this tap inside the window.
                    const uint32_t wy = STRIDE * r + ky;
                    const uint32_t wx = STRIDE * c + kx;

                    for (uint8_t ic_blk = 0; ic_blk < ic_blks; ++ic_blk) {
#pragma HLS PIPELINE II=1
                        const word128_t in_word = in_win[(wy * WIN_DIM + wx) * ic_blks + ic_blk];
                        const uint32_t  w_base  = ((ky * KERNEL + kx) * ic_blks + ic_blk) * GEMM_OC_LANES;

                        for (uint8_t lane = 0; lane < GEMM_OC_LANES; ++lane) {
#pragma HLS UNROLL
                            acc_tile[(r * TILE_FACTOR + c) * GEMM_OC_LANES + lane] +=
                                conv_mac16(in_word, weight_buf[w_base + lane]);
                        }
                    }
                }
            }
        }
    }
}

// Bias -> requant -> SiLU for one finished tile, 16 channels of one pixel at a time.
// Results go to the on-chip `out_tile` buffer, not to the full output buffer.
void conv3x3_epilogue_tile(
    const acc_int32_t* acc_tile,
    const int32_t      bias_tile[EPI_OC_LANES],
    const uint16_t     m_tile[EPI_OC_LANES],
    const uint8_t      shift_tile[EPI_OC_LANES],
    const int8_t       silu_lut_banks[EPI_LUT_BANKS][EPI_SILU_LUT_SIZE],
    int8_t*            out_tile,
    bool               do_drain
) {
#pragma HLS INLINE off

    if (!do_drain) {
        return;
    }

    int32_t acc_pix[EPI_OC_LANES];
    int32_t biased[EPI_OC_LANES];
    int32_t shifted[EPI_OC_LANES];
    int8_t  y_act[EPI_OC_LANES];
#pragma HLS ARRAY_PARTITION variable=acc_pix complete
#pragma HLS ARRAY_PARTITION variable=biased complete
#pragma HLS ARRAY_PARTITION variable=shifted complete
#pragma HLS ARRAY_PARTITION variable=y_act complete

    for (uint8_t pix = 0; pix < TILE_PIXELS; ++pix) {
#pragma HLS PIPELINE II=1

        for (uint8_t oc = 0; oc < EPI_OC_LANES; ++oc) {
#pragma HLS UNROLL
            biased[oc] = 0;
            shifted[oc] = 0;
            y_act[oc] = 0;
            acc_pix[oc] = acc_tile[pix * EPI_OC_LANES + oc];
        }

        epilogue_add_bias_16(acc_pix, bias_tile, biased);
        epilogue_requant_16(biased, m_tile, shift_tile, shifted);
        epilogue_silu_i8_16(shifted, silu_lut_banks, y_act);

        for (uint8_t oc = 0; oc < EPI_OC_LANES; ++oc) {
#pragma HLS UNROLL
            out_tile[pix * EPI_OC_LANES + oc] = y_act[oc];
        }
    }
}

// Packs each pixel of one finished tile into a 16-channel word and writes it to the
// output buffer. (row, col) is the tile origin; pixels outside the image are skipped.
void conv3x3_writeback_tile(
    const int8_t*     out_tile,
    word128_t*        output,
    uint32_t          row,
    uint32_t          col,
    uint32_t          oc_tile,
    bool              do_write,
    const Conv3x3Cfg& cfg
) {
#pragma HLS INLINE off

    if (!do_write) {
        return;
    }

    const uint32_t oc_tiles = (cfg.oc + GEMM_OC_LANES - 1) / GEMM_OC_LANES;

    for (uint8_t r = 0; r < TILE_FACTOR; ++r) {
        for (uint8_t c = 0; c < TILE_FACTOR; ++c) {
#pragma HLS PIPELINE II=1
            if (row + r >= cfg.out_dim || col + c >= cfg.out_dim) {
                continue;
            }
            word128_t out_word = make_zero_word128();
            for (uint8_t oc = 0; oc < GEMM_OC_LANES; ++oc) {
#pragma HLS UNROLL
                set_lane_i8(out_word, oc, out_tile[(r * TILE_FACTOR + c) * GEMM_OC_LANES + oc]);
            }
            output[((row + r) * cfg.out_dim + (col + c)) * oc_tiles + oc_tile] = out_word;
        }
    }
}

// Ping-pong step, three stages on separate buffers:
//   convolve `fill_tile` -> fill_buf
//   epilogue drain_buf (the previous tile) -> fill_out
//   write back flush_out (`write_tile`, two tiles behind) -> output
void conv3x3_pingpong_step(
    const word128_t*   input,
    const word128_t*   weight_buf,
    acc_int32_t*       fill_buf,
    const acc_int32_t* drain_buf,
    const int32_t      bias_tile[EPI_OC_LANES],
    const uint16_t     m_tile[EPI_OC_LANES],
    const uint8_t      shift_tile[EPI_OC_LANES],
    const int8_t       silu_lut_banks[EPI_LUT_BANKS][EPI_SILU_LUT_SIZE],
    int8_t*            fill_out,
    const int8_t*      flush_out,
    word128_t*         output,
    uint32_t           oc_tile,
    uint32_t           fill_tile,
    uint32_t           write_tile,
    bool               do_fill,
    bool               do_drain,
    bool               do_write,
    const Conv3x3Cfg&  cfg
) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW

    const uint32_t tiles_per_dim = (cfg.out_dim + TILE_FACTOR - 1) / TILE_FACTOR;

    const uint32_t fill_row  = (fill_tile / tiles_per_dim) * TILE_FACTOR;
    const uint32_t fill_col  = (fill_tile % tiles_per_dim) * TILE_FACTOR;
    const uint32_t write_row = (write_tile / tiles_per_dim) * TILE_FACTOR;
    const uint32_t write_col = (write_tile % tiles_per_dim) * TILE_FACTOR;

    conv3x3_tile(input, weight_buf, fill_buf, fill_row, fill_col, do_fill, cfg);
    conv3x3_epilogue_tile(
        drain_buf, bias_tile, m_tile, shift_tile, silu_lut_banks, fill_out,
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
    const Conv3x3Cfg& cfg
) {
    if (cfg.ic == 0 || cfg.ic > CONV_MAX_CH || cfg.oc == 0 || cfg.oc > CONV_MAX_CH || cfg.out_dim == 0) {
        return;
    }

    int8_t silu_lut_banks[EPI_LUT_BANKS][EPI_SILU_LUT_SIZE];
#pragma HLS ARRAY_PARTITION variable=silu_lut_banks complete dim=1
    epilogue_load_silu_lut(silu_lut, silu_lut_banks);

    word128_t weight_buf[WEIGHT_BUF_SIZE];
#pragma HLS ARRAY_PARTITION variable=weight_buf cyclic factor=16
// #pragma HLS BIND_STORAGE variable=weight_buf type=ram_s2p impl=lutram

    // Ping-pong accumulators: one output tile each, one bank per epilogue lane.
    acc_int32_t acc_buf0[TILE_BUF_SIZE];
    acc_int32_t acc_buf1[TILE_BUF_SIZE];
#pragma HLS ARRAY_PARTITION variable=acc_buf0 cyclic factor=16
#pragma HLS ARRAY_PARTITION variable=acc_buf1 cyclic factor=16

    // Ping-pong output tiles: filled by the epilogue, emptied by writeback.
    int8_t out_buf0[TILE_BUF_SIZE];
    int8_t out_buf1[TILE_BUF_SIZE];
#pragma HLS ARRAY_PARTITION variable=out_buf0 cyclic factor=16
#pragma HLS ARRAY_PARTITION variable=out_buf1 cyclic factor=16
// #pragma HLS BIND_STORAGE variable=out_buf0 type=ram_s2p impl=lutram
// #pragma HLS BIND_STORAGE variable=out_buf1 type=ram_s2p impl=lutram

    int32_t  bias_tile[EPI_OC_LANES];
    uint16_t m_tile[EPI_OC_LANES];
    uint8_t  shift_tile[EPI_OC_LANES];
#pragma HLS ARRAY_PARTITION variable=bias_tile complete
#pragma HLS ARRAY_PARTITION variable=m_tile complete
#pragma HLS ARRAY_PARTITION variable=shift_tile complete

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

        //   t == 0         : convolve tile 0
        //   t == 1         : convolve tile 1, epilogue tile 0
        //   2..num_tiles-1 : convolve tile t, epilogue tile t - 1, write back tile t - 2
        //   t == num_tiles : epilogue the final tile, write back the one before it
        //   t == num_tiles + 1 : write back the final tile
        for (uint32_t t = 0; t <= num_tiles + 1; ++t) {
            const bool do_fill  = (t < num_tiles);
            const bool do_drain = (t > 0) && (t <= num_tiles);
            const bool do_write = (t > 1);
            const uint32_t write_tile = do_write ? t - 2 : 0;

            if (t & 1) {
                conv3x3_pingpong_step(
                    input, weight_buf, acc_buf1, acc_buf0,
                    bias_tile, m_tile, shift_tile, silu_lut_banks,
                    out_buf0, out_buf1, output,
                    oc_tile, t, write_tile, do_fill, do_drain, do_write, cfg
                );
            } else {
                conv3x3_pingpong_step(
                    input, weight_buf, acc_buf0, acc_buf1,
                    bias_tile, m_tile, shift_tile, silu_lut_banks,
                    out_buf1, out_buf0, output,
                    oc_tile, t, write_tile, do_fill, do_drain, do_write, cfg
                );
            }
        }
    }
}