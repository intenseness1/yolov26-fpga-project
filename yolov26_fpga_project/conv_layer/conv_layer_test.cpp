#include "../yolov26_fpga_project/gemm_engine/gemm_engine.h"  // word types, lane helpers, epilogue

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

// Narrow MAC datapath types; plain int32 on the host (as int48_t in epilogue_int8.h).
#ifdef __SYNTHESIS__
typedef ap_int<16> prod_t;  // int8 x int8
typedef ap_int<20> mac_t;   // 16 products, up to 2^18
typedef ap_int<26> acc_t;   // 128 ic x 9 taps x 2^14 < 2^25
#else
typedef int32_t prod_t;
typedef int32_t mac_t;
typedef int32_t acc_t;
#endif

// Fixed hardware shape. Channel counts and image sizes come from Conv3x3Cfg.
constexpr uint8_t KERNEL      = 3;
constexpr uint8_t STRIDE      = 2;
constexpr uint8_t TILE_FACTOR = 4;
constexpr uint8_t KERNEL_TAPS = KERNEL * KERNEL;                         // 9

constexpr uint8_t CONV_MAX_CH      = 128;                                // max input / output channels
constexpr uint8_t CONV_MAX_IC_BLKS = CONV_MAX_CH / GEMM_IC_LANES;        // 8

// On-chip buffers are [word][lane], partitioned on the lane dimension.
constexpr uint8_t TILE_PIXELS  = TILE_FACTOR * TILE_FACTOR;               // 16
constexpr uint8_t WEIGHT_WORDS = KERNEL_TAPS * CONV_MAX_IC_BLKS;          // 72

// Input window of one output tile: WIN_DIM x WIN_DIM pixels, CONV_MAX_IC_BLKS words each.
constexpr uint8_t WIN_DIM    = STRIDE * (TILE_FACTOR - 1) + KERNEL;       // 9
constexpr uint8_t WIN_PIXELS = WIN_DIM * WIN_DIM;                         // 81

// The epilogue is folded: EPI_PAR channels per cycle, 128 cycles per tile. That is
// still shorter than the convolution (>= 225 cycles), which runs alongside it.
constexpr uint8_t EPI_PAR   = 2;
constexpr uint8_t EPI_BEATS = EPI_OC_LANES / EPI_PAR;                     // 8

static_assert(GEMM_OC_LANES == EPI_OC_LANES, "MAC and epilogue lane counts must match");

// ============================================================================
// Design Under Test: Conv3x3 -> Bias -> Requant -> SiLU (INT8)
// ============================================================================

// Reads the weights of one 16-channel output tile into on-chip
// `weight_buf[tap*ic_blks + ic_blk][oc_lane]`, two output lanes per beat.
static void conv3x3_load_weights(
    const word256_t*  weights,
    word128_t         weight_buf[WEIGHT_WORDS][GEMM_OC_LANES],
    uint32_t          oc_tile,
    const Conv3x3Cfg& cfg
) {
// #pragma HLS INLINE off

    const uint32_t ic_blks    = (cfg.ic + GEMM_IC_LANES - 1) / GEMM_IC_LANES;
    const uint32_t tile_words = KERNEL_TAPS * ic_blks;
    const uint32_t tile_base  = oc_tile * tile_words * GEMM_BEATS_PER_BLK;

    for (uint32_t word = 0; word < tile_words; ++word) {
        for (uint8_t pair = 0; pair < GEMM_BEATS_PER_BLK; ++pair) {
// #pragma HLS PIPELINE II=1
            const word256_t beat = weights[tile_base + word * GEMM_BEATS_PER_BLK + pair];
            weight_buf[word][pair * 2]     = get_lo128(beat);
            weight_buf[word][pair * 2 + 1] = get_hi128(beat);
        }
    }
}

// Loads the 16 per-channel epilogue parameters of one output tile, zero-padding
// lanes >= cfg.oc (as load_epilogue_params_tile does in gemm_engine.cpp).
static void conv3x3_load_params(
    const int32_t*    bias_folded,
    const uint16_t*   requant_m,
    const uint8_t*    requant_shift,
    int32_t           bias_tile[EPI_OC_LANES],
    uint16_t          m_tile[EPI_OC_LANES],
    uint8_t           shift_tile[EPI_OC_LANES],
    uint32_t          oc_tile,
    const Conv3x3Cfg& cfg
) {
// #pragma HLS INLINE

    for (uint8_t lane = 0; lane < EPI_OC_LANES; ++lane) {
// #pragma HLS PIPELINE II=1
        const uint32_t global_oc = oc_tile * EPI_OC_LANES + lane;
        const bool     valid     = (global_oc < cfg.oc);
        bias_tile[lane]  = valid ? bias_folded[global_oc] : 0;
        m_tile[lane]     = valid ? requant_m[global_oc] : static_cast<uint16_t>(0);
        shift_tile[lane] = valid ? requant_shift[global_oc] : static_cast<uint8_t>(0);
    }
}

// 16-wide dot product between one input word and one weight word.
static mac_t conv_mac16(const word128_t& in_word, const word128_t& w_word) {
// #pragma HLS INLINE
    mac_t sum = 0;
    for (uint8_t lane = 0; lane < GEMM_IC_LANES; ++lane) {
// #pragma HLS UNROLL
        const prod_t prod = get_lane_i8(in_word, lane) * get_lane_i8(w_word, lane);
// #pragma HLS BIND_OP variable=prod op=mul impl=dsp
        sum += prod;
    }
    return sum;
}

// Copies the input window of the output tile at (row, col) into on-chip
// `in_win[wy*WIN_DIM + wx][ic_blk]`, so each input word is read once per tile.
// Positions past the bottom/right edge of the image are zero.
static void conv3x3_load_window(
    const word128_t*  input,
    word128_t         in_win[WIN_PIXELS][CONV_MAX_IC_BLKS],
    uint16_t          row,
    uint16_t          col,
    const Conv3x3Cfg& cfg
) {
// #pragma HLS INLINE off

    const uint8_t ic_blks = (cfg.ic + GEMM_IC_LANES - 1) / GEMM_IC_LANES;

    for (uint8_t wy = 0; wy < WIN_DIM; ++wy) {
        for (uint8_t wx = 0; wx < WIN_DIM; ++wx) {
            for (uint8_t ic_blk = 0; ic_blk < ic_blks; ++ic_blk) {
// #pragma HLS PIPELINE II=1
// #pragma HLS LOOP_TRIPCOUNT min=1 max=8
                const uint16_t iy = STRIDE * row + wy;
                const uint16_t ix = STRIDE * col + wx;
                const bool     inside = (iy < cfg.in_dim) && (ix < cfg.in_dim);
                const uint32_t pix_idx = static_cast<uint32_t>(iy) * cfg.in_dim + ix;

                in_win[wy * WIN_DIM + wx][ic_blk] =
                    inside ? input[pix_idx * ic_blks + ic_blk] : make_zero_word128();
            }
        }
    }
}

// Convolution only, for 16 output channels of the TILE_FACTOR x TILE_FACTOR tile whose
// top-left pixel is (row, col). Each pixel is accumulated in registers over all taps and
// input blocks, then written to `acc_tile[pixel]` once.
// Pixels outside the output are computed too; writeback discards them.
static void conv3x3_tile(
    const word128_t*  input,
    const word128_t   weight_buf[WEIGHT_WORDS][GEMM_OC_LANES],
    acc_t             acc_tile[TILE_PIXELS][GEMM_OC_LANES],
    uint16_t          row,
    uint16_t          col,
    bool              do_compute,
    const Conv3x3Cfg& cfg
) {
// #pragma HLS INLINE off

    if (!do_compute) {
        return;
    }

    const uint8_t ic_blks = (cfg.ic + GEMM_IC_LANES - 1) / GEMM_IC_LANES;

    word128_t in_win[WIN_PIXELS][CONV_MAX_IC_BLKS];
    conv3x3_load_window(input, in_win, row, col, cfg);

    acc_t acc_reg[GEMM_OC_LANES];
// #pragma HLS ARRAY_PARTITION variable=acc_reg complete

    uint8_t w_idx = 0;  // tap*ic_blks + ic_blk

    for (uint8_t r = 0; r < TILE_FACTOR; ++r) {
        for (uint8_t c = 0; c < TILE_FACTOR; ++c) {
            for (uint8_t ky = 0; ky < KERNEL; ++ky) {
                for (uint8_t kx = 0; kx < KERNEL; ++kx) {
                    for (uint8_t ic_blk = 0; ic_blk < ic_blks; ++ic_blk) {
// #pragma HLS PIPELINE II=1
// #pragma HLS LOOP_TRIPCOUNT min=1 max=8
                        const bool first = (ky == 0) && (kx == 0) && (ic_blk == 0);
                        const bool last  = (ky == KERNEL - 1) && (kx == KERNEL - 1) && (ic_blk == ic_blks - 1);

                        // Position of this tap inside the window.
                        const uint8_t   wy = STRIDE * r + ky;
                        const uint8_t   wx = STRIDE * c + kx;
                        const word128_t in_word = in_win[wy * WIN_DIM + wx][ic_blk];

                        if (first) {
                            w_idx = 0;
                        }

                        for (uint8_t lane = 0; lane < GEMM_OC_LANES; ++lane) {
// #pragma HLS UNROLL
                            const acc_t prev = first ? static_cast<acc_t>(0) : acc_reg[lane];
                            const acc_t next = prev + conv_mac16(in_word, weight_buf[w_idx][lane]);
                            acc_reg[lane] = next;
                            if (last) {
                                acc_tile[r * TILE_FACTOR + c][lane] = next;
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
static void conv3x3_epilogue_tile(
    const acc_t    acc_tile[TILE_PIXELS][GEMM_OC_LANES],
    const int32_t  bias_tile[EPI_OC_LANES],
    const uint16_t m_tile[EPI_OC_LANES],
    const uint8_t  shift_tile[EPI_OC_LANES],
    const int8_t   silu_buf[EPI_SILU_LUT_SIZE],
    word128_t      out_tile[TILE_PIXELS],
    bool           do_drain
) {
// #pragma HLS INLINE off

    if (!do_drain) {
        return;
    }

    int8_t y_pix[EPI_OC_LANES];
// #pragma HLS ARRAY_PARTITION variable=y_pix complete

    for (uint8_t pix = 0; pix < TILE_PIXELS; ++pix) {
        for (uint8_t beat = 0; beat < EPI_BEATS; ++beat) {
// #pragma HLS PIPELINE II=1

            for (uint8_t p = 0; p < EPI_PAR; ++p) {
// #pragma HLS UNROLL
                const uint8_t oc = beat * EPI_PAR + p;
                const int32_t biased =
                    epilogue_add_bias_lane(static_cast<int32_t>(acc_tile[pix][oc]), bias_tile[oc]);
                const int32_t shifted = epilogue_requant_lane(biased, m_tile[oc], shift_tile[oc]);
                y_pix[oc] = epilogue_silu_i8_lane(shifted, silu_buf);
            }

            if (beat == EPI_BEATS - 1) {
                word128_t out_word = make_zero_word128();
                for (uint8_t oc = 0; oc < EPI_OC_LANES; ++oc) {
// #pragma HLS UNROLL
                    set_lane_i8(out_word, oc, y_pix[oc]);
                }
                out_tile[pix] = out_word;
            }
        }
    }
}

// Writes each pixel word of one finished tile to the output buffer.
// (row, col) is the tile origin; pixels outside the image are skipped.
static void conv3x3_writeback_tile(
    const word128_t   out_tile[TILE_PIXELS],
    word128_t*        output,
    uint16_t          row,
    uint16_t          col,
    uint32_t          oc_tile,
    bool              do_write,
    const Conv3x3Cfg& cfg
) {
// #pragma HLS INLINE off

    if (!do_write) {
        return;
    }

    const uint8_t oc_tiles = (cfg.oc + GEMM_OC_LANES - 1) / GEMM_OC_LANES;

    for (uint8_t r = 0; r < TILE_FACTOR; ++r) {
        for (uint8_t c = 0; c < TILE_FACTOR; ++c) {
// #pragma HLS PIPELINE II=1
            const uint16_t y = row + r;
            const uint16_t x = col + c;
            if (y >= cfg.out_dim || x >= cfg.out_dim) {
                continue;
            }
            const uint32_t pix_idx = static_cast<uint32_t>(y) * cfg.out_dim + x;
            output[pix_idx * oc_tiles + oc_tile] = out_tile[r * TILE_FACTOR + c];
        }
    }
}

// Ping-pong step, three stages on separate buffers:
//   convolve the tile at (fill_row, fill_col) -> fill_buf
//   epilogue drain_buf (the previous tile) -> fill_out
//   write back flush_out (two tiles behind, at (write_row, write_col)) -> output
static void conv3x3_pingpong_step(
    const word128_t*   input,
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
    uint16_t           fill_row,
    uint16_t           fill_col,
    uint16_t           write_row,
    uint16_t           write_col,
    bool               do_fill,
    bool               do_drain,
    bool               do_write,
    const Conv3x3Cfg&  cfg
) {
// #pragma HLS INLINE off
// #pragma HLS DATAFLOW

    conv3x3_tile(input, weight_buf, fill_buf, fill_row, fill_col, do_fill, cfg);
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
    const Conv3x3Cfg& cfg
) {
// One datapath shared by the two ping-pong call sites below.
// #pragma HLS ALLOCATION function instances=conv3x3_pingpong_step limit=1

    if (cfg.ic == 0 || cfg.ic > CONV_MAX_CH || cfg.oc == 0 || cfg.oc > CONV_MAX_CH || cfg.out_dim == 0) {
        return;
    }

    // One dual-port copy of the SiLU table serves the EPI_PAR = 2 epilogue lanes.
    int8_t silu_buf[EPI_SILU_LUT_SIZE];
// #pragma HLS BIND_STORAGE variable=silu_buf type=ram_2p impl=bram
    for (uint16_t i = 0; i < EPI_SILU_LUT_SIZE; ++i) {
// #pragma HLS PIPELINE II=1
        silu_buf[i] = silu_lut[i];
    }

    word128_t weight_buf[WEIGHT_WORDS][GEMM_OC_LANES];
// #pragma HLS ARRAY_PARTITION variable=weight_buf complete dim=2
// #pragma HLS BIND_STORAGE variable=weight_buf type=ram_s2p impl=lutram

    // Ping-pong accumulators: one output tile each, one bank per output channel lane.
    acc_t acc_buf0[TILE_PIXELS][GEMM_OC_LANES];
    acc_t acc_buf1[TILE_PIXELS][GEMM_OC_LANES];
// #pragma HLS ARRAY_PARTITION variable=acc_buf0 complete dim=2
// #pragma HLS ARRAY_PARTITION variable=acc_buf1 complete dim=2

    // Ping-pong output tiles: filled by the epilogue, emptied by writeback.
    word128_t out_buf0[TILE_PIXELS];
    word128_t out_buf1[TILE_PIXELS];
// #pragma HLS BIND_STORAGE variable=out_buf0 type=ram_s2p impl=lutram
// #pragma HLS BIND_STORAGE variable=out_buf1 type=ram_s2p impl=lutram

    int32_t  bias_tile[EPI_OC_LANES];
    uint16_t m_tile[EPI_OC_LANES];
    uint8_t  shift_tile[EPI_OC_LANES];
// #pragma HLS ARRAY_PARTITION variable=bias_tile cyclic factor=2
// #pragma HLS ARRAY_PARTITION variable=m_tile cyclic factor=2
// #pragma HLS ARRAY_PARTITION variable=shift_tile cyclic factor=2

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

        // Origins of tiles t, t - 1 and t - 2, stepped in raster order (no divider).
        uint16_t fill_row = 0, fill_col = 0;
        uint16_t drain_row = 0, drain_col = 0;
        uint16_t write_row = 0, write_col = 0;

        //   t == 0         : convolve tile 0
        //   t == 1         : convolve tile 1, epilogue tile 0
        //   2..num_tiles-1 : convolve tile t, epilogue tile t - 1, write back tile t - 2
        //   t == num_tiles : epilogue the final tile, write back the one before it
        //   t == num_tiles + 1 : write back the final tile
        for (uint32_t t = 0; t <= num_tiles + 1; ++t) {
            const bool do_fill  = (t < num_tiles);
            const bool do_drain = (t > 0) && (t <= num_tiles);
            const bool do_write = (t > 1);

            if (t & 1) {
                conv3x3_pingpong_step(
                    input, weight_buf, acc_buf1, acc_buf0,
                    bias_tile, m_tile, shift_tile, silu_buf,
                    out_buf0, out_buf1, output,
                    oc_tile, fill_row, fill_col, write_row, write_col,
                    do_fill, do_drain, do_write, cfg
                );
            } else {
                conv3x3_pingpong_step(
                    input, weight_buf, acc_buf0, acc_buf1,
                    bias_tile, m_tile, shift_tile, silu_buf,
                    out_buf1, out_buf0, output,
                    oc_tile, fill_row, fill_col, write_row, write_col,
                    do_fill, do_drain, do_write, cfg
                );
            }

            write_row = drain_row;
            write_col = drain_col;
            drain_row = fill_row;
            drain_col = fill_col;
            if (fill_col + TILE_FACTOR >= cfg.out_dim) {
                fill_col = 0;
                fill_row += TILE_FACTOR;
            } else {
                fill_col += TILE_FACTOR;
            }
        }
    }
}

// ============================================================================
// Offline Helper: Realistic SiLU LUT Generator
// ============================================================================

static void build_silu_lut(int8_t lut[EPI_SILU_LUT_SIZE], int8_t out_zp) {
    // Representative quantized SiLU table mapping signed 10-bit [-512..511] -> int8
    for (int i = 0; i < EPI_SILU_LUT_SIZE; ++i) {
        const double x = static_cast<double>(i - 512) / 64.0;
        const double y = x / (1.0 + std::exp(-x));
        int32_t q = static_cast<int32_t>(std::llround(y * 16.0)) + static_cast<int32_t>(out_zp);
        if (q > 127) q = 127;
        if (q < -128) q = -128;
        lut[i] = static_cast<int8_t>(q);
    }
}

// ============================================================================
// Independent Software Reference for Epilogue Math
// ============================================================================

static int32_t ref_requant(int32_t acc, int32_t bias, uint16_t m_q16, uint8_t shift) {
    const int64_t s = shift & 0x1Fu;
    const int64_t scaled = static_cast<int64_t>(acc + bias) * static_cast<int64_t>(m_q16);
    const int64_t round_bias = (s > 0) ? (1LL << (s - 1)) : 0LL;
    return static_cast<int32_t>((scaled + round_bias) >> s);
}

// ============================================================================
// Test: Conv3x3 + SiLU INT8 (stride 2), several channel counts and image sizes
// ============================================================================

// Beat holding the weight for (output channel, input channel, kernel tap).
static size_t ref_weight_beat(const Conv3x3Cfg& cfg, int oc, int c, int tap) {
    const size_t ic_blks = (cfg.ic + GEMM_IC_LANES - 1) / GEMM_IC_LANES;
    const size_t word = (static_cast<size_t>(oc / GEMM_OC_LANES) * KERNEL_TAPS + tap) * ic_blks
                      + c / GEMM_IC_LANES;
    return word * GEMM_BEATS_PER_BLK + (oc % GEMM_OC_LANES) / 2;
}

static bool test_conv3x3_layer(const char* name, const Conv3x3Cfg& cfg, int8_t out_zp) {
    const int in_dim   = cfg.in_dim;
    const int out_dim  = cfg.out_dim;
    const int ic       = cfg.ic;
    const int oc_num   = cfg.oc;
    const int ic_blks  = (ic + GEMM_IC_LANES - 1) / GEMM_IC_LANES;
    const int oc_tiles = (oc_num + GEMM_OC_LANES - 1) / GEMM_OC_LANES;

    // Zero-initialized, so unused lanes stay zero.
    std::vector<word128_t> input(static_cast<size_t>(in_dim) * in_dim * ic_blks);
    std::vector<word256_t> weights(static_cast<size_t>(oc_tiles) * KERNEL_TAPS * ic_blks * GEMM_BEATS_PER_BLK);
    std::vector<word128_t> output(static_cast<size_t>(out_dim) * out_dim * oc_tiles);

    // Input pattern is indexed in pixel-then-channel order, as in the GEMM test.
    for (int y = 0; y < in_dim; ++y) {
        for (int x = 0; x < in_dim; ++x) {
            for (int c = 0; c < ic; ++c) {
                const size_t i = (static_cast<size_t>(y) * in_dim + x) * ic + c;
                set_lane_i8(input[(y * in_dim + x) * ic_blks + c / GEMM_IC_LANES], c % GEMM_IC_LANES,
                            static_cast<int8_t>(((i * 29 + 7) % 255) - 127));
            }
        }
    }
    for (int oc = 0; oc < oc_num; ++oc) {
        for (int c = 0; c < ic; ++c) {
            for (int tap = 0; tap < KERNEL_TAPS; ++tap) {
                const size_t i = (static_cast<size_t>(oc) * ic + c) * KERNEL_TAPS + tap;
                word256_t& beat = weights[ref_weight_beat(cfg, oc, c, tap)];
                word128_t half = (oc & 1) ? get_hi128(beat) : get_lo128(beat);
                set_lane_i8(half, c % GEMM_IC_LANES, static_cast<int8_t>(((i * 43 + 11) % 255) - 127));
                if (oc & 1) {
                    set_hi128(beat, half);
                } else {
                    set_lo128(beat, half);
                }
            }
        }
    }

    std::vector<int32_t>  bias_folded(oc_num);
    std::vector<uint16_t> requant_m(oc_num);
    std::vector<uint8_t>  requant_shift(oc_num);
    for (int c = 0; c < oc_num; ++c) {
        bias_folded[c]   = static_cast<int32_t>(((c * 131 + 17) % 2001) - 1000);
        requant_m[c]     = static_cast<uint16_t>(18000 + (c * 197) % 30000);
        requant_shift[c] = 22;
    }

    int8_t silu_lut[EPI_SILU_LUT_SIZE];
    build_silu_lut(silu_lut, out_zp);

    conv3x3_silu(input.data(), weights.data(), bias_folded.data(), requant_m.data(),
                 requant_shift.data(), silu_lut, output.data(), cfg);

    // Bit-exact comparison
    for (int oc = 0; oc < oc_num; ++oc) {
        for (int y = 0; y < out_dim; ++y) {
            for (int x = 0; x < out_dim; ++x) {
                int32_t acc = 0;
                for (int c = 0; c < ic; ++c) {
                    for (int ky = 0; ky < KERNEL; ++ky) {
                        for (int kx = 0; kx < KERNEL; ++kx) {
                            const int iy = STRIDE * y + ky;
                            const int ix = STRIDE * x + kx;
                            // Taps past the bottom/right edge contribute nothing.
                            if (iy < in_dim && ix < in_dim) {
                                const word256_t& beat = weights[ref_weight_beat(cfg, oc, c, ky * KERNEL + kx)];
                                const word128_t half = (oc & 1) ? get_hi128(beat) : get_lo128(beat);
                                acc += static_cast<int32_t>(get_lane_i8(
                                           input[(iy * in_dim + ix) * ic_blks + c / GEMM_IC_LANES],
                                           c % GEMM_IC_LANES))
                                     * static_cast<int32_t>(get_lane_i8(half, c % GEMM_IC_LANES));
                            }
                        }
                    }
                }

                int32_t idx = ref_requant(acc, bias_folded[oc], requant_m[oc], requant_shift[oc]) + 512;
                if (idx < 0) idx = 0;
                if (idx > 1023) idx = 1023;
                const int8_t ref = silu_lut[idx];
                const int8_t got = get_lane_i8(output[(y * out_dim + x) * oc_tiles + oc / GEMM_OC_LANES],
                                               oc % GEMM_OC_LANES);
                if (got != ref) {
                    std::cerr << "[FAIL] " << name << " oc=" << oc << " y=" << y << " x=" << x
                              << " expected=" << (int)ref << " got=" << (int)got << "\n";
                    return false;
                }
            }
        }
    }

    std::cout << "[PASS] " << name << " (" << ic << "->" << oc_num
              << ", " << in_dim << "x" << in_dim << " -> " << out_dim << "x" << out_dim << ")\n";
    return true;
}

int main() {
    //                      in_dim, out_dim,  ic,  oc
    const Conv3x3Cfg l0   = {   320,     160,   3,  16};
    const Conv3x3Cfg l1   = {   160,      80,  16,  32};
    const Conv3x3Cfg wide = {    80,      40, 128, 128};
    const Conv3x3Cfg odd  = {    30,      15,  20,  40};

    if (test_conv3x3_layer("L0.Conv (SiLU INT8)", l0, -4) &&
        test_conv3x3_layer("L1 shape", l1, -4) &&
        test_conv3x3_layer("Max channels", wide, -4) &&
        test_conv3x3_layer("Odd sizes", odd, -4)) {
        std::cout << "\nALL CONV3X3 BLOCK TESTS PASSED (0-LSB mismatch)!\n";
        return 0;
    }
    return 1;
}
