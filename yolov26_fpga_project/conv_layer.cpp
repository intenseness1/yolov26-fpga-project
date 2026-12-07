#include "epilogue_int8.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>

// Host stand-ins for the ap_int types used in conv_layer.cpp
typedef int8_t  data_int8_t;
typedef int32_t acc_int32_t;   // width >= 16 + ceil(log2(N))
typedef int16_t data_t;        // loop bounds
typedef int32_t sum_t;         // a+b of two data_t values

constexpr int8_t IC          = 3;
constexpr int8_t OC          = 16;
constexpr int16_t IN_DIM     = 640;
constexpr int16_t OUT_DIM    = 320;
constexpr int8_t KERNEL      = 3;
constexpr int8_t STRIDE      = 2;
constexpr int8_t TILE_FACTOR = 4;

constexpr int16_t TILES_PER_DIM = OUT_DIM / TILE_FACTOR;           // 80
constexpr int16_t NUM_TILES     = TILES_PER_DIM * TILES_PER_DIM;   // 6400

// Static storage: too large for the stack.
static data_int8_t input[IC][IN_DIM][IN_DIM];
static data_int8_t weights[OC][IC][KERNEL][KERNEL];
static int8_t      output[OC][OUT_DIM][OUT_DIM];

// ============================================================================
// Design Under Test: Conv3x3 -> Bias -> Requant -> SiLU (INT8)
// ============================================================================

sum_t min_of_sum(data_t a, data_t b, data_t c) {
#pragma HLS INLINE
    sum_t s = a + b;
    return std::min<sum_t>(s, c);   // explicit template arg required
}

// Convolution only, for the TILE_FACTOR x TILE_FACTOR output tile whose top-left pixel is
// (row, col): clears `acc_tile`, then accumulates raw int8 x int8 products.
template<uint32_t IC_NUM, uint32_t OC_NUM, uint32_t IN_IMG_SIZE, uint32_t OUT_IMG_SIZE, uint32_t KERNEL_SIZE, uint8_t STRIDE_NUM, uint8_t TILE_FACTOR>
void conv3x3_tile(data_int8_t input[IC_NUM][IN_IMG_SIZE][IN_IMG_SIZE], data_int8_t weights[OC_NUM][IC_NUM][KERNEL_SIZE][KERNEL_SIZE],
                  acc_int32_t acc_tile[OC_NUM][TILE_FACTOR][TILE_FACTOR], uint32_t row, uint32_t col, bool do_compute) {
// #pragma HLS INLINE off

// #pragma HLS ARRAY_PARTITION factor=TILE_FACTOR variable=input cyclic
// #pragma HLS ARRAY_PARTITION factor=TILE_FACTOR variable=weights cyclic

    if (!do_compute) {
        return;
    }

    data_t Tr = TILE_FACTOR, Tc = TILE_FACTOR, Tm = TILE_FACTOR, Tn = IC_NUM, S = STRIDE_NUM, R = OUT_IMG_SIZE, C = OUT_IMG_SIZE, M = OC_NUM, N = IC_NUM, K = KERNEL_SIZE;

    for(data_t too=0; too<M; too++) {
        for(data_t r=0; r<Tr; r++) {
            for(data_t c=0; c<Tc; c++) {
#pragma HLS PIPELINE II=1
                acc_tile[too][r][c] = 0;
            }
        }
    }

    for(data_t to=0; to<M; to+=Tm) {
        for(data_t ti=0; ti<N; ti+=Tn) {
            for(data_t i=0; i<K; i++) {
                const data_t trr_end = std::min<sum_t>(R, (IN_IMG_SIZE - 1 - i) / S + 1);  // S*trr + i < IN_IMG_SIZE
                for(data_t j=0; j<K; j++) {
                    const data_t tcc_end = std::min<sum_t>(C, (IN_IMG_SIZE - 1 - j) / S + 1);  // S*tcc + j < IN_IMG_SIZE
                    for(data_t trr=row; trr<min_of_sum(row, Tr, trr_end); trr++) {
// #pragma HLS UNROLL factor=TILE_FACTOR
                        for(data_t tcc=col; tcc<min_of_sum(col, Tc, tcc_end); tcc++) {
// #pragma HLS UNROLL factor=TILE_FACTOR
#pragma HLS PIPELINE II=1
                            for(data_t too=to; too<min_of_sum(to, Tm, M); too++) {
#pragma HLS UNROLL factor=TILE_FACTOR
                                for(data_t tii=ti; tii<min_of_sum(ti, Tn, N); tii++) {
#pragma HLS UNROLL factor=TILE_FACTOR
                                    acc_tile[too][trr-row][tcc-col] +=
                                        static_cast<data_t>(weights[too][tii][i][j] * input[tii][S*trr+i][S*tcc+j]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// Bias -> requant -> SiLU for one finished tile, all 16 channels of one pixel at a time.
template<uint32_t IC_NUM, uint32_t OC_NUM, uint32_t IN_IMG_SIZE, uint32_t OUT_IMG_SIZE, uint32_t KERNEL_SIZE, uint8_t STRIDE_NUM, uint8_t TILE_FACTOR>
void conv3x3_epilogue_tile(
    const acc_int32_t acc_tile[OC][TILE_FACTOR][TILE_FACTOR],
    const int32_t     bias_folded[OC],
    const uint16_t    requant_m[OC],
    const uint8_t     requant_shift[OC],
    const int8_t      silu_lut_banks[EPI_LUT_BANKS][EPI_SILU_LUT_SIZE],
    int8_t            output[OC][OUT_DIM][OUT_DIM],
    uint32_t          row,
    uint32_t          col,
    bool              do_drain
) {
#pragma HLS INLINE off

    if (!do_drain) {
        return;
    }

    for (uint8_t r = 0; r < TILE_FACTOR; ++r) {
        for (uint8_t c = 0; c < TILE_FACTOR; ++c) {
#pragma HLS PIPELINE II=1
            int32_t acc_pix[EPI_OC_LANES];
            int32_t biased[EPI_OC_LANES];
            int32_t shifted[EPI_OC_LANES];
            int8_t  y_act[EPI_OC_LANES];
#pragma HLS ARRAY_PARTITION variable=acc_pix complete
#pragma HLS ARRAY_PARTITION variable=biased complete
#pragma HLS ARRAY_PARTITION variable=shifted complete
#pragma HLS ARRAY_PARTITION variable=y_act complete

            for (uint8_t oc = 0; oc < EPI_OC_LANES; ++oc) {
#pragma HLS UNROLL factor=TILE_FACTOR
                acc_pix[oc] = acc_tile[oc][r][c];
            }

            epilogue_add_bias_16(acc_pix, bias_folded, biased);
            epilogue_requant_16(biased, requant_m, requant_shift, shifted);
            epilogue_silu_i8_16(shifted, silu_lut_banks, y_act);

            for (uint8_t oc = 0; oc < EPI_OC_LANES; ++oc) {
#pragma HLS UNROLL factor=TILE_FACTOR
                output[oc][row + r][col + c] = y_act[oc];
            }
        }
    }
}

// Ping-pong step: convolves `fill_tile` into one buffer while the epilogue
// drains the previously filled `drain_tile` from the other.
template<uint32_t IC_NUM, uint32_t OC_NUM, uint32_t IN_IMG_SIZE, uint32_t OUT_IMG_SIZE, uint32_t KERNEL_SIZE, uint8_t STRIDE_NUM, uint8_t TILE_FACTOR>
void conv3x3_pingpong_step(
    data_int8_t       input[IC][IN_DIM][IN_DIM],
    data_int8_t       weights[OC][IC][KERNEL][KERNEL],
    acc_int32_t       fill_buf[OC][TILE_FACTOR][TILE_FACTOR],
    const acc_int32_t drain_buf[OC][TILE_FACTOR][TILE_FACTOR],
    const int32_t     bias_folded[OC],
    const uint16_t    requant_m[OC],
    const uint8_t     requant_shift[OC],
    const int8_t      silu_lut_banks[EPI_LUT_BANKS][EPI_SILU_LUT_SIZE],
    int8_t            output[OC][OUT_DIM][OUT_DIM],
    uint16_t          fill_tile,
    uint16_t          drain_tile,
    bool              do_fill,
    bool              do_drain
) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW

    uint32_t fill_row_count = (fill_tile / TILES_PER_DIM) * TILE_FACTOR;
    uint32_t fill_col_count = (fill_tile % TILES_PER_DIM) * TILE_FACTOR;
    uint32_t drain_row_count = (drain_tile / TILES_PER_DIM) * TILE_FACTOR;
    uint32_t drain_col_count = (drain_tile % TILES_PER_DIM) * TILE_FACTOR;


    conv3x3_tile<IC, OC, IN_DIM, OUT_DIM, KERNEL, STRIDE, TILE_FACTOR>(
        input, weights, fill_buf,
        fill_row_count,
        fill_col_count,
        do_fill
    );
    conv3x3_epilogue_tile<IC, OC, IN_DIM, OUT_DIM, KERNEL, STRIDE, TILE_FACTOR>(
        drain_buf, bias_folded, requant_m, requant_shift, silu_lut_banks, output,
        drain_row_count,
        drain_col_count,
        do_drain
    );
}

// Full conv3x3 block: int8 activations in, int8 activations out.
void conv3x3_silu(
    data_int8_t    input[IC][IN_DIM][IN_DIM],
    data_int8_t    weights[OC][IC][KERNEL][KERNEL],
    const int32_t  bias_folded[OC],
    const uint16_t requant_m[OC],
    const uint8_t  requant_shift[OC],
    const int8_t   silu_lut[EPI_SILU_LUT_SIZE],
    int8_t         output[OC][OUT_DIM][OUT_DIM]
) {
    int8_t silu_lut_banks[EPI_LUT_BANKS][EPI_SILU_LUT_SIZE];
#pragma HLS ARRAY_PARTITION variable=silu_lut_banks complete dim=1
    epilogue_load_silu_lut(silu_lut, silu_lut_banks);

    // Ping-pong accumulators: one output tile each, dim 1 = the 16 epilogue lanes.
    acc_int32_t acc_buf0[OC][TILE_FACTOR][TILE_FACTOR];
    acc_int32_t acc_buf1[OC][TILE_FACTOR][TILE_FACTOR];
#pragma HLS ARRAY_PARTITION variable=acc_buf0 complete dim=1
#pragma HLS ARRAY_PARTITION variable=acc_buf1 complete dim=1

    //   t == 0           : convolve tile 0 into acc_buf0
    //   1..NUM_TILES - 1 : convolve tile t while draining tile t - 1
    //   t == NUM_TILES   : drain the final tile
    for (uint16_t t = 0; t <= NUM_TILES; ++t) {
        const bool do_fill    = (t < NUM_TILES);
        const bool do_drain   = (t > 0);
        const uint16_t  drain_tile = do_drain ? t - 1 : 0;

        if (t & 1) {
            conv3x3_pingpong_step<IC, OC, IN_DIM, OUT_DIM, KERNEL, STRIDE, TILE_FACTOR>(
                input, weights, acc_buf1, acc_buf0,
                bias_folded, requant_m, requant_shift, silu_lut_banks, output,
                t, drain_tile, do_fill, do_drain
            );
        } else {
            conv3x3_pingpong_step<IC, OC, IN_DIM, OUT_DIM, KERNEL, STRIDE, TILE_FACTOR>(
                input, weights, acc_buf0, acc_buf1,
                bias_folded, requant_m, requant_shift, silu_lut_banks, output,
                t, drain_tile, do_fill, do_drain
            );
        }
    }
}