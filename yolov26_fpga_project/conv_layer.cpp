#include "./gemm_engine/epilogue_int8.h"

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

constexpr int IC          = 3;
constexpr int OC          = 16;
constexpr int IN_DIM      = 640;
constexpr int OUT_DIM     = 320;
constexpr int KERNEL      = 3;
constexpr int STRIDE      = 2;
constexpr int TILE_FACTOR = 4;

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

// Convolution only: accumulates raw int8 x int8 products into `output` (+=).
template<uint32_t IC_NUM, uint32_t OC_NUM, uint32_t IN_IMG_SIZE, uint32_t OUT_IMG_SIZE, uint32_t KERNEL_SIZE, uint8_t STRIDE_NUM, uint8_t FACTOR>
void conv3x3_block(data_int8_t input[IC_NUM][IN_IMG_SIZE][IN_IMG_SIZE], data_int8_t weights[OC_NUM][IC_NUM][KERNEL_SIZE][KERNEL_SIZE],
                   acc_int32_t output[OC_NUM][OUT_IMG_SIZE][OUT_IMG_SIZE]) {

#pragma HLS ARRAY_PARTITION variable=input complete
#pragma HLS ARRAY_PARTITION variable=weights complete

    data_t Tr = FACTOR, Tc = FACTOR, Tm = FACTOR, Tn = IC_NUM, S = STRIDE_NUM, R = OUT_IMG_SIZE, C = OUT_IMG_SIZE, M = OC_NUM, N = IC_NUM, K = KERNEL_SIZE;

    for(int row=0; row<R; row+=Tr) {
        for(int col=0; col<C; col+=Tc) {
            for(int to=0; to<M; to+=Tm) {
                for(int ti=0; ti<N; ti+=Tn) {
                    for(int i=0; i<K; i++) {
                        const int trr_end = std::min<sum_t>(R, (IN_IMG_SIZE - 1 - i) / S + 1);  // S*trr + i < IN_IMG_SIZE
                        for(int j=0; j<K; j++) {
                            const int tcc_end = std::min<sum_t>(C, (IN_IMG_SIZE - 1 - j) / S + 1);  // S*tcc + j < IN_IMG_SIZE
                            for(int trr=row; trr<min_of_sum(row, Tr, trr_end); trr++) {
#pragma HLS UNROLL factor=FACTOR
                                for(int tcc=col; tcc<min_of_sum(col, Tc, tcc_end); tcc++) {
#pragma HLS UNROLL factor=FACTOR
#pragma HLS PIPELINE II=2
                                    for(int too=to; too<min_of_sum(to, Tm, M); too++) {
#pragma HLS UNROLL factor=FACTOR
                                        for(int tii=ti; tii<min_of_sum(ti, Tn, N); tii++) {
#pragma HLS UNROLL
                                            output[too][trr][tcc] +=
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
    }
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
    static acc_int32_t acc[OC][OUT_DIM][OUT_DIM];
    #pragma HLS ARRAY_PARTITION variable=acc cyclic factor=TILE_FACTOR dim=1
    // #pragma HLS BIND_STORAGE variable=acc type=ram_s2p impl=lutram

    conv3x3_block<IC, OC, IN_DIM, OUT_DIM, KERNEL, STRIDE, TILE_FACTOR>(input, weights, acc);

    for (int oc = 0; oc < OC; ++oc) {
        for (int y = 0; y < OUT_DIM; ++y) {
            for (int x = 0; x < OUT_DIM; ++x) {
#pragma HLS PIPELINE II=2
                const int32_t biased  = epilogue_add_bias_lane(acc[oc][y][x], bias_folded[oc]);
                const int32_t shifted = epilogue_requant_lane(biased, requant_m[oc], requant_shift[oc]);
                output[oc][y][x] = epilogue_silu_i8_lane(shifted, silu_lut);
            }
        }
    }
}