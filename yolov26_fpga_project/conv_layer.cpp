#include <cstdint>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <vector>
#include <array>
#include <chrono>
#include <epilogue_int8.h>

// for layers data values
typedef ap_int<8>  data_int8_t;
typedef ap_int<32> acc_int32_t;   // width ≥ 16 + ceil(log2(N))

// for int minimum comparison
typedef ap_int<16> data_t;
typedef ap_int<17> sum_t;   // a+b widens to 17 bits

// Static storage: ~11 MB total, too large for the stack.
static data_int8_t input[3][640][640];
static data_int8_t weights[16][3][3][3];
static acc_int32_t output[16][320][320];

sum_t min_of_sum(data_t a, data_t b, data_t c) {
#pragma HLS INLINE
    sum_t s = a + b;
    return std::min<sum_t>(s, c);   // explicit template arg required
}

template<uint32_t IC_NUM, uint32_t OC_NUM, uint32_t IN_IMG_SIZE, uint32_t OUT_IMG_SIZE, uint32_t KERNEL_SIZE, uint8_t STRIDE, uint8_t FACTOR> 
void conv3x3_block(data_int8_t input[IC_NUM][IN_IMG_SIZE][IN_IMG_SIZE], data_int8_t weights[OC_NUM][IC_NUM][KERNEL_SIZE][KERNEL_SIZE],
                acc_int32_t output[OC_NUM][OUT_IMG_SIZE][OUT_IMG_SIZE]) {

#pragma HLS ARRAY_PARTITION factor=FACTOR variable=input cyclic
#pragma HLS ARRAY_PARTITION factor=FACTOR variable=weights cyclic

data_t Tr = FACTOR, Tc = FACTOR, Tm = FACTOR, Tn = IC_NUM, S = STRIDE, R = OUT_IMG_SIZE, C = OUT_IMG_SIZE, M = OC_NUM, N = IC_NUM, K = KERNEL_SIZE;

    for(int row=0; row<R; row+=Tr) {
        for(int col=0; col<C; col+=Tc) {
            for(int to=0; to<M; to+=Tm) {
                for(int ti=0; ti<N; ti+=Tn) {
                    for(int i=0; i<K; i++) {
                        const int trr_end = std::min<sum_t>(R, (IN_IMG_SIZE - 1 - i) / S + 1);  // S*trr + i <= IN_IMG_SIZE
                        for(int j=0; j<K; j++) {
                            const int tcc_end = std::min<sum_t>(C, (IN_IMG_SIZE - 1 - j) / S + 1);  // S*tcc + j <= IN_IMG_SIZE
                            for(int trr=row; trr<min_of_sum(row, Tr, trr_end); trr++) {
#pragma HLS UNROLL factor=FACTOR
                                for(int tcc=col; tcc<min_of_sum(col, Tc, tcc_end); tcc++) {
#pragma HLS UNROLL factor=FACTOR
#pragma HLS PIPELINE II=1
                                    for(int too=to; too<min_of_sum(to, Tm, M); too++) {
#pragma HLS UNROLL factor=FACTOR
                                        for(int tii=ti; tii<min_of_sum(ti, Tn, N); tii++) {
#pragma HLS UNROLL
                                            output[too][trr][tcc] += 
                                            (data_t) (weights[too][tii][i][j] * input[tii][S*trr+i][S*tcc+j]);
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

void conv1(
    data_int8_t             input[3][640][640], 
    data_int8_t             weights[16][3][3][3],
    data_int8_t             output[16][320][320],
    const int8_t            silu_lut[EPI_SILU_LUT_SIZE],
) {

    data_int8_t silu_lut_banks[EPI_LUT_BANKS][EPI_SILU_LUT_SIZE];
    #pragma HLS ARRAY_PARTITION variable=silu_lut_banks complete dim=1

    acc_int32_t conv_output[16][320][320];

    epilogue_load_silu_lut(silu_lut, silu_lut_banks);

    // Bind tiny 32-deep x 128-bit weight banks to LUTRAM to save 128 BRAM_18Ks
    word128_t weight_buf0[GEMM_OC_LANES][GEMM_MAX_IC_BLKS];
    word128_t weight_buf1[GEMM_OC_LANES][GEMM_MAX_IC_BLKS];
    #pragma HLS ARRAY_PARTITION variable=weight_buf0 complete dim=1
    #pragma HLS ARRAY_PARTITION variable=weight_buf1 complete dim=1
    #pragma HLS BIND_STORAGE variable=weight_buf0 type=ram_s2p impl=lutram
    #pragma HLS BIND_STORAGE variable=weight_buf1 type=ram_s2p impl=lutram

    conv3x3_block<3, 16, 640, 320, 3, 2, 4>(input, weights, output);
}