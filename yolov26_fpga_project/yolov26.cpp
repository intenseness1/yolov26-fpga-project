#include <cstdint>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <vector>
#include <array>
#include <chrono>
#include <ap_int.h>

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

void conv1(data_int8_t input[3][640][640], data_int8_t weights[16][3][3][3],
                acc_int32_t output[16][320][320]) {

#pragma HLS ARRAY_PARTITION factor=4 variable=input cyclic
#pragma HLS ARRAY_PARTITION factor=4 variable=weights cyclic

data_t Tr = 32, Tc = 32, Tm = 4, Tn = 1, S = 2, R = 320, C = 320, M = 16, N = 3, K = 3;

    for(int row=0; row<R; row+=Tr) {
        for(int col=0; col<C; col+=Tc) {
            for(int to=0; to<M; to+=Tm) {
                for(int ti=0; ti<N; ti+=Tn) {
                    for(int i=0; i<K; i++) {
                        for(int j=0; j<K; j++) {
                            for(int trr=row; trr<min_of_sum(row, Tr, R); trr++) {
                                for(int tcc=col; tcc<min_of_sum(col, Tc, C); tcc++) {
#pragma HLS PIPELINE II=1
                                    for(int too=to; too<min_of_sum(to, Tm, M); too++) {
#pragma HLS UNROLL factor=4
                                        for(int tii=ti; tii<min_of_sum(ti, Tn, N); tii++) {
#pragma HLS UNROLL factor=4
                                            if ((S*trr+i) < 640 && (S*tcc+j) < 640) {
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
}