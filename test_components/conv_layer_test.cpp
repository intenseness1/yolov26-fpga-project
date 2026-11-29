#include "../yolov26_fpga_project/gemm_engine/epilogue_int8.h"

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
// #pragma HLS INLINE
    sum_t s = a + b;
    return std::min<sum_t>(s, c);   // explicit template arg required
}

// Convolution only: accumulates raw int8 x int8 products into `output` (+=).
template<uint32_t IC_NUM, uint32_t OC_NUM, uint32_t IN_IMG_SIZE, uint32_t OUT_IMG_SIZE, uint32_t KERNEL_SIZE, uint8_t STRIDE_NUM, uint8_t FACTOR>
void conv3x3_block(data_int8_t input[IC_NUM][IN_IMG_SIZE][IN_IMG_SIZE], data_int8_t weights[OC_NUM][IC_NUM][KERNEL_SIZE][KERNEL_SIZE],
                   acc_int32_t output[OC_NUM][OUT_IMG_SIZE][OUT_IMG_SIZE]) {

// #pragma HLS ARRAY_PARTITION factor=FACTOR variable=input cyclic
// #pragma HLS ARRAY_PARTITION factor=FACTOR variable=weights cyclic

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
// #pragma HLS UNROLL factor=FACTOR
                                for(int tcc=col; tcc<min_of_sum(col, Tc, tcc_end); tcc++) {
// #pragma HLS UNROLL factor=FACTOR
// #pragma HLS PIPELINE II=1
                                    for(int too=to; too<min_of_sum(to, Tm, M); too++) {
// #pragma HLS UNROLL factor=FACTOR
                                        for(int tii=ti; tii<min_of_sum(ti, Tn, N); tii++) {
// #pragma HLS UNROLL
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
static void conv3x3_silu(
    data_int8_t    input[IC][IN_DIM][IN_DIM],
    data_int8_t    weights[OC][IC][KERNEL][KERNEL],
    const int32_t  bias_folded[OC],
    const uint16_t requant_m[OC],
    const uint8_t  requant_shift[OC],
    const int8_t   silu_lut[EPI_SILU_LUT_SIZE],
    int8_t         output[OC][OUT_DIM][OUT_DIM]
) {
    static acc_int32_t acc[OC][OUT_DIM][OUT_DIM];
    std::memset(acc, 0, sizeof(acc));  // conv3x3_block accumulates with +=

    conv3x3_block<IC, OC, IN_DIM, OUT_DIM, KERNEL, STRIDE, TILE_FACTOR>(input, weights, acc);

    for (int oc = 0; oc < OC; ++oc) {
        for (int y = 0; y < OUT_DIM; ++y) {
            for (int x = 0; x < OUT_DIM; ++x) {
// #pragma HLS PIPELINE II=1
                const int32_t biased  = epilogue_add_bias_lane(acc[oc][y][x], bias_folded[oc]);
                const int32_t shifted = epilogue_requant_lane(biased, requant_m[oc], requant_shift[oc]);
                output[oc][y][x] = epilogue_silu_i8_lane(shifted, silu_lut);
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
// Test: Conv3x3 + SiLU INT8 (3->16, 640x640 -> 320x320, stride 2)
// ============================================================================

static bool test_conv3x3_layer(const char* name, int8_t out_zp) {
    // Input pattern is indexed in pixel-then-channel order, as in the GEMM test.
    for (int y = 0; y < IN_DIM; ++y) {
        for (int x = 0; x < IN_DIM; ++x) {
            for (int c = 0; c < IC; ++c) {
                const size_t i = (static_cast<size_t>(y) * IN_DIM + x) * IC + c;
                input[c][y][x] = static_cast<int8_t>(((i * 29 + 7) % 255) - 127);
            }
        }
    }
    for (int oc = 0; oc < OC; ++oc) {
        for (int c = 0; c < IC; ++c) {
            for (int ky = 0; ky < KERNEL; ++ky) {
                for (int kx = 0; kx < KERNEL; ++kx) {
                    const size_t i = ((static_cast<size_t>(oc) * IC + c) * KERNEL + ky) * KERNEL + kx;
                    weights[oc][c][ky][kx] = static_cast<int8_t>(((i * 43 + 11) % 255) - 127);
                }
            }
        }
    }

    int32_t  bias_folded[OC];
    uint16_t requant_m[OC];
    uint8_t  requant_shift[OC];
    for (int c = 0; c < OC; ++c) {
        bias_folded[c]   = static_cast<int32_t>(((c * 131 + 17) % 2001) - 1000);
        requant_m[c]     = static_cast<uint16_t>(18000 + (c * 197) % 30000);
        requant_shift[c] = 22;
    }

    int8_t silu_lut[EPI_SILU_LUT_SIZE];
    build_silu_lut(silu_lut, out_zp);

    conv3x3_silu(input, weights, bias_folded, requant_m, requant_shift, silu_lut, output);

    // Bit-exact comparison
    for (int oc = 0; oc < OC; ++oc) {
        for (int y = 0; y < OUT_DIM; ++y) {
            for (int x = 0; x < OUT_DIM; ++x) {
                int32_t acc = 0;
                for (int c = 0; c < IC; ++c) {
                    for (int ky = 0; ky < KERNEL; ++ky) {
                        for (int kx = 0; kx < KERNEL; ++kx) {
                            const int iy = STRIDE * y + ky;
                            const int ix = STRIDE * x + kx;
                            // Taps past the bottom/right edge contribute nothing.
                            if (iy < IN_DIM && ix < IN_DIM) {
                                acc += static_cast<int32_t>(input[c][iy][ix])
                                     * static_cast<int32_t>(weights[oc][c][ky][kx]);
                            }
                        }
                    }
                }

                int32_t idx = ref_requant(acc, bias_folded[oc], requant_m[oc], requant_shift[oc]) + 512;
                if (idx < 0) idx = 0;
                if (idx > 1023) idx = 1023;
                const int8_t ref = silu_lut[idx];
                const int8_t got = output[oc][y][x];
                if (got != ref) {
                    std::cerr << "[FAIL] " << name << " oc=" << oc << " y=" << y << " x=" << x
                              << " expected=" << (int)ref << " got=" << (int)got << "\n";
                    return false;
                }
            }
        }
    }

    std::cout << "[PASS] " << name << " (" << IC << "->" << OC
              << ", " << IN_DIM << "x" << IN_DIM << " -> " << OUT_DIM << "x" << OUT_DIM << ")\n";
    return true;
}

int main() {
    if (test_conv3x3_layer("L0.Conv (SiLU INT8)", -4)) {
        std::cout << "\nALL CONV3X3 BLOCK TESTS PASSED (0-LSB mismatch)!\n";
        return 0;
    }
    return 1;
}