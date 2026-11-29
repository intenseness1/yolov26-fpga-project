#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <vector>
#include <array>
#include <chrono>

// Static storage: ~11 MB total, too large for the stack.
static int8_t input[3][640][640];
static int8_t weights[16][3][3][3];
static int8_t output[16][320][320];

uint32_t min_of_sum(uint16_t a, uint16_t b, uint16_t c) {
// #pragma HLS INLINE
    uint32_t s = a + b;
    return std::min<uint32_t>(s, c);   // explicit template arg required
}

#define SHIFT 1

// template<int SHIFT>   // SHIFT >= 1
int8_t requant_pow2(int8_t acc) {
// #pragma HLS INLINE
    int32_t r = (acc + ((int32_t(1)) << (SHIFT - 1))) >> SHIFT;  // round half up; >> is arithmetic on signed ap_int
    if (r > 127)       r = 127;
    else if (r < -128) r = -128;
    return (int8_t)r;
}

int8_t requant_mult(int8_t acc, uint16_t M) {
// #pragma HLS INLINE
    int64_t p = (int64_t)(acc) * M;
    int64_t r = (p + ((int64_t(1)) << (SHIFT - 1))) >> SHIFT;
    if (r > 127)       r = 127;
    else if (r < -128) r = -128;
    return (int8_t)r;
}

void conv1(int8_t input[3][640][640], int8_t weights[16][3][3][3],
                int8_t output[16][320][320]) {

// #pragma HLS ARRAY_PARTITION factor=4 variable=input cyclic
// #pragma HLS ARRAY_PARTITION factor=4 variable=weights cyclic

const uint32_t Tr = 32, Tc = 32, Tm = 4, Tn = 1, S = 2, R = 320, C = 320, M = 16, N = 3, K = 3;

    for(uint16_t row=0; row<R; row+=Tr) { // output rows
        for(uint16_t col=0; col<C; col+=Tc) { // output cols
            for(uint16_t to=0; to<M; to+=Tm) { // output channels
                for(uint16_t ti=0; ti<N; ti+=Tn) { // input channels
                    for(uint16_t i=0; i<K; i++) { // kernel sizing
                        const uint16_t trr_end = std::min(R, (640 - 1 - i) / S + 1);  // S*trr + i <= 639
                        for(uint16_t j=0; j<K; j++) {
                            const uint16_t tcc_end = std::min(C, (640 - 1 - j) / S + 1);  // S*tcc + j <= 639
                            for(uint16_t trr=row; trr<min_of_sum(row, Tr, trr_end); trr++) {
                                for(uint16_t tcc=col; tcc<min_of_sum(col, Tc, tcc_end); tcc++) {
// #pragma HLS PIPELINE II=1
                                    for(uint16_t too=to; too<min_of_sum(to, Tm, M); too++) {
// #pragma HLS UNROLL factor=4
                                        for(uint16_t tii=ti; tii<min_of_sum(ti, Tn, N); tii++) {
// #pragma HLS UNROLL factor=4
                                            // if ((S*trr+i) < 640 && (S*tcc+j) < 640) {
                                                output[too][trr][tcc] += 
                                                requant_pow2(weights[too][tii][i][j] * input[tii][S*trr+i][S*tcc+j]);
                                                // requant_mult(weights[too][tii][i][j] * input[tii][S*trr+i][S*tcc+j], N);
                                            // }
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

// conv1 semantics under test (no padding, no bias, no activation, no kernel flip, accumulates with +=):
//   output[too][trr][tcc] += weights[too][tii][i][j] * input[tii][S*trr + i][S*tcc + j]
// S = 2 (stride), K = 3 (kernel), too in [0,16), tii in [0,3), i,j in [0,K).
// trr, tcc are OUTPUT row/col indices. Valid range: S*trr + K - 1 <= 639  ->  trr in [0, 318].

constexpr int S = 2;
constexpr int K = 3;
constexpr int IN_DIM = 640;
constexpr int CHECK_DIM = (IN_DIM - K) / S + 2;  // 320. Output index 319 would read input row/col 640 (out of bounds).

// Accuracy criteria for int8 results.
constexpr int    ABS_TOL = 8;            // an element "matches" if |got - expected| <= ABS_TOL
constexpr double MIN_MATCH_PCT = 90.0;   // an example passes if matching elements >= this percent

static int sat8(int v) { return v > 127 ? 127 : (v < -128 ? -128 : v); }

// Number of in-bounds taps along one dimension for output index r.
static int taps(int r) {
    int n = 0;
    for (int i = 0; i < K; i++)
        if (S * r + i < IN_DIM) n++;
    return n;
}

// Position-dependent int8 pattern in [-127, 127].
static int8_t in_val(int c, int y, int x) {
    return (int8_t)(((y * 7 + x * 13 + c * 29) % 255) - 127);
}

template <typename F>
static int check(const char* name, F expected) {
    long total = 0, match = 0;
    int max_err = 0, shown = 0;
    for (int f = 0; f < 16; f++)
        for (int y = 0; y < CHECK_DIM; y++)
            for (int x = 0; x < CHECK_DIM; x++) {
                int e = sat8(expected(f, y, x));
                int g = output[f][y][x];
                int err = std::abs(g - e);
                if (err > max_err) max_err = err;
                total++;
                if (err <= ABS_TOL) {
                    match++;
                } else if (shown < 5) {
                    printf("  %s mismatch at [%d][%d][%d]: got %d, expected %d\n", name, f, y, x, g, e);
                    shown++;
                }
            }
    double pct = 100.0 * (double)match / (double)total;
    bool ok = pct >= MIN_MATCH_PCT;
    printf("%s: %s (match %.3f%% [%ld/%ld], threshold %.1f%%, abs tol %d, max abs err %d)\n",
           name, ok ? "PASS" : "FAIL", pct, match, total, MIN_MATCH_PCT, ABS_TOL, max_err);
    return ok ? 0 : 1;
}

int main() {
    int fails = 0;

    // Example 1: all-ones input and weights.
    // output = 3 channels * taps(r) * taps(c): 27 normally, 18 on row/col 319, 12 at [319][319].
    for (int c = 0; c < 3; c++)
        for (int y = 0; y < IN_DIM; y++)
            for (int x = 0; x < IN_DIM; x++) input[c][y][x] = 1;
    for (int f = 0; f < 16; f++)
        for (int c = 0; c < 3; c++)
            for (int i = 0; i < K; i++)
                for (int j = 0; j < K; j++) weights[f][c][i][j] = 1;
    memset(output, 0, sizeof(output));  // required: conv1 accumulates with +=
    conv1(input, weights, output);
    fails += check("example1", [](int, int r, int c) { return 3 * taps(r) * taps(c); });

    // Example 2: input[c] = c+1 (constant per channel), weights[f] = (f % 3) - 1 in {-1, 0, 1}.
    // output = w_f * (1+2+3) * taps(r) * taps(c) = 6*w_f*taps(r)*taps(c); max magnitude 54, fits int8.
    for (int c = 0; c < 3; c++)
        for (int y = 0; y < IN_DIM; y++)
            for (int x = 0; x < IN_DIM; x++) input[c][y][x] = (int8_t)(c + 1);
    for (int f = 0; f < 16; f++)
        for (int c = 0; c < 3; c++)
            for (int i = 0; i < K; i++)
                for (int j = 0; j < K; j++) weights[f][c][i][j] = (int8_t)((f % 3) - 1);
    memset(output, 0, sizeof(output));
    conv1(input, weights, output);
    fails += check("example2", [](int f, int r, int c) { return 6 * ((f % 3) - 1) * taps(r) * taps(c); });

    // Example 3: position-dependent int8 input, single nonzero tap weights[f][f][1][2] = 1 for f < 3.
    // Verifies stride, channel indexing, i (row) vs j (col) orientation, and edge handling:
    // output[f][r][c] = input[f][S*r+1][S*c+2] if in bounds, else 0 (col 640 at c = 319 is out of bounds).
    for (int c = 0; c < 3; c++)
        for (int y = 0; y < IN_DIM; y++)
            for (int x = 0; x < IN_DIM; x++) input[c][y][x] = in_val(c, y, x);
    memset(weights, 0, sizeof(weights));
    for (int f = 0; f < 3; f++) weights[f][f][1][2] = 1;
    memset(output, 0, sizeof(output));
    conv1(input, weights, output);
    fails += check("example3", [](int f, int r, int c) -> int {
        if (f >= 3) return 0;
        int iy = S * r + 1, ix = S * c + 2;
        if (iy >= IN_DIM || ix >= IN_DIM) return 0;
        return in_val(f, iy, ix);
    });

    printf("%s\n", fails ? "OVERALL: FAIL" : "OVERALL: PASS");
    return fails ? 1 : 0;
}