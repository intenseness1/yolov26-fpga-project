#ifndef C3K2_QUANT_H
#define C3K2_QUANT_H
 
// HOST-ONLY. Never synthesized. Used by the testbench to:
//   1) run the original float C3k2 as a reference and record activation ranges (calibration)
//   2) turn float weights into the int8 parameters that c3k2() and the 1x1 engine consume
//
// Scheme: symmetric int8 (zero point 0), weights per output channel, activations per tensor.
// Scales that must be tied (so the hardware needs no rescaling):
//   * Bottleneck output scale == its input scale   (plain saturating int8 add for the skip)
//   * cv1 output, every Bottleneck output, and the concat share one scale s.c
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
 
#include "c3k2.h"
 
// ---------------------------------------------------------------------------------
// Float model (your original C3k2 weights struct, BN already folded)
// ---------------------------------------------------------------------------------
struct C3k2Weights {
    float cv1_w[2 * CH][C1];
    float cv1_b[2 * CH];
 
    float bottleneck_cv1_w[NUM_BLOCKS][CH / 2][CH][3][3];
    float bottleneck_cv1_b[NUM_BLOCKS][CH / 2];
 
    float bottleneck_cv2_w[NUM_BLOCKS][CH][CH / 2][3][3];
    float bottleneck_cv2_b[NUM_BLOCKS][CH];
 
    float cv2_w[C2][(2 + NUM_BLOCKS) * CH];
    float cv2_b[C2];
};
 
// Largest |value| seen at each point of the network while running calibration inputs.
struct CalibStats {
    float x_max;
    float cv1_pre, cv1_out;
    float bn_c1_pre[NUM_BLOCKS], bn_c1_out[NUM_BLOCKS];
    float bn_c2_pre[NUM_BLOCKS], bn_c2_out[NUM_BLOCKS];
    float bn_out[NUM_BLOCKS];
    float cv2_pre, cv2_out;
};
 
static inline float f_silu(float x) { return x / (1.0f + std::exp(-x)); }
static inline void upd(float &m, float v) { m = std::max(m, std::fabs(v)); }
 
template<int IN_CH, int OUT_CH>
static void f_conv1x1(const float in[IMG_H][IMG_W][IN_CH], float out[IMG_H][IMG_W][OUT_CH],
                      const float w[OUT_CH][IN_CH], const float b[OUT_CH],
                      float &pre_max, float &out_max) {
    for (int y = 0; y < IMG_H; ++y)
        for (int x = 0; x < IMG_W; ++x)
            for (int oc = 0; oc < OUT_CH; ++oc) {
                float acc = b[oc];
                for (int ic = 0; ic < IN_CH; ++ic) acc += in[y][x][ic] * w[oc][ic];
                upd(pre_max, acc);
                out[y][x][oc] = f_silu(acc);
                upd(out_max, out[y][x][oc]);
            }
}
 
template<int IN_CH, int OUT_CH>
static void f_conv3x3(const float in[IMG_H][IMG_W][IN_CH], float out[IMG_H][IMG_W][OUT_CH],
                      const float w[OUT_CH][IN_CH][3][3], const float b[OUT_CH],
                      float &pre_max, float &out_max) {
    for (int y = 0; y < IMG_H; ++y)
        for (int x = 0; x < IMG_W; ++x)
            for (int oc = 0; oc < OUT_CH; ++oc) {
                float acc = b[oc];
                for (int ic = 0; ic < IN_CH; ++ic)
                    for (int ky = 0; ky < 3; ++ky)
                        for (int kx = 0; kx < 3; ++kx) {
                            const int iy = y + ky - 1, ix = x + kx - 1;
                            if (iy >= 0 && iy < IMG_H && ix >= 0 && ix < IMG_W)
                                acc += in[iy][ix][ic] * w[oc][ic][ky][kx];
                        }
                upd(pre_max, acc);
                out[y][x][oc] = f_silu(acc);
                upd(out_max, out[y][x][oc]);
            }
}
 
// Float C3k2 (same structure as the hardware code). If st is given, records ranges into it.
static void float_c3k2(const float input[IMG_H][IMG_W][C1], float output[IMG_H][IMG_W][C2],
                       const C3k2Weights &w, CalibStats *st) {
    static CalibStats dummy;
    CalibStats &s = st ? *st : dummy;
 
    static float projected[IMG_H][IMG_W][2 * CH];
    static float current[IMG_H][IMG_W][CH];
    static float next[IMG_H][IMG_W][CH];
    static float hidden[IMG_H][IMG_W][CH / 2];
    static float transformed[IMG_H][IMG_W][CH];
    static float concatenated[IMG_H][IMG_W][(2 + NUM_BLOCKS) * CH];
 
    for (int y = 0; y < IMG_H; ++y)
        for (int x = 0; x < IMG_W; ++x)
            for (int c = 0; c < C1; ++c) upd(s.x_max, input[y][x][c]);
 
    f_conv1x1<C1, 2 * CH>(input, projected, w.cv1_w, w.cv1_b, s.cv1_pre, s.cv1_out);
 
    for (int y = 0; y < IMG_H; ++y)
        for (int x = 0; x < IMG_W; ++x)
            for (int c = 0; c < CH; ++c) {
                current[y][x][c] = projected[y][x][CH + c];
                concatenated[y][x][c] = projected[y][x][c];
                concatenated[y][x][CH + c] = projected[y][x][CH + c];
            }
 
    for (int n = 0; n < NUM_BLOCKS; ++n) {
        f_conv3x3<CH, CH / 2>(current, hidden, w.bottleneck_cv1_w[n], w.bottleneck_cv1_b[n],
                              s.bn_c1_pre[n], s.bn_c1_out[n]);
        f_conv3x3<CH / 2, CH>(hidden, transformed, w.bottleneck_cv2_w[n], w.bottleneck_cv2_b[n],
                              s.bn_c2_pre[n], s.bn_c2_out[n]);
        for (int y = 0; y < IMG_H; ++y)
            for (int x = 0; x < IMG_W; ++x)
                for (int c = 0; c < CH; ++c) {
                    next[y][x][c] = current[y][x][c] + transformed[y][x][c];
                    upd(s.bn_out[n], next[y][x][c]);
                    current[y][x][c] = next[y][x][c];
                    concatenated[y][x][(2 + n) * CH + c] = next[y][x][c];
                }
    }
 
    f_conv1x1<(2 + NUM_BLOCKS) * CH, C2>(concatenated, output, w.cv2_w, w.cv2_b,
                                         s.cv2_pre, s.cv2_out);
}
 
// ---------------------------------------------------------------------------------
// Quantizer
// ---------------------------------------------------------------------------------
struct C3k2Scales {
    float x;  // input scale:  int8 = round(float / x)
    float c;  // scale shared by cv1 output, bottleneck outputs and the concat
    float o;  // output scale: float = int8 * o
};
 
// r = m / 2^shift with m uint16 and shift <= 31 (the engine masks shift to 5 bits).
static void make_mult(double r, uint16_t &m, uint8_t &shift) {
    if (!(r > 0.0)) { m = 0; shift = 0; return; }
    int e;
    std::frexp(r, &e);               // r = f * 2^e, f in [0.5, 1)
    int s = 16 - e;                  // puts m in [32768, 65535]
    if (s > 31) s = 31;
    if (s < 0) s = 0;
    double mm = std::round(r * std::ldexp(1.0, s));
    if (mm > 65535.0) {
        std::printf("warning: requant multiplier saturated (r = %g)\n", r);
        mm = 65535.0;
    }
    m = static_cast<uint16_t>(mm);
    shift = static_cast<uint8_t>(s);
}
 
// Per-output-channel symmetric int8 weights. w is [oc][fan_in], flattened.
static void quant_weights(const float *w, int oc, int fan_in, int8_t *wq, float *sw) {
    for (int o = 0; o < oc; ++o) {
        float mx = 0.0f;
        for (int k = 0; k < fan_in; ++k) mx = std::max(mx, std::fabs(w[o * fan_in + k]));
        sw[o] = std::max(mx, 1e-8f) / 127.0f;
        for (int k = 0; k < fan_in; ++k) {
            long v = std::lround(w[o * fan_in + k] / sw[o]);
            wq[o * fan_in + k] = static_cast<int8_t>(std::max(-127L, std::min(127L, v)));
        }
    }
}
 
// Bias, requant (m, shift) and SiLU table of one conv.
//   s_in  : scale of the input tensor        s_pre : scale of the requantized pre-activation
//   s_out : scale of the output tensor
// The pre-activation is a signed 10-bit value (the table is indexed by pre + 512).
static void fill_epi(const float *bias, const float *sw, int oc, float s_in, float s_pre,
                     float s_out, int32_t *bq, uint16_t *m, uint8_t *sh, int8_t *lut) {
    for (int o = 0; o < oc; ++o) {
        long b = std::lround(bias[o] / (s_in * sw[o]));
        bq[o] = static_cast<int32_t>(std::max(-2147483647L, std::min(2147483647L, b)));
        make_mult(static_cast<double>(s_in) * sw[o] / s_pre, m[o], sh[o]);
    }
    for (int i = 0; i < EPI_SILU_LUT_SIZE; ++i) {
        const float pre = static_cast<float>(i - EPI_SILU_LUT_SIZE / 2) * s_pre;
        long v = std::lround(f_silu(pre) / s_out);
        lut[i] = static_cast<int8_t>(std::max(-128L, std::min(127L, v)));
    }
}
 
static inline float pre_scale(float pre_max) {
    return std::max(pre_max, 1e-6f) / static_cast<float>(EPI_SILU_LUT_SIZE / 2 - 1);
}
 
// Build one 256-bit DDR word from two 128-bit halves (lo = oc_lane 2*pair, hi = 2*pair+1).
// Uses the host stub's set_lo128 / set_hi128 (hls_host_stubs.h), so no byte-layout assumption.
static inline word256_t make_word256(const word128_t &lo, const word128_t &hi) {
    word256_t w;
    set_lo128(w, lo);
    set_hi128(w, hi);
    return w;
}
 
// Pack int8 weights wq[oc][ic] into the engine's DDR order:
//   [oc_tile][ic_blk][oc_lane 0..15][ic_lane 0..15], 8 beats of 256 bits per 16x16 block.
static void pack_ddr_weights(const int8_t *wq, int ic, int oc, word256_t *dst) {
    const int ic_blks = ic / 16, oc_tiles = oc / 16;
    for (int t = 0; t < oc_tiles; ++t)
        for (int b = 0; b < ic_blks; ++b)
            for (int pair = 0; pair < GEMM_BEATS_PER_BLK; ++pair) {
                word128_t lo = make_zero_word128(), hi = make_zero_word128();
                for (int il = 0; il < 16; ++il) {
                    set_lane_i8(lo, il, wq[(t * 16 + 2 * pair) * ic + b * 16 + il]);
                    set_lane_i8(hi, il, wq[(t * 16 + 2 * pair + 1) * ic + b * 16 + il]);
                }
                dst[(t * ic_blks + b) * GEMM_BEATS_PER_BLK + pair] = make_word256(lo, hi);
            }
}
 
// Inverse of pack_ddr_weights, used by the testbench to check the engine independently.
static void unpack_ddr_weights(const word256_t *src, int ic, int oc, std::vector<int8_t> &wq) {
    const int ic_blks = ic / 16, oc_tiles = oc / 16;
    wq.assign(static_cast<size_t>(oc) * ic, 0);
    for (int t = 0; t < oc_tiles; ++t)
        for (int b = 0; b < ic_blks; ++b)
            for (int pair = 0; pair < GEMM_BEATS_PER_BLK; ++pair) {
                const word256_t beat = src[(t * ic_blks + b) * GEMM_BEATS_PER_BLK + pair];
                const word128_t lo = get_lo128(beat), hi = get_hi128(beat);
                for (int il = 0; il < 16; ++il) {
                    wq[(t * 16 + 2 * pair) * ic + b * 16 + il] = get_lane_i8(lo, il);
                    wq[(t * 16 + 2 * pair + 1) * ic + b * 16 + il] = get_lane_i8(hi, il);
                }
            }
}
 
static C3k2Scales quantize_c3k2(const C3k2Weights &w, const CalibStats &st, C3k2QWeights &q) {
    std::memset(static_cast<void *>(&q), 0, sizeof(q));
    const float eps = 1e-6f;
 
    C3k2Scales s;
    s.x = std::max(st.x_max, eps) / 127.0f;
    float cmax = st.cv1_out;
    for (int n = 0; n < NUM_BLOCKS; ++n) {
        cmax = std::max(cmax, std::max(st.bn_out[n], st.bn_c2_out[n]));
    }
    s.c = std::max(cmax, eps) / 127.0f;
    s.o = std::max(st.cv2_out, eps) / 127.0f;
 
    std::vector<float> sw;
    std::vector<int8_t> wq;
 
    // cv1: 1x1, C1 -> 2*CH, in the engine
    sw.assign(2 * CH, 0.0f);
    wq.assign(static_cast<size_t>(2 * CH) * C1, 0);
    quant_weights(&w.cv1_w[0][0], 2 * CH, C1, wq.data(), sw.data());
    pack_ddr_weights(wq.data(), C1, 2 * CH, q.eng_w + CV1_W_OFF);
    fill_epi(w.cv1_b, sw.data(), 2 * CH, s.x, pre_scale(st.cv1_pre), s.c,
             q.eng_bias + CV1_P_OFF, q.eng_m + CV1_P_OFF, q.eng_shift + CV1_P_OFF, q.cv1_lut);
 
    // Bottleneck 3x3 convs, in software
    for (int n = 0; n < NUM_BLOCKS; ++n) {
        const float s_mid = std::max(st.bn_c1_out[n], eps) / 127.0f;
 
        sw.assign(CH / 2, 0.0f);
        quant_weights(&w.bottleneck_cv1_w[n][0][0][0][0], CH / 2, CH * 9,
                      &q.bn_w1[n][0][0][0][0], sw.data());
        fill_epi(w.bottleneck_cv1_b[n], sw.data(), CH / 2, s.c, pre_scale(st.bn_c1_pre[n]),
                 s_mid, q.bn_b1[n], q.bn_m1[n], q.bn_s1[n], q.bn_lut1[n]);
 
        sw.assign(CH, 0.0f);
        quant_weights(&w.bottleneck_cv2_w[n][0][0][0][0], CH, (CH / 2) * 9,
                      &q.bn_w2[n][0][0][0][0], sw.data());
        // output scale tied to the block input scale s.c (residual add)
        fill_epi(w.bottleneck_cv2_b[n], sw.data(), CH, s_mid, pre_scale(st.bn_c2_pre[n]),
                 s.c, q.bn_b2[n], q.bn_m2[n], q.bn_s2[n], q.bn_lut2[n]);
    }
 
    // cv2: 1x1, (2+N)*CH -> C2, in the engine
    constexpr int CAT = (2 + NUM_BLOCKS) * CH;
    sw.assign(C2, 0.0f);
    wq.assign(static_cast<size_t>(C2) * CAT, 0);
    quant_weights(&w.cv2_w[0][0], C2, CAT, wq.data(), sw.data());
    pack_ddr_weights(wq.data(), CAT, C2, q.eng_w + CV2_W_OFF);
    fill_epi(w.cv2_b, sw.data(), C2, s.c, pre_scale(st.cv2_pre), s.o,
             q.eng_bias + CV2_P_OFF, q.eng_m + CV2_P_OFF, q.eng_shift + CV2_P_OFF, q.cv2_lut);
 
    return s;
}
 
#endif
 