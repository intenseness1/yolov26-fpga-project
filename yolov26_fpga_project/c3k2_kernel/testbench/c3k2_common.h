#ifndef C3K2_COMMON_H
#define C3K2_COMMON_H
 
// Shared building blocks for the templated C3k2 (c3k2_layer.h). Nothing here depends on one
// layer's shape: every function takes the height / width / channel counts as template
// parameters, so the same code serves every C3k2 layer of the model.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>
 
#include "gemm_engine.h"  // teammate's 1x1 engine: word128_t / word256_t, EPI_* constants
 
#ifndef C3K2_USE_URAM
#define C3K2_USE_URAM 0
#endif
 
typedef int8_t act_t;                       // int8 activations, NHWC: [height][width][channels]
constexpr int BLK = GEMM_IC_LANES;          // 16 channels per 128-bit word
 
// 256-bit DDR words one 1x1 conv's weights occupy: oc_tiles * ic_blks * 8
constexpr uint32_t weight_words(int ic, int oc) {
    return static_cast<uint32_t>((oc / BLK) * (ic / BLK) * GEMM_BEATS_PER_BLK);
}
 
// ---------------------------------------------------------------------------------
// Epilogue shared by the 1x1 engine and the software 3x3 convs (the teammate's functions)
// ---------------------------------------------------------------------------------
inline int8_t epi_apply(int32_t acc, int32_t bias, uint16_t m, uint8_t shift,
                        const int8_t lut[EPI_SILU_LUT_SIZE]) {
    return epilogue_silu_i8_lane(
        epilogue_requant_lane(epilogue_add_bias_lane(acc, bias), m, shift), lut);
}
 
inline int8_t sat_add_i8(int a, int b) {
    return epilogue_clamp_i8(static_cast<int32_t>(a) + static_cast<int32_t>(b));
}
 
// ---------------------------------------------------------------------------------
// Calls into the teammate's 1x1 engine
// ---------------------------------------------------------------------------------
static int16_t   dummy_res_lut[EPI_RES_LUT_SIZE];  // only read when use_res_add is set
static word128_t unused_word[1];                   // res_buf / attn_rhs_buf: unused by a plain 1x1
 
// int8 NHWC tensor -> packed words. word index = pixel * (N_CH/16) + block.
template<int H, int W, int N_CH>
static void pack_act(const act_t in[H][W][N_CH], word128_t *buf) {
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const int pixel = y * W + x;
            for (int blk = 0; blk < N_CH / BLK; ++blk) {
                word128_t w = make_zero_word128();
                for (int lane = 0; lane < BLK; ++lane)
                    set_lane_i8(w, lane, in[y][x][blk * BLK + lane]);
                buf[pixel * (N_CH / BLK) + blk] = w;
            }
        }
}
 
template<int H, int W, int N_CH>
static void unpack_act(const word128_t *buf, act_t out[H][W][N_CH]) {
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const int pixel = y * W + x;
            for (int blk = 0; blk < N_CH / BLK; ++blk) {
                const word128_t w = buf[pixel * (N_CH / BLK) + blk];
                for (int lane = 0; lane < BLK; ++lane)
                    out[y][x][blk * BLK + lane] = get_lane_i8(w, lane);
            }
        }
}
 
// 1x1 conv + bias + requant + SiLU through the engine.
template<int H, int W, int IN_CH, int OUT_CH>
static void conv1x1_engine(
    const act_t in[H][W][IN_CH],
    act_t out[H][W][OUT_CH],
    const word256_t *eng_w, const int32_t *eng_bias, const uint16_t *eng_m, const uint8_t *eng_shift,
    uint32_t weight_offset_256,
    uint32_t param_offset,
    const int8_t *silu_lut,
    EpilogueMode epi = EPI_SILU_INT8     // EPI_LINEAR_INT8: requant + clamp, no activation
) {
    static_assert(IN_CH % BLK == 0 && OUT_CH % BLK == 0, "channels must be multiples of 16");
    static_assert(IN_CH <= GEMM_MAX_IC && OUT_CH <= GEMM_MAX_OC, "exceeds engine channel limit");
    static_assert(H * W * (IN_CH / BLK) <= GEMM_MAX_ACT_WORDS &&
                  H * W * (OUT_CH / BLK) <= GEMM_MAX_ACT_WORDS,
                  "tensor exceeds the engine's activation buffer");
 
    static word128_t in_buf[H * W * (IN_CH / BLK)];
    static word128_t out_buf[H * W * (OUT_CH / BLK)];
#if C3K2_USE_URAM
    // Step 4 of the pragma plan: 128-bit-wide buffers, one word per cycle -> URAM.
#pragma HLS BIND_STORAGE variable=in_buf  type=ram_2p impl=uram
#pragma HLS BIND_STORAGE variable=out_buf type=ram_2p impl=uram
#endif
 
    Conv1x1LayerCfg cfg;
    cfg.mode              = MODE_CONV1X1;
    cfg.epi_mode          = epi;
    cfg.in_h              = H;
    cfg.in_w              = W;
    cfg.ic                = IN_CH;
    cfg.oc                = OUT_CH;
    cfg.weight_offset_256 = weight_offset_256;
    cfg.param_offset      = param_offset;
    cfg.out_zp            = 0;
    cfg.use_res_add       = false;
    cfg.is_unsigned_act   = false;
    cfg.deconv_phase      = 0;
 
    pack_act<H, W, IN_CH>(in, in_buf);
 
    conv1x1_gemm_engine(in_buf, unused_word, unused_word, out_buf,
                        eng_w, eng_bias, eng_m, eng_shift,
                        silu_lut, dummy_res_lut, cfg);
 
    unpack_act<H, W, OUT_CH>(out_buf, out);
}
 
// ---------------------------------------------------------------------------------
// int8 3x3 convolution (software): same-padded, NHWC, weights [out][in][ky][kx]
// ---------------------------------------------------------------------------------
template<int H, int W, int IN_CH, int OUT_CH>
static void conv3x3(
    const act_t in[H][W][IN_CH],
    act_t out[H][W][OUT_CH],
    const int8_t w[OUT_CH][IN_CH][3][3],
    const int32_t bias[OUT_CH],
    const uint16_t m[OUT_CH],
    const uint8_t shift[OUT_CH],
    const int8_t lut[EPI_SILU_LUT_SIZE]
) {
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int oc = 0; oc < OUT_CH; ++oc) {
                int32_t acc = 0;
                for (int ic = 0; ic < IN_CH; ++ic)
                    for (int ky = 0; ky < 3; ++ky)
                        for (int kx = 0; kx < 3; ++kx) {
                            const int iy = y + ky - 1, ix = x + kx - 1;
                            if (iy >= 0 && iy < H && ix >= 0 && ix < W)
                                acc += static_cast<int32_t>(in[iy][ix][ic]) *
                                       static_cast<int32_t>(w[oc][ic][ky][kx]);
                        }
                out[y][x][oc] = epi_apply(acc, bias[oc], m[oc], shift[oc], lut);
            }
}
 
// Ultralytics Bottleneck, 3x3 / 3x3, residual add (shortcut on): C_IN -> C_HID -> C_IN.
//   plain inner block : C_IN = CH,   C_HID = CH/2   (e = 0.5)
//   inside a C3k      : C_IN = CH/2, C_HID = CH/2   (e = 1.0)
// The second conv's table writes in the block's input scale, so the add is a plain int8 add.
template<int H, int W, int C_IN, int C_HID>
static void bottleneck(
    const act_t in[H][W][C_IN],
    act_t out[H][W][C_IN],
    const int8_t w1[C_HID][C_IN][3][3],
    const int32_t b1[C_HID], const uint16_t m1[C_HID], const uint8_t s1[C_HID],
    const int8_t lut1[EPI_SILU_LUT_SIZE],
    const int8_t w2[C_IN][C_HID][3][3],
    const int32_t b2[C_IN], const uint16_t m2[C_IN], const uint8_t s2[C_IN],
    const int8_t lut2[EPI_SILU_LUT_SIZE]
) {
    act_t hidden[H][W][C_HID];
    act_t transformed[H][W][C_IN];
 
    conv3x3<H, W, C_IN, C_HID>(in, hidden, w1, b1, m1, s1, lut1);
    conv3x3<H, W, C_HID, C_IN>(hidden, transformed, w2, b2, m2, s2, lut2);
 
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < C_IN; ++c)
                out[y][x][c] = sat_add_i8(in[y][x][c], transformed[y][x][c]);
}
 
// ===================================================================================
// HOST-ONLY helpers (float reference, quantizer). Never synthesized.
// ===================================================================================
static inline float f_silu(float x) { return x / (1.0f + std::exp(-x)); }
static inline void upd(float &m, float v) { m = std::max(m, std::fabs(v)); }
 
template<int H, int W, int IN_CH, int OUT_CH>
static void f_conv1x1(const float in[H][W][IN_CH], float out[H][W][OUT_CH],
                      const float w[OUT_CH][IN_CH], const float b[OUT_CH],
                      float &pre_max, float &out_max) {
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int oc = 0; oc < OUT_CH; ++oc) {
                float acc = b[oc];
                for (int ic = 0; ic < IN_CH; ++ic) acc += in[y][x][ic] * w[oc][ic];
                upd(pre_max, acc);
                out[y][x][oc] = f_silu(acc);
                upd(out_max, out[y][x][oc]);
            }
}
 
template<int H, int W, int IN_CH, int OUT_CH>
static void f_conv3x3(const float in[H][W][IN_CH], float out[H][W][OUT_CH],
                      const float w[OUT_CH][IN_CH][3][3], const float b[OUT_CH],
                      float &pre_max, float &out_max) {
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int oc = 0; oc < OUT_CH; ++oc) {
                float acc = b[oc];
                for (int ic = 0; ic < IN_CH; ++ic)
                    for (int ky = 0; ky < 3; ++ky)
                        for (int kx = 0; kx < 3; ++kx) {
                            const int iy = y + ky - 1, ix = x + kx - 1;
                            if (iy >= 0 && iy < H && ix >= 0 && ix < W)
                                acc += in[iy][ix][ic] * w[oc][ic][ky][kx];
                        }
                upd(pre_max, acc);
                out[y][x][oc] = f_silu(acc);
                upd(out_max, out[y][x][oc]);
            }
}
 
// r = m / 2^shift with m uint16 and shift <= 31 (the engine masks shift to 5 bits).
static void make_mult(double r, uint16_t &m, uint8_t &shift) {
    if (!(r > 0.0)) { m = 0; shift = 0; return; }
    int e;
    std::frexp(r, &e);               // r = f * 2^e, f in [0.5, 1)
    int s = 16 - e;                  // puts m in [32768, 65535]
    if (s > 31) s = 31;
    if (s < 0) s = 0;
    double mm = std::round(r * std::ldexp(1.0, s));
    if (mm > 65535.0 && s > 0) {     // rounded up to 65536: use one bit less instead of clipping
        --s;
        mm = std::round(r * std::ldexp(1.0, s));
    }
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
//   s_in : scale of the input tensor   s_pre : scale of the requantized pre-activation
//   s_out: scale of the output tensor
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
 
// Linear conv (no activation): bias and per-channel requant to the given per-channel output scale.
static void fill_lin(const float *bias, const float *sw, int oc, float s_in, const float *s_out,
                     int32_t *bq, uint16_t *m, uint8_t *sh) {
    for (int o = 0; o < oc; ++o) {
        long b = std::lround(bias[o] / (s_in * sw[o]));
        bq[o] = static_cast<int32_t>(std::max(-2147483647L, std::min(2147483647L, b)));
        make_mult(static_cast<double>(s_in) * sw[o] / s_out[o], m[o], sh[o]);
    }
}
 
static inline float pre_scale(float pre_max) {
    return std::max(pre_max, 1e-6f) / static_cast<float>(EPI_SILU_LUT_SIZE / 2 - 1);
}
 
static inline word256_t make_word256(const word128_t &lo, const word128_t &hi) {
    word256_t w;
    set_lo128(w, lo);
    set_hi128(w, hi);
    return w;
}
 
// int8 weights wq[oc][ic] -> the engine's DDR order [oc_tile][ic_blk][oc_lane][ic_lane].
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
 
#endif
 