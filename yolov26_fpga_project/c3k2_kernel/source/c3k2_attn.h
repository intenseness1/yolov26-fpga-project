#ifndef C3K2_ATTN_H
#define C3K2_ATTN_H
 
// int8 attention pieces shared by the templated model (c3k2_layer.h) and the runtime kernel
// (rt/c3k2.cpp), so both compute the same numbers. Matches Ultralytics `Attention`:
//
//   qkv = Conv1x1(x)                      channels per head: [q: kd | k: kd | v: hd], heads in order
//   S   = (q * kd^-0.5)^T @ k             N x N per head, N = H*W tokens
//   P   = softmax(S, over keys)
//   o   = v @ P^T                         head-major channels (head*hd + d)
//   out = proj(o + pe(v))                 pe = depthwise 3x3 conv on v, no activation
//
// The 1x1 convs (qkv, proj) run in the teammate's engine (linear epilogue). This header holds the
// two parts the engine's plain conv path does not cover: the attention core and the depthwise conv.
//
// Integer softmax (no floating point, no divider per element):
//   d    = rowmax(acc) - acc[b]                         int32 >= 0, acc = int8 q . int8 k
//   idx  = requant(d, m_idx, sh_idx)                    = d * s_q * s_k * kd^-0.5 * 32  (table steps)
//   e[b] = exp_tab[idx], idx < 512 else 0               exp_tab[i] = round(65535 * exp(-i/32))
//   p[b] = (e[b] * recip + 2^23) >> 24, recip = (255 << 24) / sum(e)     uint8, scale 1/255
//   o    = clamp_i8(requant(sum_b v[b] * p[b], m_av, sh_av))             m_av = s_v / (255 * s_x)
#include <cstdint>
#include <cstring>
 
#include "gemm_engine.h"   // brings in the epilogue_* helpers
 
// Synthesis experiment switch: 1 keeps each helper as one shared module (INLINE off), 0 lets HLS decide.
#ifndef C3K2_NOINLINE_HELPERS
#define C3K2_NOINLINE_HELPERS 1
#endif
#if C3K2_NOINLINE_HELPERS
#define C3K2_NOINLINE _Pragma("HLS INLINE off")
#else
#define C3K2_NOINLINE
#endif
 
constexpr int ATTN_EXP_ENTRIES = 512;   // exp(-i/32), i = 0..511 (exp(-16) is below one int8 step)
constexpr int ATTN_EXP_PER_UNIT = 32;
constexpr int ATTN_MAX_TOKENS  = 128;   // N = H*W; 10x10 = 100 at 320x320
constexpr int ATTN_MAX_C       = 128;   // channels of the attention block (CH)
constexpr int ATTN_MAX_QKV     = 256;   // = GEMM_MAX_OC
 
inline int8_t attn_sat_add(int8_t a, int8_t b) {
    return epilogue_clamp_i8(static_cast<int32_t>(a) + static_cast<int32_t>(b));
}
 
// qkv   : [N][nh*(2*kd+hd)] int8, N = number of tokens (pixels, row-major)
// o, v  : [N][nh*hd] int8 outputs (v is the value part of qkv, regrouped for the pe conv)
inline void attention_core(const int8_t *qkv, int N, int nh, int kd, int hd,
                           uint16_t m_idx, uint8_t sh_idx, uint16_t m_av, uint8_t sh_av,
                           const uint16_t *exp_tab, int8_t *o, int8_t *v) {
C3K2_NOINLINE
    const int stride = 2 * kd + hd;
    const int nhs    = nh * stride;
    const int c      = nh * hd;
 
    for (int i = 0; i < nh; ++i)
        for (int b = 0; b < N; ++b)
            for (int d = 0; d < hd; ++d)
                v[b * c + i * hd + d] = qkv[b * nhs + i * stride + 2 * kd + d];
 
    int32_t  acc[ATTN_MAX_TOKENS];
    uint32_t e[ATTN_MAX_TOKENS];
    uint8_t  p[ATTN_MAX_TOKENS];
 
    for (int i = 0; i < nh; ++i) {
        const int base = i * stride;
        for (int a = 0; a < N; ++a) {
            int32_t amax = -2147483647 - 1;
            for (int b = 0; b < N; ++b) {
                int32_t s = 0;
                for (int d = 0; d < kd; ++d)
                    s += static_cast<int32_t>(qkv[a * nhs + base + d]) *
                         static_cast<int32_t>(qkv[b * nhs + base + kd + d]);
                acc[b] = s;
                if (s > amax) amax = s;
            }
            uint32_t sum = 0;
            for (int b = 0; b < N; ++b) {
                const int32_t idx = epilogue_requant_lane(amax - acc[b], m_idx, sh_idx);
                e[b] = (idx >= ATTN_EXP_ENTRIES) ? 0u : static_cast<uint32_t>(exp_tab[idx]);
                sum += e[b];
            }
            // the row maximum has idx 0 -> e = 65535, so sum >= 65535 and the division is safe
            const uint64_t recip = (static_cast<uint64_t>(255) << 24) / sum;
            for (int b = 0; b < N; ++b) {
                const uint64_t pv = (static_cast<uint64_t>(e[b]) * recip + (1u << 23)) >> 24;
                p[b] = static_cast<uint8_t>(pv > 255 ? 255 : pv);
            }
            for (int d = 0; d < hd; ++d) {
                int32_t s = 0;
                for (int b = 0; b < N; ++b)
                    s += static_cast<int32_t>(v[b * c + i * hd + d]) * static_cast<int32_t>(p[b]);
                o[a * c + i * hd + d] = epilogue_clamp_i8(epilogue_requant_lane(s, m_av, sh_av));
            }
        }
    }
}
 
// Depthwise 3x3, zero padding, linear (bias + requant + clamp, no activation).
//   in/out [H*W][c] int8 row-major pixels; w [c][9] (ky*3+kx); per-channel bias, m, shift.
inline void dwconv3x3_lin(const int8_t *in, int H, int W, int c, const int8_t *w,
                          const int32_t *bias, const uint16_t *m, const uint8_t *sh, int8_t *out) {
C3K2_NOINLINE
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int ch = 0; ch < c; ++ch) {
#pragma HLS LOOP_FLATTEN off
                int32_t acc = 0;
                for (int ky = 0; ky < 3; ++ky)
                    for (int kx = 0; kx < 3; ++kx) {
#pragma HLS PIPELINE II=1
                        const int iy = y + ky - 1, ix = x + kx - 1;
                        if (iy < 0 || iy >= H || ix < 0 || ix >= W) continue;
                        acc += static_cast<int32_t>(in[(iy * W + ix) * c + ch]) *
                               static_cast<int32_t>(w[ch * 9 + ky * 3 + kx]);
                    }
                out[(y * W + x) * c + ch] = epilogue_clamp_i8(
                    epilogue_requant_lane(epilogue_add_bias_lane(acc, bias[ch]), m[ch], sh[ch]));
            }
}
 
#endif
 