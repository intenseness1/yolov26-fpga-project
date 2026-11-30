#include "c3k2.h"
#include "engine_util.h"
#include "attention_engine.h"
#include "c3k2_attn.h"   // C3K2_NOINLINE
 
#include <cassert>
 
#ifndef C3K2_USE_URAM
#define C3K2_USE_URAM 0
#endif
 
// ------------------------------------------------------------------------------------
// On-chip working buffers
// ------------------------------------------------------------------------------------
static word128_t bufP[GEMM_MAX_ACT_WORDS];
static word128_t bufQ[GEMM_MAX_ACT_WORDS];
 
static const uint32_t RECS_MAX = 7;   // max(RECS_BOTTLENECK, RECS_C3K, RECS_ATTN)
 
// ------------------------------------------------------------------------------------
// 3x3 conv (software; the 3x3 teammate's block replaces this), shape from runtime arguments.
//   residual == false : out = SiLU-conv(in)
//   residual == true  : out[y][x][c] = sat_add(out[y][x][c], SiLU-conv(in)[y][x][c]), in place
// ------------------------------------------------------------------------------------
static void conv3x3(const word128_t *in, word128_t *out, bool residual, uint32_t h, uint32_t w,
                       uint32_t ic, uint32_t oc, const ConvRec &r, const int8_t *w3x3,
                       const int32_t *bias, const uint16_t *req_m, const uint8_t *req_shift,
                       const int8_t *luts) {
C3K2_NOINLINE
    const uint32_t nwi = blocks16(ic), nwo = blocks16(oc);
    const int8_t *lut = luts + r.lut_off;
    int8_t tmp[GEMM_MAX_OC];
 
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            for (uint32_t o = 0; o < oc; ++o) {
                int32_t acc = 0;
                for (uint32_t c = 0; c < ic; ++c)
                    for (int ky = 0; ky < 3; ++ky)
                        for (int kx = 0; kx < 3; ++kx) {
                            const int iy = static_cast<int>(y) + ky - 1;
                            const int ix = static_cast<int>(x) + kx - 1;
                            if (iy < 0 || iy >= static_cast<int>(h) || ix < 0 || ix >= static_cast<int>(w))
                                continue;
                            const word128_t wd = in[(static_cast<uint32_t>(iy) * w + ix) * nwi + c / 16];
                            acc += static_cast<int32_t>(get_lane_i8(wd, c % 16)) *
                                   static_cast<int32_t>(w3x3[r.w_off + ((o * ic + c) * 3 + ky) * 3 + kx]);
                        }
                const uint32_t pi = r.p_off + o;
                const int8_t v = epilogue_silu_i8_lane(
                    epilogue_requant_lane(epilogue_add_bias_lane(acc, bias[pi]), req_m[pi], req_shift[pi]),
                    lut);
                tmp[o] = v;
            }
            const uint32_t pix = y * w + x;
            for (uint32_t b = 0; b < nwo; ++b) {
                word128_t wd = residual ? out[pix * nwo + b] : make_zero_word128();
                for (uint32_t l = 0; l < 16; ++l) {
                    const uint32_t c = b * 16 + l;
                    if (c >= oc) break;
                    const int8_t v = residual ? epilogue_clamp_i8(static_cast<int32_t>(get_lane_i8(wd, l)) +
                                                                  static_cast<int32_t>(tmp[c]))
                                              : tmp[c];
                    set_lane_i8(wd, l, v);
                }
                out[pix * nwo + b] = wd;
            }
        }
}
 
// Ultralytics Bottleneck: bufP holds the input and receives the result (residual in place),
// bufQ holds the hidden tensor.   c_in -> c_hid -> c_in
static void bottleneck(word128_t *P, word128_t *Q, const C3k2Desc &d, uint32_t c_in, uint32_t c_hid,
                          const ConvRec &r1, const ConvRec &r2, const int8_t *w3x3, const int32_t *bias,
                          const uint16_t *req_m, const uint8_t *req_shift, const int8_t *luts) {
    conv3x3(P, Q, false, d.h, d.w, c_in, c_hid, r1, w3x3, bias, req_m, req_shift, luts);
    conv3x3(Q, P, true,  d.h, d.w, c_hid, c_in,  r2, w3x3, bias, req_m, req_shift, luts);
}
 
// ------------------------------------------------------------------------------------
// PSABlock around the attention (layer 22 of the C3k2). attention_engine() is the attention itself.
// ------------------------------------------------------------------------------------
static int8_t  at_o[ATTN_MAX_TOKENS * ATTN_MAX_C];    // attention output, dense int8 [token][nh*hd]
static int8_t  at_v[ATTN_MAX_TOKENS * ATTN_MAX_C];    // V of all heads
static int8_t  at_pe[ATTN_MAX_TOKENS * ATTN_MAX_C];   // pe(v)
 
// dense int8 [npix][c] -> packed words (unused lanes zero)
static void pack_i8(const int8_t *in, uint32_t npix, uint32_t c, word128_t *buf) {
C3K2_NOINLINE
    const uint32_t nw = blocks16(c);
    for (uint32_t p = 0; p < npix; ++p)
        for (uint32_t b = 0; b < nw; ++b) {
            word128_t wd = make_zero_word128();
            for (uint32_t l = 0; l < 16 && b * 16 + l < c; ++l) set_lane_i8(wd, l, in[p * c + b * 16 + l]);
            buf[p * nw + b] = wd;
        }
}
 
// dst = sat(dst + src), lane by lane
static void add_words(word128_t *dst, const word128_t *src, uint32_t nwords) {
C3K2_NOINLINE
    for (uint32_t i = 0; i < nwords; ++i) {
        word128_t wd = dst[i];
        const word128_t ws = src[i];
        for (uint32_t l = 0; l < 16; ++l)
            set_lane_i8(wd, l, epilogue_clamp_i8(static_cast<int32_t>(get_lane_i8(wd, l)) +
                                                 static_cast<int32_t>(get_lane_i8(ws, l))));
        dst[i] = wd;
    }
}
 
// ------------------------------------------------------------------------------------
// PSABlock:  x2 = x + proj(o + pe(v));  x3 = x2 + ffn(x2)       (o = multi-head attention of qkv(x))
// ------------------------------------------------------------------------------------
static void psablock(word128_t *P, word128_t *Q, word128_t *act, uint32_t scratch_off,
              uint32_t h, uint32_t w, uint32_t ch,
              const ConvRec &qkv, const ConvRec &proj, const ConvRec &ffn1, const ConvRec &ffn2,
              const ConvRec &pe, const word256_t *w1x1, const int8_t *w3x3, const int32_t *bias,
              const uint16_t *req_m, const uint8_t *req_shift, const int8_t *luts) {
    const uint32_t npix = h * w;
    const uint32_t w_ch = blocks16(ch);
    const uint32_t nh   = (ch / 64 > 1) ? ch / 64 : 1;
    const uint32_t hd   = ch / nh, kd = hd / 2, hqkv = ch + 2 * nh * kd;
 
    store_slice(act, scratch_off, P, npix, w_ch, 0, w_ch);                                    // x1 = x
    run_1x1(P, Q, h, w, ch, hqkv, qkv, w1x1, bias, req_m, req_shift, luts, EPI_LINEAR_INT8);  // qkv
    attention_engine(P, Q, h, w, nh, kd, hd, pe, w1x1, bias, req_m, req_shift, luts, at_o, at_v);
    dwconv3x3_lin(at_v, static_cast<int>(h), static_cast<int>(w), static_cast<int>(ch),
                  w3x3 + pe.w_off, bias + pe.p_off, req_m + pe.p_off, req_shift + pe.p_off, at_pe);
    for (uint32_t i = 0; i < npix * ch; ++i) at_o[i] = attn_sat_add(at_o[i], at_pe[i]);       // o + pe(v)
    pack_i8(at_o, npix, ch, P);
 
    run_1x1(P, Q, h, w, ch, ch, proj, w1x1, bias, req_m, req_shift, luts, EPI_LINEAR_INT8);   // proj
    load_slice(act, scratch_off, P, npix, w_ch, 0, w_ch);                                     // x1
    add_words(P, Q, npix * w_ch);                                                             // x2
    store_slice(act, scratch_off, P, npix, w_ch, 0, w_ch);
 
    run_1x1(P, Q, h, w, ch, 2 * ch, ffn1, w1x1, bias, req_m, req_shift, luts);                // ffn1 (SiLU)
    run_1x1(Q, P, h, w, 2 * ch, ch, ffn2, w1x1, bias, req_m, req_shift, luts, EPI_LINEAR_INT8);  // ffn2
    load_slice(act, scratch_off, Q, npix, w_ch, 0, w_ch);                                     // x2
    add_words(Q, P, npix * w_ch);                                                             // x3 -> Q
}
 
// ------------------------------------------------------------------------------------
// The layer
// ------------------------------------------------------------------------------------
void c3k2(
    const C3k2Desc d,
    word128_t*       act,
    const word256_t* w1x1,
    const int8_t*    w3x3,
    const int32_t*   bias,
    const uint16_t*  req_m,
    const uint8_t*   req_shift,
    const int8_t*    luts,
    const ConvRec*   recs
) {
#pragma HLS INTERFACE m_axi port=act       offset=slave bundle=gmem_act
#pragma HLS INTERFACE m_axi port=w1x1      offset=slave bundle=gmem_w1
#pragma HLS INTERFACE m_axi port=w3x3      offset=slave bundle=gmem_w3
#pragma HLS INTERFACE m_axi port=bias      offset=slave bundle=gmem_par
#pragma HLS INTERFACE m_axi port=req_m     offset=slave bundle=gmem_par
#pragma HLS INTERFACE m_axi port=req_shift offset=slave bundle=gmem_par
#pragma HLS INTERFACE m_axi port=luts      offset=slave bundle=gmem_par
#pragma HLS INTERFACE m_axi port=recs      offset=slave bundle=gmem_par
#pragma HLS INTERFACE s_axilite port=d
#pragma HLS INTERFACE s_axilite port=act
#pragma HLS INTERFACE s_axilite port=w1x1
#pragma HLS INTERFACE s_axilite port=w3x3
#pragma HLS INTERFACE s_axilite port=bias
#pragma HLS INTERFACE s_axilite port=req_m
#pragma HLS INTERFACE s_axilite port=req_shift
#pragma HLS INTERFACE s_axilite port=luts
#pragma HLS INTERFACE s_axilite port=recs
#pragma HLS INTERFACE s_axilite port=return
#if C3K2_USE_URAM
#pragma HLS BIND_STORAGE variable=bufP type=ram_2p impl=uram
#pragma HLS BIND_STORAGE variable=bufQ type=ram_2p impl=uram
#endif
 
    const uint32_t npix  = d.h * d.w;
    const uint32_t hc    = d.ch / 2;
    const uint32_t w_in  = blocks16(d.c1);         // words per pixel of each tensor
    const uint32_t w_ch  = blocks16(d.ch);
    const uint32_t w_hc  = blocks16(hc);
    const uint32_t w_cat = (2 + d.n) * w_ch;       // concat tensor pitch
    const uint32_t w_out = blocks16(d.c2);
 
    // 1) cv1: C1 -> 2*CH. Its output [a | b] is exactly the first 2*CH channels of the concat.
    load_slice(act, d.in_off, bufP, npix, w_in, 0, w_in);
    run_1x1(bufP, bufQ, d.h, d.w, d.c1, 2 * d.ch, d.cv1, w1x1, bias, req_m, req_shift, luts);
    store_slice(act, d.cat_off, bufQ, npix, w_cat, 0, 2 * w_ch);
 
    // 2) chain of inner blocks. Block n reads concat channels [(1+n)*CH, (2+n)*CH) and writes
    //    its output to [(2+n)*CH, (3+n)*CH).
    for (uint32_t n = 0; n < d.n; ++n) {
        const uint32_t per_block = d.inner == 0 ? RECS_BOTTLENECK : (d.inner == 1 ? RECS_C3K : RECS_ATTN);
        const ConvRec *rb_ddr = recs + d.rec_base + n * per_block;
        // Snapshot this block's records into registers: engine start-up must not wait on an AXI read
        ConvRec rb[RECS_MAX];
#pragma HLS ARRAY_PARTITION variable=rb complete dim=1
        for (uint32_t j = 0; j < RECS_MAX; ++j) {
#pragma HLS PIPELINE II=1
            if (j < per_block) rb[j] = rb_ddr[j];
        }
        load_slice(act, d.cat_off, bufP, npix, w_cat, (1 + n) * w_ch, w_ch);
 
        if (d.inner == 0) {
            bottleneck(bufP, bufQ, d, d.ch, hc, rb[0], rb[1], w3x3, bias, req_m, req_shift, luts);
            store_slice(act, d.cat_off, bufP, npix, w_cat, (2 + n) * w_ch, w_ch);
        } else if (d.inner == 2) {
            // Bottleneck, then PSABlock (psa_block.cpp); x1 / x2 are parked in the DDR scratch tensor cat3.
            const ConvRec &pe = rb[6];
            bottleneck(bufP, bufQ, d, d.ch, hc, rb[0], rb[1], w3x3, bias, req_m, req_shift, luts);
            psablock(bufP, bufQ, act, d.cat3_off, d.h, d.w, d.ch, rb[2], rb[3], rb[4], rb[5], pe,
                     w1x1, w3x3, bias, req_m, req_shift, luts);                                   // x3 -> bufQ
            store_slice(act, d.cat_off, bufQ, npix, w_cat, (2 + n) * w_ch, w_ch);
        } else {
            // C3k: cv3( cat( m(cv1(x)), cv2(x) ) ), cat3 = [bottleneck branch | skip branch]
            run_1x1(bufP, bufQ, d.h, d.w, d.ch, hc, rb[0], w1x1, bias, req_m, req_shift, luts);   // k1
            store_slice(act, d.cat3_off, bufQ, npix, w_ch, 0, w_hc);
            run_1x1(bufP, bufQ, d.h, d.w, d.ch, hc, rb[1], w1x1, bias, req_m, req_shift, luts);   // k2
            store_slice(act, d.cat3_off, bufQ, npix, w_ch, w_hc, w_hc);
 
            load_slice(act, d.cat3_off, bufP, npix, w_ch, 0, w_hc);                        // k1 result
            bottleneck(bufP, bufQ, d, hc, hc, rb[3], rb[4], w3x3, bias, req_m, req_shift, luts);
            bottleneck(bufP, bufQ, d, hc, hc, rb[5], rb[6], w3x3, bias, req_m, req_shift, luts);
            store_slice(act, d.cat3_off, bufP, npix, w_ch, 0, w_hc);
 
            load_slice(act, d.cat3_off, bufP, npix, w_ch, 0, w_ch);
            run_1x1(bufP, bufQ, d.h, d.w, d.ch, d.ch, rb[2], w1x1, bias, req_m, req_shift, luts);  // k3
            store_slice(act, d.cat_off, bufQ, npix, w_cat, (2 + n) * w_ch, w_ch);
        }
    }
 
    // 3) cv2: (2+N)*CH -> C2
    load_slice(act, d.cat_off, bufP, npix, w_cat, 0, w_cat);
    run_1x1(bufP, bufQ, d.h, d.w, (2 + d.n) * d.ch, d.c2, d.cv2, w1x1, bias, req_m, req_shift, luts);
    store_slice(act, d.out_off, bufQ, npix, w_out, 0, w_out);
}
 