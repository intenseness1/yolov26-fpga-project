#include "attention_engine.h"
#include <cassert>
#include "c3k2_attn.h"   // ATTN_* constants, C3K2_NOINLINE
 
// ------------------------------------------------------------------------------------
// Attention core on the teammate's engine (MODE_ATTN_QK / MODE_ATTN_AV).
//   per head:  S = Q^T K   (engine, raw int32)  ->  integer softmax (here)  ->  O = P V  (engine, int8)
// The engine multiplies in_buf[pixel][ic] by rhs[oc][ic], so
//   QK: in = Q  [token][kd/16 words], rhs = K   [token][kd/16 words], out = S  [token][oc_tiles*4 words]
//   AV: in = P  [token][N/16 words] (uint8), rhs = V^T [d][N/16 words], out = O [token][hd/16 words]
// The softmax is the same integer arithmetic as attention_core (c3k2_attn.h), so results are identical.
// Input: the qkv tensor in bufQ (packed, per head [q kd | k kd | v hd]); bufQ and bufP are clobbered.
// Output: at_o = attention output, at_v = V of all heads (both dense int8 [token][nh*hd]).
// ------------------------------------------------------------------------------------
// dummy engine arguments (the attention modes do not use them)
static int16_t   dummy_res_lut[EPI_RES_LUT_SIZE];
static word128_t unused_word[ENGINE_AUX_WORDS];  // same size as attn_rhs: one engine signature
 
static const int ATTN_RHS_WORDS = ENGINE_AUX_WORDS;     // max(N*kd/16, hd*N/16) for N <= 128, kd = 32, hd = 64
static word128_t attn_rhs[ATTN_RHS_WORDS];
// qkv tensor kept as packed words [token][nwq] (bufQ is reused as the engine output)
static word128_t at_qkvw[ATTN_MAX_TOKENS * ATTN_MAX_QKV / 16];

// Single out-of-line GEMM call site shared by all 1x1 convs and attention QK/AV matmuls.
void run_c3k2_gemm(const word128_t *in, word128_t *out, const word256_t *weights,
                   const int32_t *bias, const uint16_t *requant_m, const uint8_t *requant_shift,
                   const int8_t *luts, uint32_t lut_offset, const Conv1x1LayerCfg &cfg) {
#pragma HLS INLINE off
    conv1x1_gemm_engine(in, unused_word, attn_rhs, out, weights, bias, requant_m, requant_shift,
                        luts + lut_offset, dummy_res_lut, cfg);
}
 
// bufQ (qkv, packed) -> at_qkvw
static void attn_save_qkv(const word128_t *Q, uint32_t nwords) {
C3K2_NOINLINE
    for (uint32_t i = 0; i < nwords; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=1600
        at_qkvw[i] = Q[i];
    }
}
 
void attention_engine(word128_t *bufP, word128_t *bufQ, uint32_t H, uint32_t W, uint32_t nh, uint32_t kd, uint32_t hd, const ConvRec &pe,
                             const word256_t *w1x1, const int32_t *bias, const uint16_t *req_m,
                             const uint8_t *req_shift, const int8_t *luts, int8_t *at_o, int8_t *at_v) {
// Inline into the caller: this function calls the 1x1 engine, and a module that calls the engine gets
// its OWN copy of the engine (26% LUT, 17% DSP, 13% BRAM). Inlined, all engine calls share one instance.
#pragma HLS INLINE
#ifndef __SYNTHESIS__
    assert(kd % 16 == 0 && hd % 16 == 0 && H * W <= ATTN_MAX_TOKENS);
#endif
    const uint32_t N        = H * W;
    const uint32_t stride   = 2 * kd + hd;                   // channels per head in qkv (multiple of 16)
    const uint32_t c        = nh * hd;
    const uint32_t nwq      = (nh * stride) / 16;            // qkv words per token
    const uint32_t sw_w     = stride / 16;                   // words per head
    const uint32_t kb       = kd / 16;                       // words per token for Q / K
    const uint32_t hb       = hd / 16;                       // words per token for V / O
    const uint32_t nb       = (N + 15) / 16;                 // words per token for P, per row of V^T
    const uint32_t oc_tiles = nb;
    const uint16_t m_idx    = req_m[pe.aux0];
    const uint8_t  sh_idx   = req_shift[pe.aux0];
    const uint16_t *exp_tab = req_m + pe.aux1;
 
    attn_save_qkv(bufQ, N * nwq);   // bufQ is reused as the engine output below
 
    // dense V (all heads) for the positional-encoding depthwise conv
    for (uint32_t b = 0; b < N; ++b)
        for (uint32_t i = 0; i < nh; ++i)
            for (uint32_t j = 0; j < hb; ++j) {
#pragma HLS PIPELINE
#pragma HLS LOOP_TRIPCOUNT min=1 max=8
                const word128_t wv = at_qkvw[b * nwq + i * sw_w + 2 * kb + j];
                for (int l = 0; l < 16; ++l) at_v[b * c + i * hd + j * 16 + l] = get_lane_i8(wv, l);
            }
 
    Conv1x1LayerCfg cfg;
    cfg.in_h = static_cast<uint16_t>(H);
    cfg.in_w = static_cast<uint16_t>(W);
    cfg.weight_offset_256 = 0;
    cfg.out_zp = 0;
    cfg.use_res_add = false;
    cfg.deconv_phase = 0;
 
    for (uint32_t i = 0; i < nh; ++i) {
        // Q -> bufP, K -> rhs: whole-word copies, [token][kd/16]
        for (uint32_t b = 0; b < N; ++b)
            for (uint32_t blk = 0; blk < kb; ++blk) {
#pragma HLS PIPELINE
#pragma HLS LOOP_TRIPCOUNT min=1 max=2
                bufP[b * kb + blk]     = at_qkvw[b * nwq + i * sw_w + blk];
                attn_rhs[b * kb + blk] = at_qkvw[b * nwq + i * sw_w + kb + blk];
            }
 
        cfg.mode = MODE_ATTN_QK;  cfg.epi_mode = EPI_RAW_INT32;
        cfg.ic = static_cast<uint16_t>(kd);  cfg.oc = static_cast<uint16_t>(N);
        cfg.param_offset = 0;     cfg.is_unsigned_act = false;
        run_c3k2_gemm(bufP, bufQ, w1x1, bias, req_m, req_shift, luts, 0, cfg);
 
        // integer softmax over keys, one query row at a time -> P (uint8) in bufP [token][nb].
        // Three single-lane passes, each II=1; 32-bit arithmetic only (bit-exact with attention_core:
        // e <= sum, so e * floor(255<<24 / sum) <= 255<<24 and the rounded product fit in 32 bits).
        for (uint32_t a = 0; a < N; ++a) {
            uint16_t e[ATTN_MAX_TOKENS];
#pragma HLS ARRAY_PARTITION variable=e cyclic factor=2 dim=1
            const uint32_t row = a * oc_tiles * 4;
 
            int32_t amax = -2147483647 - 1;
            for (uint32_t b = 0; b < N; ++b) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=128
                const int32_t s = get_lane_i32(bufQ[row + (b >> 2)], static_cast<int>(b & 3));
                if (s > amax) amax = s;
            }
            uint32_t sum = 0;
            for (uint32_t b = 0; b < N; ++b) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=128
                const int32_t s   = get_lane_i32(bufQ[row + (b >> 2)], static_cast<int>(b & 3));
                const int32_t idx = epilogue_requant_lane(amax - s, m_idx, sh_idx);
                const uint16_t ev = (idx >= ATTN_EXP_ENTRIES) ? static_cast<uint16_t>(0) : exp_tab[idx];
                e[b] = ev;
                sum += ev;
            }
            const uint32_t recip = (255u << 24) / sum;
            word128_t wp = make_zero_word128();
            for (uint32_t b = 0; b < nb * 16; ++b) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=16 max=128
                const uint32_t l  = b & 15;
                const uint32_t ev = (b < N) ? static_cast<uint32_t>(e[b]) : 0u;
                const uint32_t pv = (ev * recip + (1u << 23)) >> 24;
                if (l == 0) wp = make_zero_word128();
                set_lane_u8(wp, static_cast<int>(l), static_cast<uint8_t>(pv > 255u ? 255u : pv));
                if (l == 15) bufP[a * nb + (b >> 4)] = wp;
            }
        }
 
        // V^T -> rhs   (dense [d][N/16], zero padded past N): 16 tokens x 16 channels at a time
        for (uint32_t jb = 0; jb < nb; ++jb)
            for (uint32_t j = 0; j < hb; ++j) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=4
                word128_t t[16];
#pragma HLS ARRAY_PARTITION variable=t complete dim=1
                for (uint32_t k = 0; k < 16; ++k) {
#pragma HLS PIPELINE II=1
                    const uint32_t b = jb * 16 + k;
                    t[k] = (b < N) ? at_qkvw[b * nwq + i * sw_w + 2 * kb + j] : make_zero_word128();
                }
                for (uint32_t l = 0; l < 16; ++l) {
#pragma HLS PIPELINE II=1
                    word128_t wv = make_zero_word128();
                    for (uint32_t k = 0; k < 16; ++k) {
#pragma HLS UNROLL
                        set_lane_i8(wv, static_cast<int>(k), get_lane_i8(t[k], static_cast<int>(l)));
                    }
                    attn_rhs[(j * 16 + l) * nb + jb] = wv;
                }
            }

        cfg.mode = MODE_ATTN_AV;  cfg.epi_mode = EPI_LINEAR_INT8;
        cfg.ic = static_cast<uint16_t>(nb * 16);  cfg.oc = static_cast<uint16_t>(hd);
        cfg.param_offset = pe.lut_off;            cfg.is_unsigned_act = true;
        run_c3k2_gemm(bufP, bufQ, w1x1, bias, req_m, req_shift, luts, 0, cfg);
 
        for (uint32_t a = 0; a < N; ++a)
            for (uint32_t j = 0; j < hb; ++j) {
#pragma HLS PIPELINE
#pragma HLS LOOP_TRIPCOUNT min=1 max=4
                const word128_t wo = bufQ[a * hb + j];
                for (int l = 0; l < 16; ++l) at_o[a * c + i * hd + j * 16 + l] = get_lane_i8(wo, l);
            }
    }
}
 
 