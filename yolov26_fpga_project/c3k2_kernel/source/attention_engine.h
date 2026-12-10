#ifndef ATTENTION_ENGINE_H
#define ATTENTION_ENGINE_H
 
// Multi-head attention of a PSABlock on the 1x1 engine (conv1x1_gemm_engine):
//   per head   S = Q^T K  (MODE_ATTN_QK, raw int32)  ->  integer softmax  ->  O = P V  (MODE_ATTN_AV, int8)
// It covers only the attention itself. The qkv conv before it and the pe / proj / FFN / residual steps
// after it belong to the caller.
//
//   bufP, bufQ  on-chip engine buffers, GEMM_MAX_ACT_WORDS words each (the caller owns them).
//               IN : bufQ holds the qkv tensor, packed (16 channels per 128-bit word), [h*w][nh*(2kd+hd)/16],
//                    per head the channels are [q (kd) | k (kd) | v (hd)].
//               bufP and bufQ are clobbered.
//   h, w        feature map; tokens N = h*w must be <= ATTN_MAX_TOKENS (128).
//   nh, kd, hd  heads, key_dim, head_dim. kd and hd must be multiples of 16 (tested: nh=2, kd=32, hd=64).
//   pe          ConvRec holding the attention constants (only these fields are read):
//                 aux0    = param index of (m_idx, sh_idx): score difference -> exp-table index
//                 aux1    = param index of the 512-entry exp table (stored in req_m[])
//                 lut_off = param index of hd entries (bias 0, m_av, sh_av): requant of the P.V output
//   w1x1, bias, req_m, req_shift, luts : the parameter arrays the engine reads.
//   at_o        OUT: attention output, dense int8 [h*w][nh*hd]
//   at_v        OUT: V of all heads,   dense int8 [h*w][nh*hd]   (the caller feeds it to the pe depthwise conv)
// The softmax is integer-only and bit-exact with attention_core in c3k2_attn.h.
// The engine is busy while this runs.
#include <cstdint>
#include "gemm_engine.h"
#include "conv_rec.h"
 
void run_c3k2_gemm(const word128_t *in, word128_t *out, const word256_t *weights,
                   const int32_t *bias, const uint16_t *requant_m, const uint8_t *requant_shift,
                   const int8_t *luts, uint32_t lut_offset, const Conv1x1LayerCfg &cfg);

void attention_engine(word128_t *bufP, word128_t *bufQ, uint32_t H, uint32_t W, uint32_t nh, uint32_t kd,
                      uint32_t hd, const ConvRec &pe, const word256_t *w1x1, const int32_t *bias,
                      const uint16_t *req_m, const uint8_t *req_shift, const int8_t *luts,
                      int8_t *at_o, int8_t *at_v);
 
#endif
 