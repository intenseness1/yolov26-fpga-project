#ifndef C3K2_H
#define C3K2_H
 
// Runtime-configurable C3k2 (Option B). ONE hardware function serves every C3k2 layer: the
// layer's shape, inner-block type and parameter locations come from a descriptor, not from
// template parameters or macros.
//
// Data movement (activations never need to fit on chip all at once):
//   DDR  : input, output, the C2f concat tensor and a small scratch tensor, all packed NHWC,
//          16 channels per 128-bit word:  word = pixel * (channels/16) + channel_block
//   chip : two buffers, bufP and bufQ, of GEMM_MAX_ACT_WORDS words each. Every stage loads its
//          input from DDR into bufP, computes into bufQ (or in place for a residual) and
//          stores the result back to DDR at a channel offset inside a wider tensor.
// This relies on every stage's tensor fitting the engine's 25,600-word buffer, which holds
// for all C3k2 layers of YOLO26n-seg at 320x320 (layers 2 and 16 are exactly at the limit).
#include <cstdint>
#include "gemm_engine.h"
#include "conv_rec.h"   // ConvRec: where one conv's parameters sit in the shared arrays
 
// One C3k2 layer. All offsets into act[] are in 128-bit words.
struct C3k2Desc {
    uint32_t h, w;              // feature-map size
    uint32_t c1, ch, c2;        // in channels, c = int(c2*e), out channels
    uint32_t n;                 // number of inner blocks
    uint32_t inner;             // 0 = Bottleneck, 1 = C3k, 2 = Bottleneck + PSABlock attention
    uint32_t in_off, out_off;   // input tensor [h][w][c1], output tensor [h][w][c2]
    uint32_t cat_off;           // concat tensor [h][w][(2+n)*ch]
    uint32_t cat3_off;          // scratch [h][w][ch]: C3k concat, or the attention residual (x1 / x2)
    ConvRec  cv1, cv2;          // the two outer 1x1 convs
    uint32_t rec_base;          // first of this layer's per-block ConvRecs in recs[]
};
 
// Records per inner block, in this order:
//   Bottleneck: conv1 (3x3 ch->ch/2), conv2 (3x3 ch/2->ch)
//   C3k       : k1, k2 (1x1 ch->ch/2), k3 (1x1 ch->ch),
//               m0.conv1, m0.conv2, m1.conv1, m1.conv2 (3x3, ch/2 -> ch/2)
//   Attention : conv1, conv2 (the Bottleneck, 3x3), qkv, proj, ffn1, ffn2 (1x1), pe (depthwise 3x3)
constexpr uint32_t RECS_BOTTLENECK = 2;
constexpr uint32_t RECS_C3K        = 7;
constexpr uint32_t RECS_ATTN       = 7;
 
void c3k2(
    const C3k2Desc d,
    word128_t*       act,
    const word256_t* w1x1,
    const int8_t*    w3x3,   // flat int8 [c][ky][kx]: only the attention pe depthwise conv reads this
    const word256_t* w3p,    // dense 3x3 convs, packed for conv3x3_silu_s1 (see pack_w3x3 in c3k2_image.h)
    const int32_t*   bias,
    const uint16_t*  req_m,
    const uint8_t*   req_shift,
    const int8_t*    luts,
    const ConvRec*   recs
);
 
#endif
 