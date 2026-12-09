#ifndef ENGINE_UTIL_H
#define ENGINE_UTIL_H
 
// Small helpers shared by the c3k2 kernel and psa_block: packed-tensor copies between DDR and the
// on-chip buffers, and a 1x1 conv through the teammate's engine with the shape given at run time.
// Packed layout: NHWC, 16 channels per 128-bit word, word = pixel * (channels/16) + channel_block.
#include <cassert>
#include <cstdint>
#include "gemm_engine.h"
#include "conv_rec.h"
 
static int16_t   dummy_res_lut[EPI_RES_LUT_SIZE];  // only read when use_res_add is set
static word128_t unused_word[ENGINE_AUX_WORDS];  // same size as attention's attn_rhs: see conv_rec.h
 
static inline uint32_t blocks16(uint32_t c) { return (c + 15) / 16; }
 
// DDR <-> on-chip copy of a channel slice of a packed tensor.
//   DDR tensor has `pitch` words per pixel; the slice starts `woff` words into each pixel and is
//   `nw` words wide. The on-chip copy is dense: nw words per pixel.
static void load_slice(const word128_t *ddr, uint32_t base, word128_t *buf, uint32_t npix,
                       uint32_t pitch, uint32_t woff, uint32_t nw) {
#ifndef __SYNTHESIS__
    assert(npix * nw <= static_cast<uint32_t>(GEMM_MAX_ACT_WORDS) && "tensor exceeds on-chip buffer");
#endif
    for (uint32_t p = 0; p < npix; ++p)
        for (uint32_t b = 0; b < nw; ++b) {
#pragma HLS PIPELINE II=1
            buf[p * nw + b] = ddr[base + p * pitch + woff + b];
        }
}
 
static void store_slice(word128_t *ddr, uint32_t base, const word128_t *buf, uint32_t npix,
                        uint32_t pitch, uint32_t woff, uint32_t nw) {
    for (uint32_t p = 0; p < npix; ++p)
        for (uint32_t b = 0; b < nw; ++b) {
#pragma HLS PIPELINE II=1
            ddr[base + p * pitch + woff + b] = buf[p * nw + b];
        }
}
 
// 1x1 conv: in[npix][ic] -> out[npix][oc], parameters from record r
static void run_1x1(const word128_t *in, word128_t *out, uint32_t h, uint32_t w, uint32_t ic, uint32_t oc,
                    const ConvRec &r, const word256_t *w1x1, const int32_t *bias,
                    const uint16_t *req_m, const uint8_t *req_shift, const int8_t *luts,
                    EpilogueMode epi = EPI_SILU_INT8) {
// Always inline: a separate run_1x1 module would hold its own copy of the 1x1 engine.
#pragma HLS INLINE
    Conv1x1LayerCfg cfg;
    cfg.mode              = MODE_CONV1X1;
    cfg.epi_mode          = epi;
    cfg.in_h              = static_cast<uint16_t>(h);
    cfg.in_w              = static_cast<uint16_t>(w);
    cfg.ic                = static_cast<uint16_t>(ic);
    cfg.oc                = static_cast<uint16_t>(oc);
    cfg.weight_offset_256 = r.w_off;
    cfg.param_offset      = r.p_off;
    cfg.out_zp            = 0;
    cfg.use_res_add       = false;
    cfg.is_unsigned_act   = false;
    cfg.deconv_phase      = 0;
 
    conv1x1_gemm_engine(in, unused_word, unused_word, out, w1x1, bias, req_m, req_shift,
                        luts + r.lut_off, dummy_res_lut, cfg);
}
 
#endif
 