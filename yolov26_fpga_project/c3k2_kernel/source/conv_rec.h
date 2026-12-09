#ifndef CONV_REC_H
#define CONV_REC_H
 
#include <cstdint>
 
// Where one conv's parameters sit in the shared arrays.
//   w_off   : 1x1 convs -> 256-bit words into w1x1[] (engine DDR order)
//             3x3 convs -> int8 elements into w3x3[]  ([out][in][ky][kx])
//   p_off   : channel index into bias[], req_m[], req_shift[]  (shared by 1x1 and 3x3)
//   lut_off : element index into luts[] (1024 entries per SiLU table); for the attention "pe" record it is
//             instead the param index of hd entries (bias 0, m_av, sh_av) used by the engine's AV step
//   aux0/aux1 are used only by the depthwise "pe" record of an attention block:
//   aux0 = param index of two entries holding the attention requant constants,
//          entry 0: (req_m, req_shift) = (m_idx, sh_idx)   score difference -> exp table index
//          entry 1: (m_av, sh_av), kept for reference (the engine reads the hd-entry block at lut_off)
//   aux1 = param index of the 512-entry exp table (stored in req_m[])
struct ConvRec {
    uint32_t w_off;
    uint32_t p_off;
    uint32_t lut_off;
    uint32_t aux0;
    uint32_t aux1;
};
 
// Size of the engine's unused/auxiliary array arguments. EVERY conv1x1_gemm_engine call must pass arrays of
// this size for res_buf and attn_rhs_buf (including attention's attn_rhs): HLS clones the engine when
// call sites pass arrays of different sizes, and each clone is a full extra copy of the engine.
constexpr int ENGINE_AUX_WORDS = 512;
 
#endif
 