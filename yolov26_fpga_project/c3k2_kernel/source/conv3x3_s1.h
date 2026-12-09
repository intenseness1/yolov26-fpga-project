#ifndef CONV3X3_S1_H
#define CONV3X3_S1_H
 
// Stride-1, pad-1 (same-size) variant of the 3x3 conv block (conv_layer.cpp), used by the C3k2 inner
// convs. Same data layouts as conv3x3_silu (see Conv3x3Cfg in gemm_engine.h); in_dim == out_dim,
// ic, oc <= 128. residual == true: output = sat_add(output, conv result) in place. input != output.
#include "gemm_engine.h"
 
void conv3x3_silu(
    const word128_t*  input,
    const word256_t*  weights,
    const int32_t*    bias_folded,
    const uint16_t*   requant_m,
    const uint8_t*    requant_shift,
    const int8_t      silu_lut[EPI_SILU_LUT_SIZE],
    word128_t*        output,
    bool              residual,
    const Conv3x3Cfg& cfg
);
 
#endif
 