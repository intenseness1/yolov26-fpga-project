#ifndef SPATIAL_OPS_H
#define SPATIAL_OPS_H

#include <cstdint>
#include "../gemm_engine/gemm_engine.h"

// Compile-time maxima for YOLO26n-seg @ 320x320 spatial ops:
//   - DWConv 3x3: Seg26.cv3 (64/80 @ 40x40, 128/80 @ 20x20, 256/80 @ 10x10) + Attn.pe (128 @ 10x10)
//   - Upsample 2x/4x: Neck L11 (256 @ 10->20), L14 (128 @ 20->40), Proto26 P4 (64 @ 20->40), P5 (64 @ 10->40)
//   - ElemAdd: Proto26 multi-scale fusion (64 @ 40x40) & non-fused shortcuts
constexpr int SPATIAL_MAX_CH          = 256;
constexpr int SPATIAL_MAX_CH_BLKS     = SPATIAL_MAX_CH / GEMM_IC_LANES; // 16
constexpr int SPATIAL_DW_TAPS         = 9;                              // 3x3
constexpr int SPATIAL_MAX_DW_WEIGHTS  = SPATIAL_MAX_CH_BLKS * SPATIAL_DW_TAPS; // 144 x 128-bit words
constexpr int SPATIAL_MAX_ACT_WORDS   = GEMM_MAX_ACT_WORDS;             // 25,600 x 128-bit words = 400 KB

enum SpatialOpMode : uint8_t {
    SPATIAL_DWCONV3X3   = 0, // Depthwise 3x3 s=1 p=1 (in_zp border padding) + epilogue_int8 (Linear or SiLU)
    SPATIAL_UPSAMPLE_2X = 1, // Nearest-neighbor 2x spatial upsample (0 DSPs)
    SPATIAL_UPSAMPLE_4X = 2, // Nearest-neighbor 4x spatial upsample (0 DSPs)
    SPATIAL_ELEM_ADD    = 3  // Rescaled INT8 elementwise add: out = clamp(in_a + res_lut[in_b + 128])
};

struct SpatialOpCfg {
    SpatialOpMode mode;
    EpilogueMode  epi_mode;      // EPI_LINEAR_INT8 or EPI_SILU_INT8 (used by SPATIAL_DWCONV3X3)
    uint16_t      in_h, in_w;
    uint16_t      channels;      // Multiple of 16 (64, 80, 128, 256)
    uint32_t      weight_offset; // Start offset in weights_dw[] (in 128-bit words, [cb][ky*3+kx])
    uint32_t      param_offset;  // Start offset in bias/requant arrays (in channels)
    int8_t        in_zp;         // Quantized zero for 3x3 border padding
    int8_t        out_zp;        // Output zero-point for EPI_LINEAR_INT8
};

// Depthwise 3x3 s=1 p=1 on packed NHWC-16 (word128_t).
// Weights are packed as weights_dw[weight_offset + cb * 9 + ky * 3 + kx],
// where each word128_t holds the 16 int8 weights for channel block `cb` at tap (ky, kx).
void dwconv3x3(
    const word128_t*    in_buf,
    word128_t*          out_buf,
    const word128_t*    weights_dw,
    const int32_t*      bias_folded,
    const uint16_t*     requant_m,
    const uint8_t*      requant_shift,
    const int8_t        silu_lut[EPI_SILU_LUT_SIZE],
    const SpatialOpCfg& cfg
);

// Nearest-neighbor 2x or 4x spatial upsample on packed NHWC-16 (word128_t).
// `scale_shift` = 1 for 2x upsample, 2 for 4x upsample.
void upsample_nearest(
    const word128_t* in_buf,
    word128_t*       out_buf,
    uint16_t         in_h,
    uint16_t         in_w,
    uint16_t         channels,
    uint8_t          scale_shift
);

// Rescaled INT8 elementwise addition on packed NHWC-16 (word128_t):
// out[i] = clamp(in_a[i] + res_lut[in_b[i] + 128], -128, 127).
void elem_add_rescaled(
    const word128_t* in_a,
    const word128_t* in_b,
    word128_t*       out_buf,
    const int16_t    res_lut[EPI_RES_LUT_SIZE],
    uint16_t         in_h,
    uint16_t         in_w,
    uint16_t         channels
);

// Unified top-level dispatcher for Vitis HLS synthesis, co-sim, and yolo26n_seg_top integration.
void spatial_ops_engine(
    const word128_t*    in_a,
    const word128_t*    in_b,
    word128_t*          out_buf,
    const word128_t*    weights_dw,
    const int32_t*      bias_folded,
    const uint16_t*     requant_m,
    const uint8_t*      requant_shift,
    const int8_t        silu_lut[EPI_SILU_LUT_SIZE],
    const int16_t       res_lut[EPI_RES_LUT_SIZE],
    const SpatialOpCfg& cfg
);

#endif // SPATIAL_OPS_H
