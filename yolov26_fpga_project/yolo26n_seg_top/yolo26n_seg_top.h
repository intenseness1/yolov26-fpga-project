#ifndef YOLO26N_SEG_TOP_H
#define YOLO26N_SEG_TOP_H

#include <cstdint>
#include "../gemm_engine/gemm_engine.h"
#include "../sppf_block/sppf.h"
#include "../spatial_ops/spatial_ops.h"

// ============================================================================
// Unified YOLO26n-seg (320x320, Full W8A8 INT8) Top-Level Accelerator
//
// Descriptor-driven execution over a single DDR activation arena (`act_ddr`)
// and shared weight/parameter pools. Every layer from L0 through L23 (Backbone,
// SPPF, C2PSA, FPN/PAN Neck, C3k2, Segment26 Box/Cls/Coeff, and Proto26) is
// expressed as a flat sequence of `YoloOpDesc` records sharing ONE hardware
// instance of each compute engine:
//   - conv1x1_gemm_engine (1x1 conv, 2x2 deconv, Attention QK/AV)
//   - conv3x3_silu        (3x3 conv stride 1/2, pad=1 + in_zp, optional res add)
//   - sppf_pool_concat    (SPPF 3x cascaded 5x5 maxpool + 512ch concat)
//   - spatial_ops_engine  (DWConv 3x3, Upsample 2x/4x, rescaled ElemAdd)
// ============================================================================

constexpr uint32_t YOLO_MAX_OPS         = 256; // Full YOLO26n-seg graph is ~165-190 ops
constexpr uint32_t YOLO_ATTN_MAX_TOKENS = 128; // 10x10 = 100 tokens @ 320x320 (P5)
constexpr uint32_t YOLO_ATTN_MAX_CH     = 128; // C2PSA / L22 PSA branch channels
constexpr uint32_t YOLO_ATTN_EXP_SIZE   = 512; // 512-entry integer exp(-i/32) LUT

enum YoloOpType : uint8_t {
    OP_CONV3X3     = 0, // Dense 3x3 s=1/2, pad=1 (in_zp), SiLU, optional in-place residual add
    OP_CONV1X1     = 1, // Dense 1x1 s=1, Linear/SiLU/FX16, optional fused res_lut shortcut add
    OP_DECONV2X2   = 2, // Proto26 ConvTranspose2d 2x2 s=2 (4-phase 1x1 pixel-shuffle on GEMM)
    OP_SPPF_POOL   = 3, // SPPF 3x cascaded 5x5 MaxPool + concat [x, p1, p2, p3] (128 -> 512 ch)
    OP_DWCONV3X3   = 4, // Depthwise 3x3 s=1 p=1 (in_zp), Linear or SiLU (Seg26.cv3 & Attn.pe)
    OP_UPSAMPLE_2X = 5, // Nearest-neighbor 2x spatial upsample (Neck L11/L14, Proto26 P4)
    OP_UPSAMPLE_4X = 6, // Nearest-neighbor 4x spatial upsample (Proto26 P5)
    OP_ELEM_ADD    = 7, // Rescaled INT8 elementwise add: out = clamp(in_a + res_lut[in_b + 128])
    OP_PSABLOCK    = 8, // Multi-head Attention (QK -> int Softmax -> AV) + DWConv PE on shared engines
    OP_CONCAT_COPY = 9  // Strided DDR channel-slice copy (builds C3k2/FPN/PAN concat tensors)
};

// Unified descriptor for one scheduled operation in `ops[]`.
// All activation offsets are in 128-bit NHWC-16 words (`word128_t`) inside `act_ddr[]`.
struct YoloOpDesc {
    uint8_t  op;              // YoloOpType
    uint8_t  epi_mode;        // EpilogueMode (0=Linear, 1=SiLU, 2=FX16, 3=Raw32)
    uint8_t  stride;          // 1 or 2 (OP_CONV3X3)
    uint8_t  flags;           // bit 0: use_res_add (CONV1X1/CONV3X3), bit 1: is_unsigned_act

    uint16_t in_h;            // Input spatial height
    uint16_t in_w;            // Input spatial width
    uint16_t out_h;           // Output spatial height (differs from in_h for s=2/upsample/deconv)
    uint16_t out_w;           // Output spatial width
    uint16_t ic;              // Input channels (or slice width in channels for OP_CONCAT_COPY)
    uint16_t oc;              // Output channels

    int8_t   in_zp;           // Quantized zero-point for pad=1 borders (CONV3X3 / DWCONV3X3)
    int8_t   out_zp;          // Output zero-point for EPI_LINEAR_INT8
    uint16_t src_pitch_w;     // Source pixel pitch in word128_t (0 -> dense ceil(ic/16))
    uint16_t dst_pitch_w;     // Dest pixel pitch in word128_t   (0 -> dense ceil(oc/16))
    uint16_t dst_ch_off_w;    // Dest channel offset in word128_t (for slice store / concat)

    // DDR activation arena offsets (in word128_t units)
    uint32_t in_a_off;        // Primary input tensor (or QKV input for OP_PSABLOCK)
    uint32_t in_b_off;        // Secondary input (residual shortcut for CONV1X1, or in_b for ELEM_ADD)
    uint32_t out_off;         // Output tensor (or scratch/output for OP_PSABLOCK)

    // Shared parameter pool offsets
    uint32_t weight_off;      // word256_t offset in weights_256[] (CONV1X1/CONV3X3/DECONV)
                              // OR word128_t offset in weights_dw[] (DWCONV3X3 / PSABLOCK PE)
    uint32_t param_off;       // Channel offset in bias_folded[], requant_m[], requant_shift[]
    uint32_t silu_lut_off;    // Element offset in silu_luts[] (multiple of 1024)
    uint32_t res_lut_off;     // Element offset in res_luts[]  (multiple of 256)

    // Auxiliary fields for OP_PSABLOCK (Attention QK/Softmax/AV + DWConv PE)
    uint16_t attn_nh;         // Number of heads (e.g. 2 for 128ch)
    uint16_t attn_kd;         // Key/Query dim per head (e.g. 32)
    uint16_t attn_hd;         // Value/Output dim per head (e.g. 64)
    uint16_t attn_pad;        // Alignment padding
    uint32_t attn_sm_param;   // Index in requant_m[]/requant_shift[] for softmax (m_idx, sh_idx)
    uint32_t attn_exp_off;    // Start index in requant_m[] of 512-entry exp LUT
    uint32_t attn_av_param;   // Param offset for AV linear requant (hd entries)
};

constexpr uint8_t  YOLO_FLAG_RES_ADD      = 0x01u;
constexpr uint8_t  YOLO_FLAG_UNSIGNED_ACT = 0x02u;
constexpr uint8_t  YOLO_FLAG_SKIP_LOAD    = 0x04u;
constexpr uint8_t  YOLO_FLAG_SKIP_STORE   = 0x08u;
constexpr uint8_t  YOLO_FLAG_SWAP_PQ      = 0x10u;
constexpr uint32_t YOLO_OP_U32_WORDS      = 18u;

// Packs one YoloOpDesc into 18 uint32_t words for a clean 32-bit AXI parameter bus.
inline void pack_yolo_op_desc(const YoloOpDesc& d, uint32_t out_w[YOLO_OP_U32_WORDS]) {
    out_w[0]  = static_cast<uint32_t>(d.op) |
                (static_cast<uint32_t>(d.epi_mode) << 8) |
                (static_cast<uint32_t>(d.stride) << 16) |
                (static_cast<uint32_t>(d.flags) << 24);
    out_w[1]  = static_cast<uint32_t>(d.in_h) | (static_cast<uint32_t>(d.in_w) << 16);
    out_w[2]  = static_cast<uint32_t>(d.out_h) | (static_cast<uint32_t>(d.out_w) << 16);
    out_w[3]  = static_cast<uint32_t>(d.ic) | (static_cast<uint32_t>(d.oc) << 16);
    out_w[4]  = static_cast<uint32_t>(static_cast<uint8_t>(d.in_zp)) |
                (static_cast<uint32_t>(static_cast<uint8_t>(d.out_zp)) << 8) |
                (static_cast<uint32_t>(d.dst_ch_off_w) << 16);
    out_w[5]  = static_cast<uint32_t>(d.src_pitch_w) | (static_cast<uint32_t>(d.dst_pitch_w) << 16);
    out_w[6]  = d.in_a_off;
    out_w[7]  = d.in_b_off;
    out_w[8]  = d.out_off;
    out_w[9]  = d.weight_off;
    out_w[10] = d.param_off;
    out_w[11] = d.silu_lut_off;
    out_w[12] = d.res_lut_off;
    out_w[13] = static_cast<uint32_t>(d.attn_nh) | (static_cast<uint32_t>(d.attn_kd) << 16);
    out_w[14] = static_cast<uint32_t>(d.attn_hd);
    out_w[15] = d.attn_sm_param;
    out_w[16] = d.attn_exp_off;
    out_w[17] = d.attn_av_param;
}

// Top-level synthesizable YOLO26n-seg accelerator entry point.
// Executes `num_ops` descriptors from `ops_u32[]` (18 uint32_t words/op) sequentially.
void yolo26n_seg_top(
    word128_t*        act_ddr,        // Unified activation arena (input, skips, scratch, outputs)
    const uint32_t*   ops_u32,        // Packed YoloOpDesc table (num_ops * YOLO_OP_U32_WORDS)
    const word256_t*  weights_256,    // Packed 1x1, 3x3, and 2x2-deconv weights
    const word128_t*  weights_dw,     // Packed depthwise 3x3 weights (Seg26.cv3 & Attn.pe)
    const int32_t*    bias_folded,    // Per-channel folded int32 biases
    const uint16_t*   requant_m,      // Per-channel Q16 requant multipliers + attention exp LUT
    const uint8_t*    requant_shift,  // Per-channel requant right-shifts
    const uint32_t*   silu_luts,      // Concatenated 1024-entry quantized SiLU LUTs (packed u32)
    const uint32_t*   res_luts,       // Concatenated 256-entry residual rescale LUTs (packed u32)
    uint32_t          num_ops         // Number of ops to execute (<= YOLO_MAX_OPS)
);

#endif // YOLO26N_SEG_TOP_H
