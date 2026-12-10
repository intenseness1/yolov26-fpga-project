#include "yolo26n_seg_top.h"

// ============================================================================
// Part 2: On-Chip Working Buffers, DDR Slice Helpers & Single-Instance Wrappers
// ============================================================================

constexpr uint32_t YOLO_MAX_AUX_WORDS  = 6400; // Max res_buf / in_b size: 40x40 x 64ch (Proto26)
constexpr uint32_t YOLO_ATTN_RHS_WORDS = 512;  // max(128*32/16, 64*128/16) = 512 x 128-bit words

static inline uint32_t ceil_blks16(uint32_t ch) {
#pragma HLS INLINE
    return (ch + GEMM_IC_LANES - 1u) / GEMM_IC_LANES;
}

// Shared on-chip activation scratchpads (bound to URAM in yolo26n_seg_top):
//   bufP : primary input  (400 KB, 16 URAM)
//   bufQ : primary output (400 KB, 16 URAM)
//   bufR : secondary/residual input (100 KB, 4 URAM)
static word128_t bufP[GEMM_MAX_ACT_WORDS];
static word128_t bufQ[GEMM_MAX_ACT_WORDS];
static word128_t bufR[YOLO_MAX_AUX_WORDS];
static word128_t attn_rhs[YOLO_ATTN_RHS_WORDS];

// Small on-chip LUT caches (loaded once per op from DDR parameter pool)
static int8_t  local_silu_lut[EPI_SILU_LUT_SIZE];
static int16_t local_res_lut[EPI_RES_LUT_SIZE];

// Loads `npix` pixels, `nw` channel-blocks/pixel from `act_ddr[base_off + p*pitch + ch_off + b]`
// into dense on-chip `dst_buf[p*nw + b]`. When `pitch == 0`, treats source as dense (`pitch = nw`).
static void load_tensor_slice(
    const word128_t* act_ddr,
    uint32_t         base_off,
    word128_t*       dst_buf,
    uint32_t         npix,
    uint32_t         src_pitch_w,
    uint32_t         src_ch_off_w,
    uint32_t         nw
) {
#pragma HLS INLINE off
    const uint32_t pitch = (src_pitch_w == 0u) ? nw : src_pitch_w;
    LOAD_PIX:
    for (uint32_t p = 0; p < npix; ++p) {
#pragma HLS LOOP_TRIPCOUNT min=100 max=6400
        LOAD_BLK:
        for (uint32_t b = 0; b < nw; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=16
#pragma HLS PIPELINE II=1
            dst_buf[p * nw + b] = act_ddr[base_off + p * pitch + src_ch_off_w + b];
        }
    }
}

// Stores dense on-chip `src_buf[p*nw + b]` into `act_ddr[base_off + p*pitch + ch_off + b]`.
// When `pitch == 0`, writes densely (`pitch = nw`).
static void store_tensor_slice(
    word128_t*       act_ddr,
    uint32_t         base_off,
    const word128_t* src_buf,
    uint32_t         npix,
    uint32_t         dst_pitch_w,
    uint32_t         dst_ch_off_w,
    uint32_t         nw
) {
#pragma HLS INLINE off
    const uint32_t pitch = (dst_pitch_w == 0u) ? nw : dst_pitch_w;
    STORE_PIX:
    for (uint32_t p = 0; p < npix; ++p) {
#pragma HLS LOOP_TRIPCOUNT min=100 max=6400
        STORE_BLK:
        for (uint32_t b = 0; b < nw; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=16
#pragma HLS PIPELINE II=1
            act_ddr[base_off + p * pitch + dst_ch_off_w + b] = src_buf[p * nw + b];
        }
    }
}

// Loads 1024-entry SiLU LUT and/or 256-entry residual rescale LUT into on-chip BRAM caches.
static void load_op_luts(
    const int8_t*  silu_luts,
    const int16_t* res_luts,
    uint32_t       silu_off,
    uint32_t       res_off,
    bool           need_silu,
    bool           need_res
) {
#pragma HLS INLINE off
    if (need_silu) {
        LOAD_SILU:
        for (uint32_t i = 0; i < EPI_SILU_LUT_SIZE; ++i) {
#pragma HLS PIPELINE II=1
            local_silu_lut[i] = silu_luts[silu_off + i];
        }
    }
    if (need_res) {
        LOAD_RES:
        for (uint32_t i = 0; i < EPI_RES_LUT_SIZE; ++i) {
#pragma HLS PIPELINE II=1
            local_res_lut[i] = res_luts[res_off + i];
        }
    }
}

// Out-of-line single-instance wrappers so Vitis HLS shares ONE hardware copy of each engine
// across every opcode in the top-level dispatcher (enforced via ALLOCATION limit=1).
static void run_gemm_engine(
    const word128_t*       in_buf,
    const word128_t*       res_buf,
    const word128_t*       rhs_buf,
    word128_t*             out_buf,
    const word256_t*       weights_256,
    const int32_t*         bias_folded,
    const uint16_t*        requant_m,
    const uint8_t*         requant_shift,
    const Conv1x1LayerCfg& cfg
) {
#pragma HLS INLINE off
    conv1x1_gemm_engine(in_buf, res_buf, rhs_buf, out_buf, weights_256,
                        bias_folded, requant_m, requant_shift,
                        local_silu_lut, local_res_lut, cfg);
}

static void run_conv3x3_engine(
    const word128_t*  in_ddr,
    const word256_t*  weights_256,
    const int32_t*    bias_folded,
    const uint16_t*   requant_m,
    const uint8_t*    requant_shift,
    word128_t*        out_buf,
    const Conv3x3Cfg& cfg
) {
#pragma HLS INLINE off
    conv3x3_silu(in_ddr, weights_256, bias_folded, requant_m, requant_shift,
                 local_silu_lut, out_buf, cfg);
}

static void run_spatial_engine(
    const word128_t*    in_a,
    const word128_t*    in_b,
    word128_t*          out_buf,
    const word128_t*    weights_dw,
    const int32_t*      bias_folded,
    const uint16_t*     requant_m,
    const uint8_t*      requant_shift,
    const SpatialOpCfg& cfg
) {
#pragma HLS INLINE off
    spatial_ops_engine(in_a, in_b, out_buf, weights_dw, bias_folded, requant_m,
                       requant_shift, local_silu_lut, local_res_lut, cfg);
}

// ============================================================================
// Part 3: Dense Conv, Deconv 2x2, SPPF Pool, Spatial Ops & Concat Handlers
// ============================================================================

static void exec_conv3x3(
    word128_t*        act_ddr,
    const word256_t*  weights_256,
    const int32_t*    bias_folded,
    const uint16_t*   requant_m,
    const uint8_t*    requant_shift,
    const int8_t*     silu_luts,
    const int16_t*    res_luts,
    const YoloOpDesc& d
) {
#pragma HLS INLINE
    const uint32_t out_npix = static_cast<uint32_t>(d.out_h) * d.out_w;
    const uint32_t out_nw   = ceil_blks16(d.oc);
    const bool     use_res  = (d.flags & YOLO_FLAG_RES_ADD) != 0u;

    load_op_luts(silu_luts, res_luts, d.silu_lut_off, 0u, true, false);
    if (use_res) {
        load_tensor_slice(act_ddr, d.out_off, bufQ, out_npix, d.dst_pitch_w, d.dst_ch_off_w, out_nw);
    }

    Conv3x3Cfg cfg;
    cfg.in_dim      = d.in_h;
    cfg.out_dim     = d.out_h;
    cfg.ic          = d.ic;
    cfg.oc          = d.oc;
    cfg.stride      = d.stride;
    cfg.in_zp       = d.in_zp;
    cfg.use_res_add = use_res;

    run_conv3x3_engine(act_ddr + d.in_a_off, weights_256 + d.weight_off,
                       bias_folded + d.param_off, requant_m + d.param_off,
                       requant_shift + d.param_off, bufQ, cfg);

    store_tensor_slice(act_ddr, d.out_off, bufQ, out_npix, d.dst_pitch_w, d.dst_ch_off_w, out_nw);
}

static void exec_conv1x1_or_deconv(
    word128_t*        act_ddr,
    const word256_t*  weights_256,
    const int32_t*    bias_folded,
    const uint16_t*   requant_m,
    const uint8_t*    requant_shift,
    const int8_t*     silu_luts,
    const int16_t*    res_luts,
    const YoloOpDesc& d
) {
#pragma HLS INLINE
    const uint32_t in_npix  = static_cast<uint32_t>(d.in_h) * d.in_w;
    const uint32_t out_npix = static_cast<uint32_t>(d.out_h) * d.out_w;
    const uint32_t in_nw    = ceil_blks16(d.ic);
    const uint32_t out_nw   = ceil_blks16(d.oc);
    const bool     use_res  = (d.flags & YOLO_FLAG_RES_ADD) != 0u;
    const bool     need_sil = (d.epi_mode == EPI_SILU_INT8);

    load_tensor_slice(act_ddr, d.in_a_off, bufP, in_npix, d.src_pitch_w, 0u, in_nw);
    load_op_luts(silu_luts, res_luts, d.silu_lut_off, d.res_lut_off, need_sil, use_res);
    if (use_res) {
        load_tensor_slice(act_ddr, d.in_b_off, bufR, out_npix, 0u, 0u, out_nw);
    }

    Conv1x1LayerCfg cfg;
    cfg.mode              = (d.op == OP_DECONV2X2) ? MODE_DECONV2X2 : MODE_CONV1X1;
    cfg.epi_mode          = static_cast<EpilogueMode>(d.epi_mode);
    cfg.in_h              = d.in_h;
    cfg.in_w              = d.in_w;
    cfg.ic                = d.ic;
    cfg.oc                = d.oc;
    cfg.weight_offset_256 = d.weight_off;
    cfg.param_offset      = d.param_off;
    cfg.out_zp            = d.out_zp;
    cfg.use_res_add       = use_res;
    cfg.is_unsigned_act   = (d.flags & YOLO_FLAG_UNSIGNED_ACT) != 0u;
    cfg.deconv_phase      = 0;

    if (d.op == OP_DECONV2X2) {
        const uint32_t phase_w_stride = out_nw * in_nw * GEMM_BEATS_PER_BLK;
        DECONV_PHASES:
        for (uint8_t phase = 0; phase < 4; ++phase) {
#pragma HLS UNROLL off
            cfg.deconv_phase      = phase;
            cfg.weight_offset_256 = d.weight_off + static_cast<uint32_t>(phase) * phase_w_stride;
            run_gemm_engine(bufP, bufR, attn_rhs, bufQ, weights_256,
                            bias_folded, requant_m, requant_shift, cfg);
        }
    } else {
        run_gemm_engine(bufP, bufR, attn_rhs, bufQ, weights_256,
                        bias_folded, requant_m, requant_shift, cfg);
    }

    const uint32_t out_store_nw = (d.epi_mode == EPI_HEAD_FX16) ? (out_nw * 2u) : out_nw;
    store_tensor_slice(act_ddr, d.out_off, bufQ, out_npix, d.dst_pitch_w, d.dst_ch_off_w, out_store_nw);
}

static void exec_sppf_pool(word128_t* act_ddr, const YoloOpDesc& d) {
#pragma HLS INLINE
    load_tensor_slice(act_ddr, d.in_a_off, bufP, spatial_size, 0u, 0u, channel_blocks);
    sppf_pool_concat(bufP, bufQ);
    store_tensor_slice(act_ddr, d.out_off, bufQ, spatial_size, 0u, 0u, 4u * channel_blocks);
}

static void exec_spatial_op(
    word128_t*        act_ddr,
    const word128_t*  weights_dw,
    const int32_t*    bias_folded,
    const uint16_t*   requant_m,
    const uint8_t*    requant_shift,
    const int8_t*     silu_luts,
    const int16_t*    res_luts,
    const YoloOpDesc& d
) {
#pragma HLS INLINE
    const uint32_t in_npix  = static_cast<uint32_t>(d.in_h) * d.in_w;
    const uint32_t out_npix = static_cast<uint32_t>(d.out_h) * d.out_w;
    const uint32_t nw       = ceil_blks16(d.ic);
    const bool     is_dw    = (d.op == OP_DWCONV3X3);
    const bool     is_add   = (d.op == OP_ELEM_ADD);

    load_tensor_slice(act_ddr, d.in_a_off, bufP, in_npix, d.src_pitch_w, 0u, nw);
    if (is_add) {
        load_tensor_slice(act_ddr, d.in_b_off, bufR, in_npix, 0u, 0u, nw);
    }
    load_op_luts(silu_luts, res_luts, d.silu_lut_off, d.res_lut_off,
                 is_dw && (d.epi_mode == EPI_SILU_INT8), is_add);

    SpatialOpCfg scfg;
    if (d.op == OP_DWCONV3X3) {
        scfg.mode = SPATIAL_DWCONV3X3;
    } else if (d.op == OP_UPSAMPLE_2X) {
        scfg.mode = SPATIAL_UPSAMPLE_2X;
    } else if (d.op == OP_UPSAMPLE_4X) {
        scfg.mode = SPATIAL_UPSAMPLE_4X;
    } else {
        scfg.mode = SPATIAL_ELEM_ADD;
    }
    scfg.epi_mode      = static_cast<EpilogueMode>(d.epi_mode);
    scfg.in_h          = d.in_h;
    scfg.in_w          = d.in_w;
    scfg.channels      = d.ic;
    scfg.weight_offset = d.weight_off;
    scfg.param_offset  = d.param_off;
    scfg.in_zp         = d.in_zp;
    scfg.out_zp        = d.out_zp;

    run_spatial_engine(bufP, bufR, bufQ, weights_dw, bias_folded, requant_m, requant_shift, scfg);
    store_tensor_slice(act_ddr, d.out_off, bufQ, out_npix, d.dst_pitch_w, d.dst_ch_off_w, nw);
}

static void exec_concat_copy(word128_t* act_ddr, const YoloOpDesc& d) {
#pragma HLS INLINE
    const uint32_t npix = static_cast<uint32_t>(d.in_h) * d.in_w;
    const uint32_t nw   = ceil_blks16(d.ic);
    load_tensor_slice(act_ddr, d.in_a_off, bufP, npix, d.src_pitch_w, 0u, nw);
    store_tensor_slice(act_ddr, d.out_off, bufP, npix, d.dst_pitch_w, d.dst_ch_off_w, nw);
}
