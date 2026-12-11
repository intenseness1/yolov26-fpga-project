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
    const word128_t* __restrict__ act_ddr,
    uint32_t                      base_off,
    word128_t* __restrict__       dst_buf,
    uint32_t                      npix,
    uint32_t                      src_pitch_w,
    uint32_t                      src_ch_off_w,
    uint32_t                      nw
) {
#pragma HLS INLINE off
    const uint32_t pitch = (src_pitch_w == 0u) ? nw : src_pitch_w;
    if (pitch == nw) {
        const uint32_t                total   = npix * nw;
        const word128_t* __restrict__ src_ptr = act_ddr + (base_off + src_ch_off_w);
        LOAD_FLAT:
        for (uint32_t i = 0; i < total; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=100 max=25600
#pragma HLS PIPELINE II=1
            dst_buf[i] = src_ptr[i];
        }
    } else {
        LOAD_PIX:
        for (uint32_t p = 0; p < npix; ++p) {
#pragma HLS LOOP_TRIPCOUNT min=100 max=6400
            const word128_t* __restrict__ src_row = act_ddr + (base_off + p * pitch + src_ch_off_w);
            const uint32_t                dst_row = p * nw;
            LOAD_BLK:
            for (uint32_t b = 0; b < nw; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=16
#pragma HLS PIPELINE II=1
                dst_buf[dst_row + b] = src_row[b];
            }
        }
    }
}

// Stores dense on-chip `src_buf[p*nw + b]` into `act_ddr[base_off + p*pitch + ch_off + b]`.
// When `pitch == 0`, writes densely (`pitch = nw`).
static void store_tensor_slice(
    word128_t* __restrict__       act_ddr,
    uint32_t                      base_off,
    const word128_t* __restrict__ src_buf,
    uint32_t                      npix,
    uint32_t                      dst_pitch_w,
    uint32_t                      dst_ch_off_w,
    uint32_t                      nw
) {
#pragma HLS INLINE off
    const uint32_t pitch = (dst_pitch_w == 0u) ? nw : dst_pitch_w;
    if (pitch == nw) {
        const uint32_t          total   = npix * nw;
        word128_t* __restrict__ dst_ptr = act_ddr + (base_off + dst_ch_off_w);
        STORE_FLAT:
        for (uint32_t i = 0; i < total; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=100 max=25600
#pragma HLS PIPELINE II=1
            dst_ptr[i] = src_buf[i];
        }
    } else {
        STORE_PIX:
        for (uint32_t p = 0; p < npix; ++p) {
#pragma HLS LOOP_TRIPCOUNT min=100 max=6400
            word128_t* __restrict__ dst_row = act_ddr + (base_off + p * pitch + dst_ch_off_w);
            const uint32_t          src_row = p * nw;
            STORE_BLK:
            for (uint32_t b = 0; b < nw; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=16
#pragma HLS PIPELINE II=1
                dst_row[b] = src_buf[src_row + b];
            }
        }
    }
}

// Loads 1024-entry SiLU LUT and/or 256-entry residual rescale LUT into on-chip BRAM caches.
static void load_op_luts(
    const uint32_t* __restrict__ silu_luts,
    const uint32_t* __restrict__ res_luts,
    uint32_t                     silu_off,
    uint32_t                     res_off,
    bool                         need_silu,
    bool                         need_res
) {
#pragma HLS INLINE off
    if (need_silu) {
        const uint32_t* __restrict__ silu_ptr = silu_luts + (silu_off >> 2);
        LOAD_SILU:
        for (uint32_t i = 0; i < (EPI_SILU_LUT_SIZE >> 2); ++i) {
#pragma HLS PIPELINE II=1
            const uint32_t w = silu_ptr[i];
            local_silu_lut[i * 4 + 0] = static_cast<int8_t>(w & 0xFFu);
            local_silu_lut[i * 4 + 1] = static_cast<int8_t>((w >> 8) & 0xFFu);
            local_silu_lut[i * 4 + 2] = static_cast<int8_t>((w >> 16) & 0xFFu);
            local_silu_lut[i * 4 + 3] = static_cast<int8_t>((w >> 24) & 0xFFu);
        }
    }
    if (need_res) {
        const uint32_t* __restrict__ res_ptr = res_luts + (res_off >> 1);
        LOAD_RES:
        for (uint32_t i = 0; i < (EPI_RES_LUT_SIZE >> 1); ++i) {
#pragma HLS PIPELINE II=1
            const uint32_t w = res_ptr[i];
            local_res_lut[i * 2 + 0] = static_cast<int16_t>(w & 0xFFFFu);
            local_res_lut[i * 2 + 1] = static_cast<int16_t>((w >> 16) & 0xFFFFu);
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
    const word128_t*  in_uram,
    const word256_t*  weights_256,
    const int32_t*    bias_folded,
    const uint16_t*   requant_m,
    const uint8_t*    requant_shift,
    word128_t*        out_buf,
    const Conv3x3Cfg& cfg
) {
#pragma HLS INLINE off
    conv3x3_silu(in_ddr, weights_256, bias_folded, requant_m, requant_shift,
                 local_silu_lut, out_buf, cfg, in_uram);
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
    const uint32_t*   silu_luts,
    const uint32_t*   res_luts,
    const YoloOpDesc& d
) {
#pragma HLS INLINE
    const uint32_t in_npix     = static_cast<uint32_t>(d.in_h) * d.in_w;
    const uint32_t in_nw       = ceil_blks16(d.ic);
    const uint32_t out_npix    = static_cast<uint32_t>(d.out_h) * d.out_w;
    const uint32_t out_nw      = ceil_blks16(d.oc);
    const bool     use_res     = (d.flags & YOLO_FLAG_RES_ADD) != 0u;
    const bool     skip_load   = (d.flags & YOLO_FLAG_SKIP_LOAD) != 0u;
    const bool     skip_store  = (d.flags & YOLO_FLAG_SKIP_STORE) != 0u;
    const bool     swap_pq     = (d.flags & YOLO_FLAG_SWAP_PQ) != 0u;
    const bool     use_uram_in = (in_npix * in_nw <= GEMM_MAX_ACT_WORDS);

    if (use_uram_in && !skip_load) {
        if (swap_pq) {
            load_tensor_slice(act_ddr, d.in_a_off, bufQ, in_npix, d.src_pitch_w, 0u, in_nw);
        } else {
            load_tensor_slice(act_ddr, d.in_a_off, bufP, in_npix, d.src_pitch_w, 0u, in_nw);
        }
    }
    load_op_luts(silu_luts, res_luts, d.silu_lut_off, 0u, true, false);
    if (use_res) {
        if (swap_pq) {
            load_tensor_slice(act_ddr, d.out_off, bufP, out_npix, d.dst_pitch_w, d.dst_ch_off_w, out_nw);
        } else {
            load_tensor_slice(act_ddr, d.out_off, bufQ, out_npix, d.dst_pitch_w, d.dst_ch_off_w, out_nw);
        }
    }

    Conv3x3Cfg cfg;
    cfg.in_dim      = d.in_h;
    cfg.out_dim     = d.out_h;
    cfg.ic          = d.ic;
    cfg.oc          = d.oc;
    cfg.stride      = d.stride;
    cfg.in_zp       = d.in_zp;
    cfg.use_res_add = use_res;
    cfg.use_uram_in = use_uram_in;

    if (swap_pq) {
        run_conv3x3_engine(act_ddr + d.in_a_off, bufQ, weights_256 + d.weight_off,
                           bias_folded + d.param_off, requant_m + d.param_off,
                           requant_shift + d.param_off, bufP, cfg);
        if (!skip_store) {
            store_tensor_slice(act_ddr, d.out_off, bufP, out_npix, d.dst_pitch_w, d.dst_ch_off_w, out_nw);
        }
    } else {
        run_conv3x3_engine(act_ddr + d.in_a_off, bufP, weights_256 + d.weight_off,
                           bias_folded + d.param_off, requant_m + d.param_off,
                           requant_shift + d.param_off, bufQ, cfg);
        if (!skip_store) {
            store_tensor_slice(act_ddr, d.out_off, bufQ, out_npix, d.dst_pitch_w, d.dst_ch_off_w, out_nw);
        }
    }
}

static void exec_conv1x1_or_deconv(
    word128_t*        act_ddr,
    const word256_t*  weights_256,
    const int32_t*    bias_folded,
    const uint16_t*   requant_m,
    const uint8_t*    requant_shift,
    const uint32_t*   silu_luts,
    const uint32_t*   res_luts,
    const YoloOpDesc& d
) {
#pragma HLS INLINE
    const uint32_t in_npix    = static_cast<uint32_t>(d.in_h) * d.in_w;
    const uint32_t out_npix   = static_cast<uint32_t>(d.out_h) * d.out_w;
    const uint32_t in_nw      = ceil_blks16(d.ic);
    const uint32_t out_nw     = ceil_blks16(d.oc);
    const bool     use_res    = (d.flags & YOLO_FLAG_RES_ADD) != 0u;
    const bool     skip_load  = (d.flags & YOLO_FLAG_SKIP_LOAD) != 0u;
    const bool     skip_store = (d.flags & YOLO_FLAG_SKIP_STORE) != 0u;
    const bool     swap_pq    = (d.flags & YOLO_FLAG_SWAP_PQ) != 0u;
    const bool     need_sil   = (d.epi_mode == EPI_SILU_INT8);

    if (!skip_load) {
        if (swap_pq) {
            load_tensor_slice(act_ddr, d.in_a_off, bufQ, in_npix, d.src_pitch_w, 0u, in_nw);
        } else {
            load_tensor_slice(act_ddr, d.in_a_off, bufP, in_npix, d.src_pitch_w, 0u, in_nw);
        }
    }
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
            cfg.param_offset      = d.param_off + static_cast<uint32_t>(phase) * d.oc;
            if (swap_pq) {
                run_gemm_engine(bufQ, bufR, attn_rhs, bufP, weights_256,
                                bias_folded, requant_m, requant_shift, cfg);
            } else {
                run_gemm_engine(bufP, bufR, attn_rhs, bufQ, weights_256,
                                bias_folded, requant_m, requant_shift, cfg);
            }
        }
    } else {
        if (swap_pq) {
            run_gemm_engine(bufQ, bufR, attn_rhs, bufP, weights_256,
                            bias_folded, requant_m, requant_shift, cfg);
        } else {
            run_gemm_engine(bufP, bufR, attn_rhs, bufQ, weights_256,
                            bias_folded, requant_m, requant_shift, cfg);
        }
    }

    const uint32_t out_store_nw = (d.epi_mode == EPI_HEAD_FX16) ? (out_nw * 2u) : out_nw;
    if (!skip_store) {
        if (swap_pq) {
            store_tensor_slice(act_ddr, d.out_off, bufP, out_npix, d.dst_pitch_w, d.dst_ch_off_w, out_store_nw);
        } else {
            store_tensor_slice(act_ddr, d.out_off, bufQ, out_npix, d.dst_pitch_w, d.dst_ch_off_w, out_store_nw);
        }
    }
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
    const uint32_t*   silu_luts,
    const uint32_t*   res_luts,
    const YoloOpDesc& d
) {
#pragma HLS INLINE
    const uint32_t in_npix    = static_cast<uint32_t>(d.in_h) * d.in_w;
    const uint32_t out_npix   = static_cast<uint32_t>(d.out_h) * d.out_w;
    const uint32_t nw         = ceil_blks16(d.ic);
    const bool     is_dw      = (d.op == OP_DWCONV3X3);
    const bool     is_add     = (d.op == OP_ELEM_ADD);
    const bool     skip_load  = (d.flags & YOLO_FLAG_SKIP_LOAD) != 0u;
    const bool     skip_store = (d.flags & YOLO_FLAG_SKIP_STORE) != 0u;
    const bool     swap_pq    = (d.flags & YOLO_FLAG_SWAP_PQ) != 0u;

    if (!skip_load) {
        if (swap_pq) {
            load_tensor_slice(act_ddr, d.in_a_off, bufQ, in_npix, d.src_pitch_w, 0u, nw);
        } else {
            load_tensor_slice(act_ddr, d.in_a_off, bufP, in_npix, d.src_pitch_w, 0u, nw);
        }
    }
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

    if (swap_pq) {
        run_spatial_engine(bufQ, bufR, bufP, weights_dw, bias_folded, requant_m, requant_shift, scfg);
        if (!skip_store) {
            store_tensor_slice(act_ddr, d.out_off, bufP, out_npix, d.dst_pitch_w, d.dst_ch_off_w, nw);
        }
    } else {
        run_spatial_engine(bufP, bufR, bufQ, weights_dw, bias_folded, requant_m, requant_shift, scfg);
        if (!skip_store) {
            store_tensor_slice(act_ddr, d.out_off, bufQ, out_npix, d.dst_pitch_w, d.dst_ch_off_w, nw);
        }
    }
}

static void exec_concat_copy(word128_t* act_ddr, const YoloOpDesc& d) {
#pragma HLS INLINE
    const uint32_t npix = static_cast<uint32_t>(d.in_h) * d.in_w;
    const uint32_t nw   = ceil_blks16(d.ic);
    load_tensor_slice(act_ddr, d.in_a_off, bufP, npix, d.src_pitch_w, 0u, nw);
    store_tensor_slice(act_ddr, d.out_off, bufP, npix, d.dst_pitch_w, d.dst_ch_off_w, nw);
}

// ============================================================================
// Part 4: Unified PSABlock / Multi-Head Attention + DWConv PE Handler
//   Covers both L10 (C2PSA) and L22 (C3k2 attn=True) on shared GEMM + spatial_ops.
//   Uses bufR[0..2047] for QKV and bufR[2048..3071] for packed O (saves 39 BRAMs).
// ============================================================================

constexpr uint32_t ATTN_O_BASE = 2048; // Offset inside bufR[] for packed attention output O

static void exec_psablock(
    word128_t*        act_ddr,
    const word256_t*  weights_256,
    const word128_t*  weights_dw,
    const int32_t*    bias_folded,
    const uint16_t*   requant_m,
    const uint8_t*    requant_shift,
    const YoloOpDesc& d
) {
// Must inline into yolo26n_seg_top so run_gemm_engine and run_spatial_engine share ONE instance!
#pragma HLS INLINE
    const uint32_t N        = static_cast<uint32_t>(d.in_h) * d.in_w;
    const uint32_t nh       = d.attn_nh;
    const uint32_t kd       = d.attn_kd;
    const uint32_t hd       = d.attn_hd;
    const uint32_t ch       = nh * hd;
    const uint32_t c_blks   = ceil_blks16(ch);
    const uint32_t sw_w     = (2u * kd + hd) / GEMM_IC_LANES; // QKV words per head
    const uint32_t nwq      = nh * sw_w;                      // QKV words per token
    const uint32_t kb       = kd / GEMM_IC_LANES;
    const uint32_t hb       = hd / GEMM_IC_LANES;
    const uint32_t nb       = ceil_blks16(N);

    // 1) Load packed QKV tensor into bufR[0..] and 512-entry exp LUT into BRAM
    load_tensor_slice(act_ddr, d.in_a_off, bufR, N, d.src_pitch_w, 0u, nwq);

    const uint16_t m_idx  = requant_m[d.attn_sm_param];
    const uint8_t  sh_idx = requant_shift[d.attn_sm_param];
    uint16_t exp_lut[YOLO_ATTN_EXP_SIZE];
    ATTN_LOAD_EXP:
    for (uint32_t i = 0; i < YOLO_ATTN_EXP_SIZE; ++i) {
#pragma HLS PIPELINE II=1
        exp_lut[i] = requant_m[d.attn_exp_off + i];
    }

    Conv1x1LayerCfg gcfg;
    gcfg.in_h              = d.in_h;
    gcfg.in_w              = d.in_w;
    gcfg.weight_offset_256 = 0u;
    gcfg.out_zp            = 0;
    gcfg.use_res_add       = false;
    gcfg.deconv_phase      = 0;

    // 2) Per-head attention: S = Q^T @ K -> integer Softmax -> O_h = P @ V
    ATTN_HEAD:
    for (uint32_t h = 0; h < nh; ++h) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=2
        // 2a) Extract Q -> bufP and K -> attn_rhs (128-bit word copies)
        ATTN_QK_COPY:
        for (uint32_t b = 0; b < N; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=100 max=128
            for (uint32_t blk = 0; blk < kb; ++blk) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=2
#pragma HLS PIPELINE II=1
                bufP[b * kb + blk]     = bufR[b * nwq + h * sw_w + blk];
                attn_rhs[b * kb + blk] = bufR[b * nwq + h * sw_w + kb + blk];
            }
        }

        // 2b) Q^T @ K on shared GEMM (raw int32 scores -> bufQ)
        gcfg.mode            = MODE_ATTN_QK;
        gcfg.epi_mode        = EPI_RAW_INT32;
        gcfg.ic              = static_cast<uint16_t>(kd);
        gcfg.oc              = static_cast<uint16_t>(N);
        gcfg.param_offset    = 0u;
        gcfg.is_unsigned_act = false;
        run_gemm_engine(bufP, bufR, attn_rhs, bufQ, weights_256,
                        bias_folded, requant_m, requant_shift, gcfg);

        // 2c) 3-pass pure-integer Softmax over keys (bufQ -> packed uint8 P in bufP)
        ATTN_SM_ROW:
        for (uint32_t a = 0; a < N; ++a) {
#pragma HLS LOOP_TRIPCOUNT min=100 max=128
            uint16_t e[YOLO_ATTN_MAX_TOKENS];
            const uint32_t row = a * nb * 4u;

            int32_t amax = -2147483647 - 1;
            ATTN_SM_MAX:
            for (uint32_t b = 0; b < N; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=100 max=128
#pragma HLS PIPELINE II=1
                const int32_t s = get_lane_i32(bufQ[row + (b >> 2)], static_cast<int>(b & 3u));
                if (s > amax) amax = s;
            }

            uint32_t sum = 0u;
            ATTN_SM_EXP:
            for (uint32_t b = 0; b < N; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=100 max=128
#pragma HLS PIPELINE II=1
                const int32_t  s   = get_lane_i32(bufQ[row + (b >> 2)], static_cast<int>(b & 3u));
                const int32_t  idx = epilogue_requant_lane(amax - s, m_idx, sh_idx);
                const uint16_t ev  = (idx >= static_cast<int32_t>(YOLO_ATTN_EXP_SIZE))
                                     ? static_cast<uint16_t>(0) : exp_lut[idx];
                e[b] = ev;
                sum += ev;
            }

            const uint32_t recip = (255u << 24) / sum;
            word128_t wp = make_zero_word128();
            ATTN_SM_NORM:
            for (uint32_t b = 0; b < nb * 16u; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=112 max=128
#pragma HLS PIPELINE II=1
                const uint32_t l  = b & 15u;
                const uint32_t ev = (b < N) ? static_cast<uint32_t>(e[b]) : 0u;
                const uint32_t pv = (ev * recip + (1u << 23)) >> 24;
                if (l == 0u) wp = make_zero_word128();
                set_lane_u8(wp, static_cast<int>(l), static_cast<uint8_t>(pv > 255u ? 255u : pv));
                if (l == 15u) bufP[a * nb + (b >> 4)] = wp;
            }
        }

        // 2d) Transpose V from bufR into attn_rhs as V^T [hd][N/16] (16x16 byte tiles)
        ATTN_VT_JB:
        for (uint32_t jb = 0; jb < nb; ++jb) {
#pragma HLS LOOP_TRIPCOUNT min=7 max=8
            ATTN_VT_J:
            for (uint32_t j = 0; j < hb; ++j) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=4
                word128_t t[16];
#pragma HLS ARRAY_PARTITION variable=t complete dim=1
                ATTN_VT_RD:
                for (uint32_t k = 0; k < 16u; ++k) {
#pragma HLS PIPELINE II=1
                    const uint32_t b = jb * 16u + k;
                    t[k] = (b < N) ? bufR[b * nwq + h * sw_w + 2u * kb + j] : make_zero_word128();
                }
                ATTN_VT_WR:
                for (uint32_t l = 0; l < 16u; ++l) {
#pragma HLS PIPELINE II=1
                    word128_t wv = make_zero_word128();
                    for (uint32_t k = 0; k < 16u; ++k) {
#pragma HLS UNROLL
                        set_lane_i8(wv, static_cast<int>(k), get_lane_i8(t[k], static_cast<int>(l)));
                    }
                    attn_rhs[(j * 16u + l) * nb + jb] = wv;
                }
            }
        }

        // 2e) P @ V on shared GEMM (unsigned uint8 P x int8 V^T -> int8 O_h in bufQ)
        gcfg.mode            = MODE_ATTN_AV;
        gcfg.epi_mode        = EPI_LINEAR_INT8;
        gcfg.ic              = static_cast<uint16_t>(nb * 16u);
        gcfg.oc              = static_cast<uint16_t>(hd);
        gcfg.param_offset    = d.attn_av_param;
        gcfg.is_unsigned_act = true;
        run_gemm_engine(bufP, bufR, attn_rhs, bufQ, weights_256,
                        bias_folded, requant_m, requant_shift, gcfg);

        // 2f) Save packed head output O_h directly into bufR[ATTN_O_BASE..]
        ATTN_SAVE_O:
        for (uint32_t a = 0; a < N; ++a) {
#pragma HLS LOOP_TRIPCOUNT min=100 max=128
            for (uint32_t j = 0; j < hb; ++j) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=4
#pragma HLS PIPELINE II=1
                bufR[ATTN_O_BASE + a * c_blks + h * hb + j] = bufQ[a * hb + j];
            }
        }
    }

    // 3) Pack V (all heads) from bufR[0..] into bufP for DWConv 3x3 positional encoding
    ATTN_PACK_V:
    for (uint32_t a = 0; a < N; ++a) {
#pragma HLS LOOP_TRIPCOUNT min=100 max=128
        for (uint32_t h = 0; h < nh; ++h) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=2
            for (uint32_t j = 0; j < hb; ++j) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=4
#pragma HLS PIPELINE II=1
                bufP[a * c_blks + h * hb + j] = bufR[a * nwq + h * sw_w + 2u * kb + j];
            }
        }
    }

    // 4) Positional encoding PE(V) via shared spatial_ops_engine (Linear DWConv 3x3)
    SpatialOpCfg pcfg;
    pcfg.mode          = SPATIAL_DWCONV3X3;
    pcfg.epi_mode      = EPI_LINEAR_INT8;
    pcfg.in_h          = d.in_h;
    pcfg.in_w          = d.in_w;
    pcfg.channels      = static_cast<uint16_t>(ch);
    pcfg.weight_offset = d.weight_off;
    pcfg.param_offset  = d.param_off;
    pcfg.in_zp         = d.in_zp;
    pcfg.out_zp        = d.out_zp;
    run_spatial_engine(bufP, bufR, bufQ, weights_dw, bias_folded, requant_m, requant_shift, pcfg);

    // 5) Saturating residual add: out = sat_add(O, PE(V)), then store to DDR
    const uint32_t total_o_words = N * c_blks;
    ATTN_ADD_PE:
    for (uint32_t i = 0; i < total_o_words; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=400 max=1024
#pragma HLS PIPELINE II=1
        const word128_t wo  = bufR[ATTN_O_BASE + i];
        const word128_t wpe = bufQ[i];
        word128_t wsum = make_zero_word128();
        for (int l = 0; l < GEMM_IC_LANES; ++l) {
#pragma HLS UNROLL
            set_lane_i8(wsum, l, epilogue_clamp_i8(
                static_cast<int32_t>(get_lane_i8(wo, l)) +
                static_cast<int32_t>(get_lane_i8(wpe, l))));
        }
        bufQ[i] = wsum;
    }

    store_tensor_slice(act_ddr, d.out_off, bufQ, N, d.dst_pitch_w, d.dst_ch_off_w, c_blks);
}

// ============================================================================
// Part 5: Top-Level Dispatcher, AXI Interfaces & Resource Allocation Pragmas
// ============================================================================

static YoloOpDesc fetch_op_desc(const uint32_t* ops_u32, uint32_t idx) {
#pragma HLS INLINE off
    uint32_t w[YOLO_OP_U32_WORDS];
#pragma HLS ARRAY_PARTITION variable=w complete dim=1
    const uint32_t base = idx * YOLO_OP_U32_WORDS;
    FETCH_OP:
    for (uint32_t i = 0; i < YOLO_OP_U32_WORDS; ++i) {
#pragma HLS PIPELINE II=1
        w[i] = ops_u32[base + i];
    }
    YoloOpDesc d;
    d.op            = static_cast<uint8_t>(w[0] & 0xFFu);
    d.epi_mode      = static_cast<uint8_t>((w[0] >> 8) & 0xFFu);
    d.stride        = static_cast<uint8_t>((w[0] >> 16) & 0xFFu);
    d.flags         = static_cast<uint8_t>((w[0] >> 24) & 0xFFu);
    d.in_h          = static_cast<uint16_t>(w[1] & 0xFFFFu);
    d.in_w          = static_cast<uint16_t>((w[1] >> 16) & 0xFFFFu);
    d.out_h         = static_cast<uint16_t>(w[2] & 0xFFFFu);
    d.out_w         = static_cast<uint16_t>((w[2] >> 16) & 0xFFFFu);
    d.ic            = static_cast<uint16_t>(w[3] & 0xFFFFu);
    d.oc            = static_cast<uint16_t>((w[3] >> 16) & 0xFFFFu);
    d.in_zp         = static_cast<int8_t>(w[4] & 0xFFu);
    d.out_zp        = static_cast<int8_t>((w[4] >> 8) & 0xFFu);
    d.dst_ch_off_w  = static_cast<uint16_t>((w[4] >> 16) & 0xFFFFu);
    d.src_pitch_w   = static_cast<uint16_t>(w[5] & 0xFFFFu);
    d.dst_pitch_w   = static_cast<uint16_t>((w[5] >> 16) & 0xFFFFu);
    d.in_a_off      = w[6];
    d.in_b_off      = w[7];
    d.out_off       = w[8];
    d.weight_off    = w[9];
    d.param_off     = w[10];
    d.silu_lut_off  = w[11];
    d.res_lut_off   = w[12];
    d.attn_nh       = static_cast<uint16_t>(w[13] & 0xFFFFu);
    d.attn_kd       = static_cast<uint16_t>((w[13] >> 16) & 0xFFFFu);
    d.attn_hd       = static_cast<uint16_t>(w[14] & 0xFFFFu);
    d.attn_pad      = 0u;
    d.attn_sm_param = w[15];
    d.attn_exp_off  = w[16];
    d.attn_av_param = w[17];
    return d;
}

void yolo26n_seg_top(
    word128_t*        act_ddr,
    const uint32_t*   ops_u32,
    const word256_t*  weights_256,
    const word128_t*  weights_dw,
    const int32_t*    bias_folded,
    const uint16_t*   requant_m,
    const uint8_t*    requant_shift,
    const uint32_t*   silu_luts,
    const uint32_t*   res_luts,
    uint32_t          num_ops
) {
    // 3 width-matched AXI4 master bundles: 128-bit act/DW, 256-bit dense weights, 32-bit params/LUTs/ops
#pragma HLS INTERFACE m_axi port=act_ddr       offset=slave bundle=gmem_act  depth=32768 num_read_outstanding=32 max_read_burst_length=64 num_write_outstanding=32 max_write_burst_length=64
#pragma HLS INTERFACE m_axi port=weights_dw    offset=slave bundle=gmem_act  depth=512
#pragma HLS INTERFACE m_axi port=weights_256   offset=slave bundle=gmem_w256 depth=4096  num_read_outstanding=32 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=ops_u32       offset=slave bundle=gmem_par  depth=216   max_widen_bitwidth=32 num_read_outstanding=16 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=bias_folded   offset=slave bundle=gmem_par  depth=1024  max_widen_bitwidth=32 num_read_outstanding=16 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=requant_m     offset=slave bundle=gmem_par  depth=2048  max_widen_bitwidth=32 num_read_outstanding=16 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=requant_shift offset=slave bundle=gmem_par  depth=2048  max_widen_bitwidth=32 num_read_outstanding=16 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=silu_luts     offset=slave bundle=gmem_par  depth=256   max_widen_bitwidth=32 num_read_outstanding=16 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=res_luts      offset=slave bundle=gmem_par  depth=128   max_widen_bitwidth=32 num_read_outstanding=16 max_read_burst_length=64

    // AXI4-Lite control registers (base addresses + op count + ap_start/ap_done)
#pragma HLS INTERFACE s_axilite port=act_ddr
#pragma HLS INTERFACE s_axilite port=ops_u32
#pragma HLS INTERFACE s_axilite port=weights_256
#pragma HLS INTERFACE s_axilite port=weights_dw
#pragma HLS INTERFACE s_axilite port=bias_folded
#pragma HLS INTERFACE s_axilite port=requant_m
#pragma HLS INTERFACE s_axilite port=requant_shift
#pragma HLS INTERFACE s_axilite port=silu_luts
#pragma HLS INTERFACE s_axilite port=res_luts
#pragma HLS INTERFACE s_axilite port=num_ops
#pragma HLS INTERFACE s_axilite port=return

    // Guarantee exactly ONE hardware instance of each compute engine and DMA helper
#pragma HLS ALLOCATION function instances=run_gemm_engine    limit=1
#pragma HLS ALLOCATION function instances=run_conv3x3_engine limit=1
#pragma HLS ALLOCATION function instances=run_spatial_engine limit=1
#pragma HLS ALLOCATION function instances=sppf_pool_concat   limit=1
#pragma HLS ALLOCATION function instances=load_tensor_slice  limit=1
#pragma HLS ALLOCATION function instances=store_tensor_slice limit=1
#pragma HLS ALLOCATION function instances=load_op_luts       limit=1

    // Bind large activation scratchpads to UltraRAM (16 + 16 + 4 = 36 / 64 URAMs)
#pragma HLS BIND_STORAGE variable=bufP type=ram_2p impl=uram
#pragma HLS BIND_STORAGE variable=bufQ type=ram_2p impl=uram
#pragma HLS BIND_STORAGE variable=bufR type=ram_2p impl=uram
#pragma HLS ARRAY_PARTITION variable=local_silu_lut cyclic factor=4
#pragma HLS ARRAY_PARTITION variable=local_res_lut cyclic factor=2

    const uint32_t count = (num_ops > YOLO_MAX_OPS) ? YOLO_MAX_OPS : num_ops;

    YOLO_DISPATCH:
    for (uint32_t idx = 0; idx < count; ++idx) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=200
        const YoloOpDesc d = fetch_op_desc(ops_u32, idx);

        if (d.op == OP_CONV3X3) {
            exec_conv3x3(act_ddr, weights_256, bias_folded, requant_m, requant_shift,
                         silu_luts, res_luts, d);
        } else if (d.op == OP_CONV1X1 || d.op == OP_DECONV2X2) {
            exec_conv1x1_or_deconv(act_ddr, weights_256, bias_folded, requant_m, requant_shift,
                                   silu_luts, res_luts, d);
        } else if (d.op == OP_SPPF_POOL) {
            exec_sppf_pool(act_ddr, d);
        } else if (d.op == OP_DWCONV3X3 || d.op == OP_UPSAMPLE_2X ||
                   d.op == OP_UPSAMPLE_4X || d.op == OP_ELEM_ADD) {
            exec_spatial_op(act_ddr, weights_dw, bias_folded, requant_m, requant_shift,
                            silu_luts, res_luts, d);
        } else if (d.op == OP_PSABLOCK) {
            exec_psablock(act_ddr, weights_256, weights_dw, bias_folded, requant_m,
                          requant_shift, d);
        } else if (d.op == OP_CONCAT_COPY) {
            exec_concat_copy(act_ddr, d);
        }
    }
}
