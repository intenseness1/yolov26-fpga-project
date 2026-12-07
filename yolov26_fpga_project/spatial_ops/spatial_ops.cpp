#include "spatial_ops.h"

void dwconv3x3(
    const word128_t*    in_buf,
    word128_t*          out_buf,
    const word128_t*    weights_dw,
    const int32_t*      bias_folded,
    const uint16_t*     requant_m,
    const uint8_t*      requant_shift,
    const int8_t        silu_lut[EPI_SILU_LUT_SIZE],
    const SpatialOpCfg& cfg
) {
    // TODO: Implement 3x3 depthwise conv (s=1, p=1 with cfg.in_zp border padding)
    //       on packed NHWC-16 (word128_t), reusing epilogue_int8.h (Linear or SiLU).
    (void)in_buf;
    (void)out_buf;
    (void)weights_dw;
    (void)bias_folded;
    (void)requant_m;
    (void)requant_shift;
    (void)silu_lut;
    (void)cfg;
}

void upsample_nearest(
    const word128_t* in_buf,
    word128_t*       out_buf,
    uint16_t         in_h,
    uint16_t         in_w,
    uint16_t         channels,
    uint8_t          scale_shift
) {
    #pragma HLS INLINE off

    const uint16_t out_h  = static_cast<uint16_t>(in_h << scale_shift);
    const uint16_t out_w  = static_cast<uint16_t>(in_w << scale_shift);
    const uint16_t c_blks = channels / GEMM_IC_LANES;

    UP_OH:
    for (uint16_t oh = 0; oh < out_h; ++oh) {
        #pragma HLS LOOP_TRIPCOUNT min=20 max=40
        const uint16_t ih = static_cast<uint16_t>(oh >> scale_shift);
        UP_OW:
        for (uint16_t ow = 0; ow < out_w; ++ow) {
            #pragma HLS LOOP_TRIPCOUNT min=20 max=40
            const uint16_t iw = static_cast<uint16_t>(ow >> scale_shift);
            const uint32_t src_base = static_cast<uint32_t>(ih * in_w + iw) * c_blks;
            const uint32_t dst_base = static_cast<uint32_t>(oh * out_w + ow) * c_blks;
            UP_CB:
            for (uint16_t cb = 0; cb < c_blks; ++cb) {
                #pragma HLS LOOP_TRIPCOUNT min=4 max=16
                #pragma HLS PIPELINE II=1
                out_buf[dst_base + cb] = in_buf[src_base + cb];
            }
        }
    }
}

void elem_add_rescaled(
    const word128_t* in_a,
    const word128_t* in_b,
    word128_t*       out_buf,
    const int16_t    res_lut[EPI_RES_LUT_SIZE],
    uint16_t         in_h,
    uint16_t         in_w,
    uint16_t         channels
) {
    // TODO: Implement rescaled INT8 elementwise add via epilogue_res_add_16.
    (void)in_a;
    (void)in_b;
    (void)out_buf;
    (void)res_lut;
    (void)in_h;
    (void)in_w;
    (void)channels;
}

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
) {
    #pragma HLS INLINE off

    if (cfg.mode == SPATIAL_DWCONV3X3) {
        dwconv3x3(in_a, out_buf, weights_dw, bias_folded, requant_m, requant_shift, silu_lut, cfg);
    } else if (cfg.mode == SPATIAL_UPSAMPLE_2X) {
        upsample_nearest(in_a, out_buf, cfg.in_h, cfg.in_w, cfg.channels, 1);
    } else if (cfg.mode == SPATIAL_UPSAMPLE_4X) {
        upsample_nearest(in_a, out_buf, cfg.in_h, cfg.in_w, cfg.channels, 2);
    } else if (cfg.mode == SPATIAL_ELEM_ADD) {
        elem_add_rescaled(in_a, in_b, out_buf, res_lut, cfg.in_h, cfg.in_w, cfg.channels);
    }
}
