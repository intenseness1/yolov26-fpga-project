#ifndef GEMM_ENGINE_H
#define GEMM_ENGINE_H

#include <cstdint>
#include "epilogue_int8.h"

#ifdef __SYNTHESIS__
#include <ap_int.h>
#include <ap_fixed.h>
#include <hls_stream.h>

using word128_t = ap_uint<128>;
using word256_t = ap_uint<256>;
using int9_t    = ap_int<9>;
using acc32_t   = ap_int<32>;

inline word128_t make_zero_word128() {
    #pragma HLS INLINE
    return (word128_t)0;
}

inline word128_t get_lo128(const word256_t& w) {
    #pragma HLS INLINE
    return w.range(127, 0);
}

inline word128_t get_hi128(const word256_t& w) {
    #pragma HLS INLINE
    return w.range(255, 128);
}

inline int8_t get_lane_i8(const word128_t& w, int lane) {
    #pragma HLS INLINE
    ap_int<8> v;
    v.range(7, 0) = w.range(lane * 8 + 7, lane * 8);
    return (int8_t)v;
}

inline uint8_t get_lane_u8(const word128_t& w, int lane) {
    #pragma HLS INLINE
    return (uint8_t)w.range(lane * 8 + 7, lane * 8);
}

inline void set_lane_i8(word128_t& w, int lane, int8_t val) {
    #pragma HLS INLINE
    w.range(lane * 8 + 7, lane * 8) = (ap_uint<8>)(uint8_t)val;
}

inline void set_lane_u8(word128_t& w, int lane, uint8_t val) {
    #pragma HLS INLINE
    w.range(lane * 8 + 7, lane * 8) = (ap_uint<8>)val;
}

inline int16_t get_lane_i16(const word128_t& w, int lane) {
    #pragma HLS INLINE
    ap_int<16> v;
    v.range(15, 0) = w.range(lane * 16 + 15, lane * 16);
    return (int16_t)v;
}

inline void set_lane_i16(word128_t& w, int lane, int16_t val) {
    #pragma HLS INLINE
    w.range(lane * 16 + 15, lane * 16) = (ap_uint<16>)(uint16_t)val;
}

inline int32_t get_lane_i32(const word128_t& w, int lane) {
    #pragma HLS INLINE
    ap_int<32> v;
    v.range(31, 0) = w.range(lane * 32 + 31, lane * 32);
    return (int32_t)v;
}

inline void set_lane_i32(word128_t& w, int lane, int32_t val) {
    #pragma HLS INLINE
    w.range(lane * 32 + 31, lane * 32) = (ap_uint<32>)(uint32_t)val;
}
#else
#include "hls_host_stubs.h"
#endif

// Unpacks one 8-bit activation lane as a 9-bit signed integer so a single
// signed DSP multiplier handles both signed int8 (-128..127) and unsigned
// uint8 (0..255, used for softmax probabilities in MODE_ATTN_AV).
inline int9_t unpack_act_i9(const word128_t& w, int lane, bool is_unsigned) {
    #pragma HLS INLINE
    if (is_unsigned) {
        return static_cast<int9_t>(get_lane_u8(w, lane));
    }
    return static_cast<int9_t>(get_lane_i8(w, lane));
}

// Compile-time parallelism and buffer dimension constants
constexpr int GEMM_OC_LANES      = 16;
constexpr int GEMM_IC_LANES      = 16;
constexpr int GEMM_SHIFT_STAGES  = 4;                            // 1D activation pipeline stages (fan-out = 4 PEs/stage)
constexpr int GEMM_PE_PER_STAGE  = GEMM_OC_LANES / GEMM_SHIFT_STAGES; // 4
constexpr int GEMM_MAX_IC        = 512;          // Max input channels (SPPF.cv2)
constexpr int GEMM_MAX_OC        = 256;          // Max output channels (SPPF.cv2, C2PSA, L22)
constexpr int GEMM_MAX_IC_BLKS   = GEMM_MAX_IC / GEMM_IC_LANES; // 32
constexpr int GEMM_MAX_ACT_WORDS = 409600 / 16;  // 25,600 x 128-bit words = 400 KB
constexpr int GEMM_BEATS_PER_BLK = GEMM_OC_LANES / 2;           // 8 x 256-bit beats per 16x16 weight block

enum Conv1x1Mode : uint8_t {
    MODE_CONV1X1   = 0, // Pointwise 1x1 convolution
    MODE_DECONV2X2 = 1, // 2x2 transposed convolution decomposed into 4x 1x1 sub-pixel passes
    MODE_ATTN_QK   = 2, // Attention Q^T @ K (K read from attn_rhs_buf, raw int32 output)
    MODE_ATTN_AV   = 3  // Attention A (uint8) @ V (int8) (V read from attn_rhs_buf)
};

struct Conv1x1LayerCfg {
    Conv1x1Mode  mode;
    EpilogueMode epi_mode;
    uint16_t     in_h, in_w;
    uint16_t     ic, oc;            // ic multiple of 16; oc multiple of 16 (except cv2.2 oc=4 padded to 16)
    uint32_t     weight_offset_256; // Start offset in DDR4 weights[] (in 256-bit words)
    uint32_t     param_offset;      // Start offset in bias/scale arrays (in channels)
    int8_t       out_zp;
    bool         use_res_add;       // Fused shortcut add from res_buf
    bool         is_unsigned_act;   // True for MODE_ATTN_AV (uint8 softmax probabilities)
    uint8_t      deconv_phase;      // 0..3 -> writes to (2*y + phase/2, 2*x + phase%2)
};

// Square images. Channels are processed 16 at a time; unused lanes are zero.
//   ic_blks = ceil(ic / 16), oc_tiles = ceil(oc / 16), tap = ky*KERNEL + kx
//   input  [(y*in_dim + x)*ic_blks + ic_blk]
//   output [(y*out_dim + x)*oc_tiles + oc_tile]
//   weights[((oc_tile*KERNEL_TAPS + tap)*ic_blks + ic_blk)*GEMM_BEATS_PER_BLK + pair]
//          lo128 = oc lane 2*pair, hi128 = oc lane 2*pair+1
struct Conv3x3Cfg {
    uint16_t in_dim;
    uint16_t out_dim;
    uint16_t ic;           // 1..256
    uint16_t oc;           // 1..256
    uint8_t  stride;       // 1 or 2
    int8_t   in_zp;        // quantized zero-point for pad=1 border
    bool     use_res_add;  // true: saturating residual add output[idx] += out_word
    bool     use_uram_in;  // true: read input from on-chip uram_input instead of DDR input
};

// Loads one output-channel tile (16 output channels x ic input channels, max 8 KB)
// into the local weight buffer `weight_buf[GEMM_OC_LANES][GEMM_MAX_IC_BLKS]`.
//
// - MODE_CONV1X1 / MODE_DECONV2X2:
//     Streams contiguous 256-bit AXI bursts from `weights_ddr` packed in
//     [oc_tile][ic_blk][oc_lane = 0..15][ic_lane = 0..15] order.
//     Each 256-bit beat supplies 2 oc_lanes (lo128 = 2*pair, hi128 = 2*pair+1).
//
// - MODE_ATTN_QK / MODE_ATTN_AV:
//     Reads right-hand matrix K or V from on-chip URAM `attn_rhs_buf`
//     packed as [oc][ic_blk] of 128-bit words, zero-padding lanes >= cfg.oc.
void load_weights_1x1(
    const word256_t*       weights_ddr,
    const word128_t*       attn_rhs_buf,
    word128_t              weight_buf[GEMM_OC_LANES][GEMM_MAX_IC_BLKS],
    uint16_t               oc_tile,
    const Conv1x1LayerCfg& cfg
);

// Top-level INT8 Conv 1x1 / Deconv 2x2 / Attention GEMM kernel with fused
// per-channel bias, fixed-point requantization, LUT-based SiLU, optional
// residual add, and 16-bit fixed-point / raw int32 bypass modes.
void conv1x1_gemm_engine(
    const word128_t*       in_buf,
    const word128_t*       res_buf,
    const word128_t*       attn_rhs_buf,
    word128_t*             out_buf,
    const word256_t*       weights_ddr,
    const int32_t*         bias_folded,
    const uint16_t*        requant_m,
    const uint8_t*         requant_shift,
    const int8_t           silu_lut[EPI_SILU_LUT_SIZE],
    const int16_t          res_lut[EPI_RES_LUT_SIZE],
    const Conv1x1LayerCfg& cfg
);

// Full conv3x3 block: int8 activations in, int8 activations out.
void conv3x3_silu(
    const word128_t*  input,
    const word256_t*  weights,
    const int32_t*    bias_folded,
    const uint16_t*   requant_m,
    const uint8_t*    requant_shift,
    const int8_t      silu_lut[EPI_SILU_LUT_SIZE],
    word128_t*        output,
    const Conv3x3Cfg& cfg,
    const word128_t*  uram_input = nullptr
);

#endif // GEMM_ENGINE_H
