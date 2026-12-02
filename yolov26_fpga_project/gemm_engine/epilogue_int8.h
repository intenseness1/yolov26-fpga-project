#ifndef EPILOGUE_INT8_H
#define EPILOGUE_INT8_H

#include <cstdint>

#ifdef __SYNTHESIS__
#include <ap_int.h>
#include <ap_fixed.h>
using int48_t = ap_int<48>;
#else
using int48_t = int64_t;
#endif

constexpr int EPI_OC_LANES      = 16;
constexpr int EPI_SILU_LUT_SIZE = 1024;
constexpr int EPI_RES_LUT_SIZE  = 256;
constexpr int EPI_LUT_BANKS     = EPI_OC_LANES / 2; // 8 dual-port BRAM banks = 16 parallel reads/cycle

enum EpilogueMode : uint8_t {
    EPI_LINEAR_INT8 = 0, // Requantize + out_zp + clamp to int8 [-128, 127]
    EPI_SILU_INT8   = 1, // Requantize + 1024-entry quantized SiLU LUT -> int8
    EPI_HEAD_FX16   = 2, // Detection/segmentation head output (ap_fixed<16,6>)
    EPI_RAW_INT32   = 3  // Unscaled int32 accumulator bypass (attention Q^T @ K)
};

// Adds the offline-folded int32 bias (BatchNorm + input zero-point folded)
// to a single output channel accumulator.
inline int32_t epilogue_add_bias_lane(int32_t acc, int32_t bias_folded) {
    #pragma HLS INLINE
    return acc + bias_folded;
}

// Adds the offline-folded int32 bias across all 16 parallel output lanes in
// one clock cycle (expects acc_in, bias_tile, and acc_out completely partitioned).
inline void epilogue_add_bias_16(
    const int32_t acc_in[EPI_OC_LANES],
    const int32_t bias_tile[EPI_OC_LANES],
    int32_t       acc_out[EPI_OC_LANES]
) {
    #pragma HLS INLINE

    EPI_BIAS_UNROLL:
    for (int oc = 0; oc < EPI_OC_LANES; ++oc) {
        #pragma HLS UNROLL
        acc_out[oc] = epilogue_add_bias_lane(acc_in[oc], bias_tile[oc]);
    }
}

// Per-channel fixed-point requantization: approximates M_eff = (S_x * S_w) / S_out
// as (acc * m_q16 + 2^(shift-1)) >> shift with round-to-nearest.
inline int32_t epilogue_requant_lane(int32_t acc, uint16_t m_q16, uint8_t shift) {
    #pragma HLS INLINE
    const uint8_t s = shift & 0x1Fu;
    const int48_t scaled = static_cast<int48_t>(acc) * static_cast<int48_t>(m_q16);
    const int48_t round_bias = (s > 0) ? (static_cast<int48_t>(1) << (s - 1)) : static_cast<int48_t>(0);
    // round bias is so this is for round to nearest int instead of just rounding down by default
    return static_cast<int32_t>((scaled + round_bias) >> s);
}

// Applies per-channel fixed-point requantization across all 16 output lanes in
// parallel (expects acc_in, m_tile, shift_tile, and req_out completely partitioned).
inline void epilogue_requant_16(
    const int32_t  acc_in[EPI_OC_LANES],
    const uint16_t m_tile[EPI_OC_LANES],
    const uint8_t  shift_tile[EPI_OC_LANES],
    int32_t        req_out[EPI_OC_LANES]
) {
    #pragma HLS INLINE

    EPI_REQ_UNROLL:
    for (int oc = 0; oc < EPI_OC_LANES; ++oc) {
        #pragma HLS UNROLL
        req_out[oc] = epilogue_requant_lane(acc_in[oc], m_tile[oc], shift_tile[oc]);
    }
}

// Saturates a 32-bit signed integer to the int8 range [-128, 127].
inline int8_t epilogue_clamp_i8(int32_t val) {
    #pragma HLS INLINE
    if (val > 127) {
        return 127;
    }
    if (val < -128) {
        return -128;
    }
    return static_cast<int8_t>(val);
}

// Linear INT8 activation path (no nonlinearity): adds output zero-point and
// saturates to [-128, 127] for a single output channel.
inline int8_t epilogue_linear_i8_lane(int32_t shifted, int8_t out_zp) {
    #pragma HLS INLINE
    return epilogue_clamp_i8(shifted + static_cast<int32_t>(out_zp));
}

// Applies the linear INT8 path across all 16 parallel output lanes.
inline void epilogue_linear_i8_16(
    const int32_t shifted[EPI_OC_LANES],
    int8_t        out_zp,
    int8_t        y_out[EPI_OC_LANES]
) {
    #pragma HLS INLINE

    EPI_LIN_UNROLL:
    for (int oc = 0; oc < EPI_OC_LANES; ++oc) {
        #pragma HLS UNROLL
        y_out[oc] = epilogue_linear_i8_lane(shifted[oc], out_zp);
    }
}

// Replicates a layer's 1024-entry quantized SiLU LUT across 8 dual-port BRAM
// banks once per layer so all 16 output lanes can look up in parallel at II=1.
inline void epilogue_load_silu_lut(
    const int8_t silu_lut[EPI_SILU_LUT_SIZE],
    int8_t       silu_lut_banks[EPI_LUT_BANKS][EPI_SILU_LUT_SIZE]
) {
    #pragma HLS INLINE

    EPI_LOAD_SILU:
    for (int i = 0; i < EPI_SILU_LUT_SIZE; ++i) {
        #pragma HLS PIPELINE II=1
        const int8_t v = silu_lut[i];
        for (int b = 0; b < EPI_LUT_BANKS; ++b) {
            #pragma HLS UNROLL
            silu_lut_banks[b][i] = v;
        }
    }
}

// Quantized SiLU lookup for a single channel: maps signed 10-bit fixed-point
// `shifted` into [0, 1023] and returns precomputed Q(SiLU(x)) in 1 cycle, 0 DSPs.
inline int8_t epilogue_silu_i8_lane(
    int32_t      shifted,
    const int8_t silu_lut[EPI_SILU_LUT_SIZE]
) {
    #pragma HLS INLINE
    int32_t idx = shifted + (EPI_SILU_LUT_SIZE / 2);
    if (idx < 0) {
        idx = 0;
    } else if (idx >= EPI_SILU_LUT_SIZE) {
        idx = EPI_SILU_LUT_SIZE - 1;
    }
    return silu_lut[idx];
}

// Applies the quantized SiLU LUT across all 16 parallel output lanes.
// Expects `silu_lut_banks` completely partitioned along dim 1 (8 dual-port banks).
inline void epilogue_silu_i8_16(
    const int32_t shifted[EPI_OC_LANES],
    const int8_t  silu_lut_banks[EPI_LUT_BANKS][EPI_SILU_LUT_SIZE],
    int8_t        y_out[EPI_OC_LANES]
) {
    #pragma HLS INLINE

    EPI_SILU_UNROLL:
    for (int oc = 0; oc < EPI_OC_LANES; ++oc) {
        #pragma HLS UNROLL
        y_out[oc] = epilogue_silu_i8_lane(shifted[oc], silu_lut_banks[oc >> 1]);
    }
}

// Saturates a 32-bit signed integer to the int16 range [-32768, 32767].
// Used by EPI_HEAD_FX16 where `shifted` is pre-scaled offline to Q6.10
// (ap_fixed<16,6> raw representation, 1 LSB = 2^-10).
inline int16_t epilogue_clamp_i16(int32_t val) {
    #pragma HLS INLINE
    if (val > 32767) {
        return 32767;
    }
    if (val < -32768) {
        return -32768;
    }
    return static_cast<int16_t>(val);
}

// Applies the 16-bit fixed-point head output path (raw Q6.10 int16 bits)
// across all 16 parallel output lanes.
inline void epilogue_head_fx16_16(
    const int32_t shifted[EPI_OC_LANES],
    int16_t       y_fx16_out[EPI_OC_LANES]
) {
    #pragma HLS INLINE

    EPI_FX16_UNROLL:
    for (int oc = 0; oc < EPI_OC_LANES; ++oc) {
        #pragma HLS UNROLL
        y_fx16_out[oc] = epilogue_clamp_i16(shifted[oc]);
    }
}

// Raw INT32 bypass path (used for attention Q^T @ K scores sent to Softmax):
// forwards all 16 unscaled int32 accumulators directly with zero arithmetic.
inline void epilogue_raw_i32_16(
    const int32_t acc_in[EPI_OC_LANES],
    int32_t       y_i32_out[EPI_OC_LANES]
) {
    #pragma HLS INLINE

    EPI_RAW_UNROLL:
    for (int oc = 0; oc < EPI_OC_LANES; ++oc) {
        #pragma HLS UNROLL
        y_i32_out[oc] = acc_in[oc];
    }
}

// Replicates a layer's 256-entry residual rescale LUT across 8 dual-port banks
// once per layer so all 16 output lanes can rescale and add in parallel at II=1.
inline void epilogue_load_res_lut(
    const int16_t res_lut[EPI_RES_LUT_SIZE],
    int16_t       res_lut_banks[EPI_LUT_BANKS][EPI_RES_LUT_SIZE]
) {
    #pragma HLS INLINE

    EPI_LOAD_RES:
    for (int i = 0; i < EPI_RES_LUT_SIZE; ++i) {
        #pragma HLS PIPELINE II=1
        const int16_t v = res_lut[i];
        for (int b = 0; b < EPI_LUT_BANKS; ++b) {
            #pragma HLS UNROLL
            res_lut_banks[b][i] = v;
        }
    }
}

// Fused residual shortcut add for one channel: rescales shortcut `res_q` into
// the output quantization scale via `res_lut[res_q + 128]`, adds to `y`, and
// saturates back to int8 [-128, 127].
inline int8_t epilogue_res_add_lane(
    int8_t        y,
    int8_t        res_q,
    const int16_t res_lut[EPI_RES_LUT_SIZE]
) {
    #pragma HLS INLINE
    const int idx = static_cast<int>(res_q) + (EPI_RES_LUT_SIZE / 2);
    return epilogue_clamp_i8(static_cast<int32_t>(y) + static_cast<int32_t>(res_lut[idx]));
}

// Applies the fused residual add across all 16 parallel output lanes.
// Expects `res_lut_banks` completely partitioned along dim 1 (8 dual-port banks).
inline void epilogue_res_add_16(
    const int8_t  y_in[EPI_OC_LANES],
    const int8_t  res_in[EPI_OC_LANES],
    const int16_t res_lut_banks[EPI_LUT_BANKS][EPI_RES_LUT_SIZE],
    int8_t        y_out[EPI_OC_LANES]
) {
    #pragma HLS INLINE

    EPI_RES_UNROLL:
    for (int oc = 0; oc < EPI_OC_LANES; ++oc) {
        #pragma HLS UNROLL
        y_out[oc] = epilogue_res_add_lane(y_in[oc], res_in[oc], res_lut_banks[oc >> 1]);
    }
}

#endif // EPILOGUE_INT8_H
