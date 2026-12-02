#include "sppf.h"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

int8_t read_nhwc16(const word128_t* buf, int num_ch_blocks, int h, int w, int ch) {
    const int idx = (h * width + w) * num_ch_blocks + (ch / GEMM_IC_LANES);
    return get_lane_i8(buf[idx], ch % GEMM_IC_LANES);
}

void write_nhwc16(word128_t* buf, int num_ch_blocks, int h, int w, int ch, int8_t val) {
    const int idx = (h * width + w) * num_ch_blocks + (ch / GEMM_IC_LANES);
    set_lane_i8(buf[idx], ch % GEMM_IC_LANES, val);
}

// Packs [oc][ic] INT8 weights into gemm_engine's 256-bit DDR burst order:
//   [oc_tile][ic_blk][pair = 0..7] -> lo128 = oc_lane 2*pair, hi128 = oc_lane 2*pair+1.
void pack_weights_1x1(
    const std::vector<int8_t>& dense_w,
    int                        ic,
    int                        oc,
    std::vector<word256_t>&    ddr,
    uint32_t                   offset_256
) {
    const int oc_tiles = oc / GEMM_OC_LANES;
    const int ic_blks  = ic / GEMM_IC_LANES;
    uint32_t beat = offset_256;

    for (int ot = 0; ot < oc_tiles; ++ot) {
        for (int ib = 0; ib < ic_blks; ++ib) {
            for (int pair = 0; pair < GEMM_BEATS_PER_BLK; ++pair) {
                word128_t lo = make_zero_word128();
                word128_t hi = make_zero_word128();
                const int oc0 = ot * GEMM_OC_LANES + 2 * pair;
                const int oc1 = oc0 + 1;
                for (int il = 0; il < GEMM_IC_LANES; ++il) {
                    const int c = ib * GEMM_IC_LANES + il;
                    set_lane_i8(lo, il, dense_w[oc0 * ic + c]);
                    set_lane_i8(hi, il, dense_w[oc1 * ic + c]);
                }
                word256_t w256;
                for (int i = 0; i < 16; ++i) {
                    w256.bytes[i]      = lo.bytes[i];
                    w256.bytes[16 + i] = hi.bytes[i];
                }
                ddr[beat++] = w256;
            }
        }
    }
}

} // namespace

int main() {
    // 1. Test max_pool
    word128_t input[sppf_words];
    word128_t output[sppf_words];

    for (int i = 0; i < sppf_words; ++i) {
        word128_t w = make_zero_word128();
        for (int lane = 0; lane < GEMM_IC_LANES; ++lane) {
            set_lane_i8(w, lane, -5);
        }
        input[i] = w;
    }
    write_nhwc16(input, channel_blocks, 0, 0, 0, 7);

    max_pool(input, output);

    for (int ch = 0; ch < channels; ++ch) {
        for (int h = 0; h < height; ++h) {
            for (int w = 0; w < width; ++w) {
                const int8_t actual   = read_nhwc16(output, channel_blocks, h, w, ch);
                const int8_t expected = (ch == 0 && h <= 2 && w <= 2) ? 7 : -5;
                if (actual != expected) {
                    std::cerr << "Mismatch at (" << ch << ", " << h << ", " << w
                              << "): expected " << static_cast<int>(expected)
                              << ", got " << static_cast<int>(actual) << '\n';
                    return 1;
                }
            }
        }
    }
    std::cout << "Max pool test passed\n";

    // 2. Test sppf_pool_concat
    word128_t concat[4 * sppf_words];
    sppf_pool_concat(input, concat);

    for (int part = 0; part < 4; ++part) {
        for (int ch = 0; ch < channels; ++ch) {
            for (int h = 0; h < height; ++h) {
                for (int w = 0; w < width; ++w) {
                    const int full_ch     = part * channels + ch;
                    const int8_t actual   = read_nhwc16(concat, 4 * channel_blocks, h, w, full_ch);
                    const int8_t expected = (ch == 0 && h <= 2 * part && w <= 2 * part) ? 7 : -5;
                    if (actual != expected) {
                        std::cerr << "Mismatch in array " << part << " at (" << ch << ", " << h << ", " << w
                                  << "): expected " << static_cast<int>(expected)
                                  << ", got " << static_cast<int>(actual) << '\n';
                        return 1;
                    }
                }
            }
        }
    }
    std::cout << "SPPF pool and concat test passed\n";

    // 3. Test full INT8 SPPF block via conv1x1_gemm_engine
    static word128_t sppf_input[2 * sppf_words];
    static word128_t sppf_output[2 * sppf_words];
    for (int i = 0; i < 2 * sppf_words; ++i) {
        sppf_input[i]  = make_zero_word128();
        sppf_output[i] = make_zero_word128();
    }

    for (int h = 0; h < height; ++h) {
        for (int w = 0; w < width; ++w) {
            write_nhwc16(sppf_input, 2 * channel_blocks, h, w, 0, -1);
            write_nhwc16(sppf_input, 2 * channel_blocks, h, w, 1, -3);
        }
    }
    write_nhwc16(sppf_input, 2 * channel_blocks, 0, 0, 0, 1);

    constexpr int ic1 = 2 * channels; // 256
    constexpr int oc1 = channels;     // 128
    constexpr int ic2 = 4 * channels; // 512
    constexpr int oc2 = 2 * channels; // 256

    std::vector<int8_t> dense_w1(oc1 * ic1, 0);
    std::vector<int8_t> dense_w2(oc2 * ic2, 0);

    // First projection maps channel 0 to channel 0 and subtracts 1.
    dense_w1[0 * ic1 + 0] = 1;
    // Second projection sends channel 0 of the third pool to output channel 1.
    dense_w2[1 * ic2 + 3 * channels + 0] = 1;

    const uint32_t beats1 = (oc1 / GEMM_OC_LANES) * (ic1 / GEMM_IC_LANES) * GEMM_BEATS_PER_BLK;
    const uint32_t beats2 = (oc2 / GEMM_OC_LANES) * (ic2 / GEMM_IC_LANES) * GEMM_BEATS_PER_BLK;
    std::vector<word256_t> weights_ddr(beats1 + beats2);
    pack_weights_1x1(dense_w1, ic1, oc1, weights_ddr, 0);
    pack_weights_1x1(dense_w2, ic2, oc2, weights_ddr, beats1);

    std::vector<int32_t>  bias_folded(oc1 + oc2, 0);
    std::vector<uint16_t> requant_m(oc1 + oc2, 1);
    std::vector<uint8_t>  requant_shift(oc1 + oc2, 0);
    bias_folded[0]       = -1; // cv1 channel 0
    bias_folded[oc1 + 1] = 2;  // cv2 channel 1

    int8_t  silu_lut_cv1[EPI_SILU_LUT_SIZE] = {};
    int8_t  silu_lut_cv2[EPI_SILU_LUT_SIZE] = {};
    int16_t res_lut_cv2[EPI_RES_LUT_SIZE]   = {};

    // Build quantized SiLU LUT for cv2 (1 integer unit = 1.0, rounded to int8)
    for (int i = 0; i < EPI_SILU_LUT_SIZE; ++i) {
        const double x = static_cast<double>(i - (EPI_SILU_LUT_SIZE / 2));
        const double y = x / (1.0 + std::exp(-x));
        silu_lut_cv2[i] = epilogue_clamp_i8(static_cast<int32_t>(std::lround(y)));
    }
    // Identity residual rescale LUT: maps int8 shortcut directly 1:1
    for (int i = 0; i < EPI_RES_LUT_SIZE; ++i) {
        res_lut_cv2[i] = static_cast<int16_t>(i - (EPI_RES_LUT_SIZE / 2));
    }

    Conv1x1LayerCfg cfg1{};
    cfg1.mode              = MODE_CONV1X1;
    cfg1.epi_mode          = EPI_LINEAR_INT8;
    cfg1.in_h              = height;
    cfg1.in_w              = width;
    cfg1.ic                = ic1;
    cfg1.oc                = oc1;
    cfg1.weight_offset_256 = 0;
    cfg1.param_offset      = 0;
    cfg1.out_zp            = 0;
    cfg1.use_res_add       = false;
    cfg1.is_unsigned_act   = false;
    cfg1.deconv_phase      = 0;

    Conv1x1LayerCfg cfg2{};
    cfg2.mode              = MODE_CONV1X1;
    cfg2.epi_mode          = EPI_SILU_INT8;
    cfg2.in_h              = height;
    cfg2.in_w              = width;
    cfg2.ic                = ic2;
    cfg2.oc                = oc2;
    cfg2.weight_offset_256 = beats1;
    cfg2.param_offset      = oc1;
    cfg2.out_zp            = 0;
    cfg2.use_res_add       = true;
    cfg2.is_unsigned_act   = false;
    cfg2.deconv_phase      = 0;

    sppf(
        sppf_input, weights_ddr.data(), bias_folded.data(),
        requant_m.data(), requant_shift.data(),
        silu_lut_cv1, silu_lut_cv2, res_lut_cv2,
        cfg1, cfg2, sppf_output
    );

    // Inside the 7x7 corner of channel 1: cv2 gives 2 -> round(SiLU(2)) = 2; outside: 0 -> SiLU(0) = 0.
    const int8_t silu_of_2 = silu_lut_cv2[(EPI_SILU_LUT_SIZE / 2) + 2];
    for (int ch = 0; ch < 2 * channels; ++ch) {
        for (int h = 0; h < height; ++h) {
            for (int w = 0; w < width; ++w) {
                const int8_t in_val   = read_nhwc16(sppf_input, 2 * channel_blocks, h, w, ch);
                const int8_t actual   = read_nhwc16(sppf_output, 2 * channel_blocks, h, w, ch);
                const int8_t delta    = (ch == 1 && h <= 6 && w <= 6) ? silu_of_2 : 0;
                const int8_t expected = epilogue_clamp_i8(static_cast<int32_t>(in_val) + static_cast<int32_t>(delta));
                if (actual != expected) {
                    std::cerr << "Full SPPF mismatch at (" << ch << ", " << h << ", " << w
                              << "): expected " << static_cast<int>(expected)
                              << ", got " << static_cast<int>(actual) << '\n';
                    return 1;
                }
            }
        }
    }
    std::cout << "Full SPPF test passed\n";

    return 0;
}
