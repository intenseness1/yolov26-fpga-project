#include "yolo26n_seg_top.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

// ============================================================================
// Independent Golden Software Helpers
// ============================================================================

static int32_t ref_requant(int32_t acc, int32_t bias, uint16_t m_q16, uint8_t shift) {
    const int64_t s = shift & 0x1Fu;
    const int64_t scaled = static_cast<int64_t>(acc + bias) * static_cast<int64_t>(m_q16);
    const int64_t rb = (s > 0) ? (1LL << (s - 1)) : 0LL;
    return static_cast<int32_t>((scaled + rb) >> s);
}

static int8_t ref_clamp_i8(int32_t v) {
    if (v > 127) return 127;
    if (v < -128) return -128;
    return static_cast<int8_t>(v);
}

static int16_t ref_clamp_i16(int32_t v) {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return static_cast<int16_t>(v);
}

static void build_silu_lut(int8_t lut[EPI_SILU_LUT_SIZE], int8_t out_zp) {
    for (int i = 0; i < EPI_SILU_LUT_SIZE; ++i) {
        const double x = static_cast<double>(i - 512) / 64.0;
        const double y = x / (1.0 + std::exp(-x));
        lut[i] = ref_clamp_i8(static_cast<int32_t>(std::llround(y * 16.0)) + out_zp);
    }
}

static void build_res_lut(int16_t lut[EPI_RES_LUT_SIZE], double ratio, int8_t in_zp) {
    for (int i = 0; i < EPI_RES_LUT_SIZE; ++i) {
        const int8_t q = static_cast<int8_t>(i - 128);
        lut[i] = static_cast<int16_t>(std::llround((static_cast<double>(q) - in_zp) * ratio));
    }
}

static void build_exp_lut(uint16_t lut[YOLO_ATTN_EXP_SIZE]) {
    for (int i = 0; i < static_cast<int>(YOLO_ATTN_EXP_SIZE); ++i) {
        const double v = 65535.0 * std::exp(-static_cast<double>(i) / 32.0);
        lut[i] = static_cast<uint16_t>(std::llround(v));
    }
}

static void fill_act_pattern(std::vector<word128_t>& ddr, uint32_t base, uint32_t npix, uint32_t ch, int seed) {
    const uint32_t nw = (ch + 15) / 16;
    for (uint32_t p = 0; p < npix; ++p) {
        for (uint32_t b = 0; b < nw; ++b) {
            word128_t w = make_zero_word128();
            for (int l = 0; l < 16; ++l) {
                if (b * 16 + l < ch) {
                    const uint32_t idx = p * ch + b * 16 + l;
                    set_lane_i8(w, l, static_cast<int8_t>(((idx * 29 + seed) % 251) - 125));
                }
            }
            ddr[base + p * nw + b] = w;
        }
    }
}

static size_t pack_w1x1_beat(uint32_t base, int oc, int ic, int ic_blks) {
    return base + (static_cast<size_t>(oc / 16) * ic_blks + (ic / 16)) * GEMM_BEATS_PER_BLK + ((oc % 16) / 2);
}

static size_t pack_w3x3_beat(uint32_t base, int oc, int ic, int tap, int ic_blks) {
    const size_t word = (static_cast<size_t>(oc / 16) * 9 + tap) * ic_blks + (ic / 16);
    return base + word * GEMM_BEATS_PER_BLK + ((oc % 16) / 2);
}

static void fill_w1x1(std::vector<word256_t>& w256, uint32_t base, int ic, int oc, int seed) {
    const int ic_blks = (ic + 15) / 16;
    for (int o = 0; o < oc; ++o) {
        for (int i = 0; i < ic; ++i) {
            word256_t& beat = w256[pack_w1x1_beat(base, o, i, ic_blks)];
            word128_t half = (o & 1) ? get_hi128(beat) : get_lo128(beat);
            set_lane_i8(half, i % 16, static_cast<int8_t>((((o * ic + i) * 37 + seed) % 241) - 120));
            if (o & 1) set_hi128(beat, half); else set_lo128(beat, half);
        }
    }
}

static void fill_w3x3(std::vector<word256_t>& w256, uint32_t base, int ic, int oc, int seed) {
    const int ic_blks = (ic + 15) / 16;
    for (int o = 0; o < oc; ++o) {
        for (int i = 0; i < ic; ++i) {
            for (int t = 0; t < 9; ++t) {
                word256_t& beat = w256[pack_w3x3_beat(base, o, i, t, ic_blks)];
                word128_t half = (o & 1) ? get_hi128(beat) : get_lo128(beat);
                set_lane_i8(half, i % 16, static_cast<int8_t>(((((o * ic + i) * 9 + t) * 43 + seed) % 241) - 120));
                if (o & 1) set_hi128(beat, half); else set_lo128(beat, half);
            }
        }
    }
}

static bool check_words(const char* name, const word128_t* got, const std::vector<word128_t>& ref) {
    for (size_t i = 0; i < ref.size(); ++i) {
        for (int l = 0; l < 16; ++l) {
            const int8_t g = get_lane_i8(got[i], l);
            const int8_t r = get_lane_i8(ref[i], l);
            if (g != r) {
                std::cerr << "[FAIL] " << name << " word=" << i << " lane=" << l
                          << " expected=" << (int)r << " got=" << (int)g << "\n";
                return false;
            }
        }
    }
    std::cout << "[PASS] " << name << " (" << ref.size() << " words, 0-LSB mismatch)\n";
    return true;
}

int main() {
    // Unified DDR arena and parameter pools
    std::vector<word128_t> act_ddr(32768, make_zero_word128());
    std::vector<word256_t> weights_256(4096);
    std::vector<word128_t> weights_dw(512, make_zero_word128());
    std::vector<int32_t>   bias_folded(1024, 0);
    std::vector<uint16_t>  requant_m(2048, 0);
    std::vector<uint8_t>   requant_shift(2048, 20);
    std::vector<int8_t>    silu_luts(EPI_SILU_LUT_SIZE, 0);
    std::vector<int16_t>   res_luts(EPI_RES_LUT_SIZE, 0);

    build_silu_lut(silu_luts.data(), -4);
    build_res_lut(res_luts.data(), 0.75, 0);

    for (size_t c = 0; c < 1024; ++c) {
        bias_folded[c]   = static_cast<int32_t>(((c * 131 + 17) % 1001) - 500);
        requant_m[c]     = static_cast<uint16_t>(20000 + (c * 197) % 25000);
        requant_shift[c] = 22;
    }
    // Softmax scale + 512-entry exp table in requant_m[1024..1536]
    const uint32_t SM_PARAM = 1024;
    const uint32_t EXP_OFF  = 1025;
    requant_m[SM_PARAM]     = 16384;
    requant_shift[SM_PARAM] = 18;
    build_exp_lut(&requant_m[EXP_OFF]);
    // AV requant params at offset 512 (64 channels, bias=0)
    const uint32_t AV_PARAM = 512;
    for (uint32_t c = 0; c < 64; ++c) {
        bias_folded[AV_PARAM + c]   = 0;
        requant_m[AV_PARAM + c]     = 24000;
        requant_shift[AV_PARAM + c] = 20;
    }

    // Memory map inside act_ddr[] (word128_t offsets)
    const uint32_t OFF_C3_IN      = 0;     // 16x16 x 1 = 256
    const uint32_t OFF_C3_S2_OUT  = 512;   // 8x8 x 2   = 128
    const uint32_t OFF_C3_S1_OUT  = 1024;  // 8x8 x 2   = 128 (pre-filled for res_add)
    const uint32_t OFF_C1_RES     = 1536;  // 8x8 x 2   = 128
    const uint32_t OFF_C1_OUT     = 2048;  // 8x8 x 2   = 128
    const uint32_t OFF_FX16_OUT   = 2560;  // 8x8 x 2   = 128 (16ch FX16 -> 2 words/pix)
    const uint32_t OFF_DECONV_OUT = 3072;  // 16x16 x 1 = 256
    const uint32_t OFF_SPPF_IN    = 4096;  // 10x10 x 8 = 800
    const uint32_t OFF_SPPF_OUT   = 5120;  // 10x10 x 32 = 3200
    const uint32_t OFF_DW_IN      = 9000;  // 10x10 x 4 = 400
    const uint32_t OFF_DW_OUT     = 9600;  // 10x10 x 4 = 400
    const uint32_t OFF_UP2_OUT    = 10200; // 16x16 x 2 = 512
    const uint32_t OFF_UP4_IN     = 11000; // 4x4 x 1   = 16
    const uint32_t OFF_UP4_OUT    = 11200; // 16x16 x 1 = 256
    const uint32_t OFF_EADD_OUT   = 11600; // 8x8 x 2   = 128
    const uint32_t OFF_CAT_DST    = 12000; // 8x8 x 2   = 128 (dst_pitch=2, ch_off=1)
    const uint32_t OFF_PSA_QKV    = 13000; // 10x10 x 16 = 1600 (nh=2, kd=32, hd=64)
    const uint32_t OFF_PSA_OUT    = 15000; // 10x10 x 8  = 800

    fill_act_pattern(act_ddr, OFF_C3_IN, 256, 16, 7);
    fill_act_pattern(act_ddr, OFF_C3_S1_OUT, 64, 32, 13);
    fill_act_pattern(act_ddr, OFF_C1_RES, 64, 32, 19);
    fill_act_pattern(act_ddr, OFF_SPPF_IN, 100, 128, 23);
    fill_act_pattern(act_ddr, OFF_DW_IN, 100, 64, 31);
    fill_act_pattern(act_ddr, OFF_UP4_IN, 16, 16, 37);
    fill_act_pattern(act_ddr, OFF_PSA_QKV, 100, 256, 41);

    // Save pre-op copy of OFF_C3_S1_OUT for residual golden check
    std::vector<word128_t> c3_s1_prev(act_ddr.begin() + OFF_C3_S1_OUT, act_ddr.begin() + OFF_C3_S1_OUT + 128);

    // Populate weights
    const uint32_t W_C3_S2  = 0;    // 2 oc_tiles * 9 * 1 * 8 = 144 beats
    const uint32_t W_C3_S1  = 200;  // 2 oc_tiles * 9 * 2 * 8 = 288 beats
    const uint32_t W_C1     = 600;  // 2 * 2 * 8 = 32 beats
    const uint32_t W_FX16   = 700;  // 1 * 2 * 8 = 16 beats
    const uint32_t W_DECONV = 800;  // 4 phases * (1 * 2 * 8) = 64 beats
    fill_w3x3(weights_256, W_C3_S2, 16, 32, 3);
    fill_w3x3(weights_256, W_C3_S1, 32, 32, 5);
    fill_w1x1(weights_256, W_C1, 32, 32, 7);
    fill_w1x1(weights_256, W_FX16, 32, 16, 11);
    for (int p = 0; p < 4; ++p) fill_w1x1(weights_256, W_DECONV + p * 16, 32, 16, 13 + p * 7);

    // DWConv weights: 64ch (36 words at 0) and 128ch PE (72 words at 64)
    for (size_t i = 0; i < weights_dw.size(); ++i) {
        word128_t w = make_zero_word128();
        for (int l = 0; l < 16; ++l) set_lane_i8(w, l, static_cast<int8_t>(((i * 17 + l * 13 + 5) % 231) - 115));
        weights_dw[i] = w;
    }

    // Build 12-op schedule covering ALL 10 opcodes
    std::vector<YoloOpDesc> ops(12);
    std::memset(ops.data(), 0, ops.size() * sizeof(YoloOpDesc));

    // Op 0: CONV3X3 s=2 (16x16x16 -> 8x8x32)
    ops[0].op = OP_CONV3X3; ops[0].epi_mode = EPI_SILU_INT8; ops[0].stride = 2; ops[0].in_zp = -6;
    ops[0].in_h = 16; ops[0].in_w = 16; ops[0].out_h = 8; ops[0].out_w = 8; ops[0].ic = 16; ops[0].oc = 32;
    ops[0].in_a_off = OFF_C3_IN; ops[0].out_off = OFF_C3_S2_OUT; ops[0].weight_off = W_C3_S2; ops[0].param_off = 0;

    // Op 1: CONV3X3 s=1 + residual add (8x8x32 -> 8x8x32)
    ops[1].op = OP_CONV3X3; ops[1].epi_mode = EPI_SILU_INT8; ops[1].stride = 1; ops[1].flags = YOLO_FLAG_RES_ADD;
    ops[1].in_zp = -4; ops[1].in_h = 8; ops[1].in_w = 8; ops[1].out_h = 8; ops[1].out_w = 8; ops[1].ic = 32; ops[1].oc = 32;
    ops[1].in_a_off = OFF_C3_S2_OUT; ops[1].out_off = OFF_C3_S1_OUT; ops[1].weight_off = W_C3_S1; ops[1].param_off = 32;

    // Op 2: CONV1X1 SiLU + fused res_lut add (8x8x32 -> 8x8x32)
    ops[2].op = OP_CONV1X1; ops[2].epi_mode = EPI_SILU_INT8; ops[2].flags = YOLO_FLAG_RES_ADD;
    ops[2].in_h = 8; ops[2].in_w = 8; ops[2].out_h = 8; ops[2].out_w = 8; ops[2].ic = 32; ops[2].oc = 32;
    ops[2].in_a_off = OFF_C3_S1_OUT; ops[2].in_b_off = OFF_C1_RES; ops[2].out_off = OFF_C1_OUT;
    ops[2].weight_off = W_C1; ops[2].param_off = 64;

    // Op 3: CONV1X1 EPI_HEAD_FX16 (8x8x32 -> 8x8x16 int16)
    ops[3].op = OP_CONV1X1; ops[3].epi_mode = EPI_HEAD_FX16;
    ops[3].in_h = 8; ops[3].in_w = 8; ops[3].out_h = 8; ops[3].out_w = 8; ops[3].ic = 32; ops[3].oc = 16;
    ops[3].in_a_off = OFF_C1_OUT; ops[3].out_off = OFF_FX16_OUT; ops[3].weight_off = W_FX16; ops[3].param_off = 96;

    // Op 4: DECONV2X2 (8x8x32 -> 16x16x16)
    ops[4].op = OP_DECONV2X2; ops[4].epi_mode = EPI_SILU_INT8;
    ops[4].in_h = 8; ops[4].in_w = 8; ops[4].out_h = 16; ops[4].out_w = 16; ops[4].ic = 32; ops[4].oc = 16;
    ops[4].in_a_off = OFF_C1_OUT; ops[4].out_off = OFF_DECONV_OUT; ops[4].weight_off = W_DECONV; ops[4].param_off = 112;

    // Op 5: SPPF_POOL (10x10x128 -> 10x10x512)
    ops[5].op = OP_SPPF_POOL; ops[5].in_h = 10; ops[5].in_w = 10; ops[5].out_h = 10; ops[5].out_w = 10;
    ops[5].ic = 128; ops[5].oc = 512; ops[5].in_a_off = OFF_SPPF_IN; ops[5].out_off = OFF_SPPF_OUT;

    // Op 6: DWCONV3X3 SiLU (10x10x64)
    ops[6].op = OP_DWCONV3X3; ops[6].epi_mode = EPI_SILU_INT8; ops[6].in_zp = -8;
    ops[6].in_h = 10; ops[6].in_w = 10; ops[6].out_h = 10; ops[6].out_w = 10; ops[6].ic = 64; ops[6].oc = 64;
    ops[6].in_a_off = OFF_DW_IN; ops[6].out_off = OFF_DW_OUT; ops[6].weight_off = 0; ops[6].param_off = 128;

    // Op 7: UPSAMPLE_2X (8x8x32 -> 16x16x32)
    ops[7].op = OP_UPSAMPLE_2X; ops[7].in_h = 8; ops[7].in_w = 8; ops[7].out_h = 16; ops[7].out_w = 16;
    ops[7].ic = 32; ops[7].oc = 32; ops[7].in_a_off = OFF_C1_OUT; ops[7].out_off = OFF_UP2_OUT;

    // Op 8: UPSAMPLE_4X (4x4x16 -> 16x16x16)
    ops[8].op = OP_UPSAMPLE_4X; ops[8].in_h = 4; ops[8].in_w = 4; ops[8].out_h = 16; ops[8].out_w = 16;
    ops[8].ic = 16; ops[8].oc = 16; ops[8].in_a_off = OFF_UP4_IN; ops[8].out_off = OFF_UP4_OUT;

    // Op 9: ELEM_ADD (8x8x32)
    ops[9].op = OP_ELEM_ADD; ops[9].in_h = 8; ops[9].in_w = 8; ops[9].out_h = 8; ops[9].out_w = 8;
    ops[9].ic = 32; ops[9].oc = 32; ops[9].in_a_off = OFF_C1_OUT; ops[9].in_b_off = OFF_C1_RES; ops[9].out_off = OFF_EADD_OUT;

    // Op 10: CONCAT_COPY (copy 16ch slice of OFF_C1_OUT into ch_off=1 of OFF_CAT_DST pitch=2)
    ops[10].op = OP_CONCAT_COPY; ops[10].in_h = 8; ops[10].in_w = 8; ops[10].out_h = 8; ops[10].out_w = 8;
    ops[10].ic = 16; ops[10].oc = 16; ops[10].src_pitch_w = 2; ops[10].dst_pitch_w = 2; ops[10].dst_ch_off_w = 1;
    ops[10].in_a_off = OFF_C1_OUT; ops[10].out_off = OFF_CAT_DST;

    // Op 11: PSABLOCK (10x10, nh=2, kd=32, hd=64 -> 128ch O + PE(V))
    ops[11].op = OP_PSABLOCK; ops[11].epi_mode = EPI_LINEAR_INT8; ops[11].in_zp = 0; ops[11].out_zp = 0;
    ops[11].in_h = 10; ops[11].in_w = 10; ops[11].out_h = 10; ops[11].out_w = 10; ops[11].ic = 256; ops[11].oc = 128;
    ops[11].in_a_off = OFF_PSA_QKV; ops[11].out_off = OFF_PSA_OUT;
    ops[11].weight_off = 64; ops[11].param_off = 256;
    ops[11].attn_nh = 2; ops[11].attn_kd = 32; ops[11].attn_hd = 64;
    ops[11].attn_sm_param = SM_PARAM; ops[11].attn_exp_off = EXP_OFF; ops[11].attn_av_param = AV_PARAM;

    // Pack descriptors into 32-bit word stream and execute full 12-op schedule on DUT
    std::vector<uint32_t> ops_u32(ops.size() * YOLO_OP_U32_WORDS, 0u);
    for (size_t i = 0; i < ops.size(); ++i) {
        pack_yolo_op_desc(ops[i], &ops_u32[i * YOLO_OP_U32_WORDS]);
    }
    yolo26n_seg_top(act_ddr.data(), ops_u32.data(), weights_256.data(), weights_dw.data(),
                    bias_folded.data(), requant_m.data(), requant_shift.data(),
                    reinterpret_cast<const uint32_t*>(silu_luts.data()),
                    reinterpret_cast<const uint32_t*>(res_luts.data()), static_cast<uint32_t>(ops.size()));

    // Verify each op against independent software reference
    bool ok = true;

    // Check Op 0: CONV3X3 s=2
    std::vector<word128_t> ref0(128, make_zero_word128());
    for (int y = 0; y < 8; ++y) for (int x = 0; x < 8; ++x) for (int oc = 0; oc < 32; ++oc) {
        int32_t acc = 0;
        for (int ic = 0; ic < 16; ++ic) for (int ky = 0; ky < 3; ++ky) for (int kx = 0; kx < 3; ++kx) {
            int iy = 2 * y + ky - 1, ix = 2 * x + kx - 1;
            int8_t a = (iy >= 0 && iy < 16 && ix >= 0 && ix < 16) ? get_lane_i8(act_ddr[OFF_C3_IN + iy * 16 + ix], ic) : -6;
            const word256_t& beat = weights_256[pack_w3x3_beat(W_C3_S2, oc, ic, ky * 3 + kx, 1)];
            int8_t w = get_lane_i8((oc & 1) ? get_hi128(beat) : get_lo128(beat), ic);
            acc += static_cast<int32_t>(a) * w;
        }
        int32_t idx = std::max(0, std::min(1023, ref_requant(acc, bias_folded[oc], requant_m[oc], requant_shift[oc]) + 512));
        set_lane_i8(ref0[(y * 8 + x) * 2 + oc / 16], oc % 16, silu_luts[idx]);
    }
    ok &= check_words("Op0 CONV3X3 s=2", &act_ddr[OFF_C3_S2_OUT], ref0);

    // Check Op 1: CONV3X3 s=1 + res_add
    std::vector<word128_t> ref1(128, make_zero_word128());
    for (int y = 0; y < 8; ++y) for (int x = 0; x < 8; ++x) for (int oc = 0; oc < 32; ++oc) {
        int32_t acc = 0;
        for (int ic = 0; ic < 32; ++ic) for (int ky = 0; ky < 3; ++ky) for (int kx = 0; kx < 3; ++kx) {
            int iy = y + ky - 1, ix = x + kx - 1;
            int8_t a = (iy >= 0 && iy < 8 && ix >= 0 && ix < 8) ? get_lane_i8(ref0[(iy * 8 + ix) * 2 + ic / 16], ic % 16) : -4;
            const word256_t& beat = weights_256[pack_w3x3_beat(W_C3_S1, oc, ic, ky * 3 + kx, 2)];
            int8_t w = get_lane_i8((oc & 1) ? get_hi128(beat) : get_lo128(beat), ic % 16);
            acc += static_cast<int32_t>(a) * w;
        }
        int32_t idx = std::max(0, std::min(1023, ref_requant(acc, bias_folded[32 + oc], requant_m[32 + oc], requant_shift[32 + oc]) + 512));
        int8_t prev = get_lane_i8(c3_s1_prev[(y * 8 + x) * 2 + oc / 16], oc % 16);
        set_lane_i8(ref1[(y * 8 + x) * 2 + oc / 16], oc % 16, ref_clamp_i8(static_cast<int32_t>(prev) + silu_luts[idx]));
    }
    ok &= check_words("Op1 CONV3X3 s=1 + res_add", &act_ddr[OFF_C3_S1_OUT], ref1);

    // Check Op 2: CONV1X1 SiLU + fused res_lut
    std::vector<word128_t> ref2(128, make_zero_word128());
    for (int p = 0; p < 64; ++p) for (int oc = 0; oc < 32; ++oc) {
        int32_t acc = 0;
        for (int ic = 0; ic < 32; ++ic) {
            int8_t a = get_lane_i8(ref1[p * 2 + ic / 16], ic % 16);
            const word256_t& beat = weights_256[pack_w1x1_beat(W_C1, oc, ic, 2)];
            int8_t w = get_lane_i8((oc & 1) ? get_hi128(beat) : get_lo128(beat), ic % 16);
            acc += static_cast<int32_t>(a) * w;
        }
        int32_t idx = std::max(0, std::min(1023, ref_requant(acc, bias_folded[64 + oc], requant_m[64 + oc], requant_shift[64 + oc]) + 512));
        int8_t rq = get_lane_i8(act_ddr[OFF_C1_RES + p * 2 + oc / 16], oc % 16);
        set_lane_i8(ref2[p * 2 + oc / 16], oc % 16, ref_clamp_i8(static_cast<int32_t>(silu_luts[idx]) + res_luts[rq + 128]));
    }
    ok &= check_words("Op2 CONV1X1 SiLU + res_lut", &act_ddr[OFF_C1_OUT], ref2);

    // Check Op 3: CONV1X1 EPI_HEAD_FX16
    std::vector<word128_t> ref3(128, make_zero_word128());
    for (int p = 0; p < 64; ++p) for (int oc = 0; oc < 16; ++oc) {
        int32_t acc = 0;
        for (int ic = 0; ic < 32; ++ic) {
            int8_t a = get_lane_i8(ref2[p * 2 + ic / 16], ic % 16);
            const word256_t& beat = weights_256[pack_w1x1_beat(W_FX16, oc, ic, 2)];
            int8_t w = get_lane_i8((oc & 1) ? get_hi128(beat) : get_lo128(beat), ic % 16);
            acc += static_cast<int32_t>(a) * w;
        }
        int16_t fx = ref_clamp_i16(ref_requant(acc, bias_folded[96 + oc], requant_m[96 + oc], requant_shift[96 + oc]));
        set_lane_i16(ref3[p * 2 + (oc / 8)], oc % 8, fx);
    }
    ok &= check_words("Op3 CONV1X1 EPI_HEAD_FX16", &act_ddr[OFF_FX16_OUT], ref3);

    // Check Op 4: DECONV2X2
    std::vector<word128_t> ref4(256, make_zero_word128());
    for (int ph = 0; ph < 4; ++ph) for (int y = 0; y < 8; ++y) for (int x = 0; x < 8; ++x) for (int oc = 0; oc < 16; ++oc) {
        int32_t acc = 0;
        for (int ic = 0; ic < 32; ++ic) {
            int8_t a = get_lane_i8(ref2[(y * 8 + x) * 2 + ic / 16], ic % 16);
            const word256_t& beat = weights_256[pack_w1x1_beat(W_DECONV + ph * 16, oc, ic, 2)];
            int8_t w = get_lane_i8((oc & 1) ? get_hi128(beat) : get_lo128(beat), ic % 16);
            acc += static_cast<int32_t>(a) * w;
        }
        int32_t idx = std::max(0, std::min(1023, ref_requant(acc, bias_folded[112 + ph * 16 + oc], requant_m[112 + ph * 16 + oc], requant_shift[112 + ph * 16 + oc]) + 512));
        set_lane_i8(ref4[(2 * y + ph / 2) * 16 + (2 * x + ph % 2)], oc, silu_luts[idx]);
    }
    ok &= check_words("Op4 DECONV2X2 (4-phase)", &act_ddr[OFF_DECONV_OUT], ref4);

    // Check Op 5: SPPF_POOL
    std::vector<word128_t> ref5(3200, make_zero_word128());
    sppf_pool_concat(&act_ddr[OFF_SPPF_IN], ref5.data());
    ok &= check_words("Op5 SPPF_POOL", &act_ddr[OFF_SPPF_OUT], ref5);

    // Check Op 6: DWCONV3X3
    std::vector<word128_t> ref6(400, make_zero_word128());
    for (int y = 0; y < 10; ++y) for (int x = 0; x < 10; ++x) for (int c = 0; c < 64; ++c) {
        int32_t acc = 0;
        for (int ky = 0; ky < 3; ++ky) for (int kx = 0; kx < 3; ++kx) {
            int iy = y + ky - 1, ix = x + kx - 1;
            int8_t a = (iy >= 0 && iy < 10 && ix >= 0 && ix < 10) ? get_lane_i8(act_ddr[OFF_DW_IN + (iy * 10 + ix) * 4 + c / 16], c % 16) : -8;
            int8_t w = get_lane_i8(weights_dw[(c / 16) * 9 + ky * 3 + kx], c % 16);
            acc += static_cast<int32_t>(a) * w;
        }
        int32_t idx = std::max(0, std::min(1023, ref_requant(acc, bias_folded[128 + c], requant_m[128 + c], requant_shift[128 + c]) + 512));
        set_lane_i8(ref6[(y * 10 + x) * 4 + c / 16], c % 16, silu_luts[idx]);
    }
    ok &= check_words("Op6 DWCONV3X3 SiLU", &act_ddr[OFF_DW_OUT], ref6);

    // Check Op 7 & Op 8: UPSAMPLE 2x & 4x
    std::vector<word128_t> ref7(512, make_zero_word128()), ref8(256, make_zero_word128());
    for (int y = 0; y < 16; ++y) for (int x = 0; x < 16; ++x) {
        for (int b = 0; b < 2; ++b) ref7[(y * 16 + x) * 2 + b] = ref2[((y / 2) * 8 + (x / 2)) * 2 + b];
        ref8[y * 16 + x] = act_ddr[OFF_UP4_IN + (y / 4) * 4 + (x / 4)];
    }
    ok &= check_words("Op7 UPSAMPLE_2X", &act_ddr[OFF_UP2_OUT], ref7);
    ok &= check_words("Op8 UPSAMPLE_4X", &act_ddr[OFF_UP4_OUT], ref8);

    // Check Op 9: ELEM_ADD
    std::vector<word128_t> ref9(128, make_zero_word128());
    for (int i = 0; i < 128; ++i) for (int l = 0; l < 16; ++l) {
        int8_t a = get_lane_i8(ref2[i], l), b = get_lane_i8(act_ddr[OFF_C1_RES + i], l);
        set_lane_i8(ref9[i], l, ref_clamp_i8(static_cast<int32_t>(a) + res_luts[b + 128]));
    }
    ok &= check_words("Op9 ELEM_ADD", &act_ddr[OFF_EADD_OUT], ref9);

    // Check Op 10: CONCAT_COPY
    std::vector<word128_t> ref10(128, make_zero_word128());
    for (int p = 0; p < 64; ++p) ref10[p * 2 + 1] = ref2[p * 2];
    ok &= check_words("Op10 CONCAT_COPY", &act_ddr[OFF_CAT_DST], ref10);

    // Check Op 11: PSABLOCK (nh=2, kd=32, hd=64, 10x10)
    std::vector<word128_t> ref11(800, make_zero_word128());
    std::vector<int8_t> ref_v(100 * 128, 0), ref_o(100 * 128, 0);
    for (int a = 0; a < 100; ++a) for (int h = 0; h < 2; ++h) for (int d = 0; d < 64; ++d) {
        ref_v[a * 128 + h * 64 + d] = get_lane_i8(act_ddr[OFF_PSA_QKV + a * 16 + h * 8 + 4 + d / 16], d % 16);
    }
    for (int h = 0; h < 2; ++h) {
        for (int a = 0; a < 100; ++a) {
            int32_t scores[100], amax = -2147483647 - 1;
            for (int b = 0; b < 100; ++b) {
                int32_t s = 0;
                for (int d = 0; d < 32; ++d) {
                    int8_t q = get_lane_i8(act_ddr[OFF_PSA_QKV + a * 16 + h * 8 + d / 16], d % 16);
                    int8_t k = get_lane_i8(act_ddr[OFF_PSA_QKV + b * 16 + h * 8 + 2 + d / 16], d % 16);
                    s += static_cast<int32_t>(q) * k;
                }
                scores[b] = s;
                if (s > amax) amax = s;
            }
            uint16_t e[100]; uint32_t sum = 0;
            for (int b = 0; b < 100; ++b) {
                int32_t idx = ref_requant(amax - scores[b], 0, requant_m[SM_PARAM], requant_shift[SM_PARAM]);
                e[b] = (idx >= static_cast<int32_t>(YOLO_ATTN_EXP_SIZE)) ? 0 : requant_m[EXP_OFF + idx];
                sum += e[b];
            }
            uint32_t recip = (255u << 24) / sum;
            uint8_t p[100];
            for (int b = 0; b < 100; ++b) {
                uint32_t pv = (static_cast<uint32_t>(e[b]) * recip + (1u << 23)) >> 24;
                p[b] = static_cast<uint8_t>(pv > 255u ? 255u : pv);
            }
            for (int d = 0; d < 64; ++d) {
                int32_t acc = 0;
                for (int b = 0; b < 100; ++b) acc += static_cast<int32_t>(p[b]) * ref_v[b * 128 + h * 64 + d];
                ref_o[a * 128 + h * 64 + d] = ref_clamp_i8(ref_requant(acc, 0, requant_m[AV_PARAM + d], requant_shift[AV_PARAM + d]));
            }
        }
    }
    for (int y = 0; y < 10; ++y) for (int x = 0; x < 10; ++x) for (int c = 0; c < 128; ++c) {
        int32_t acc = 0;
        for (int ky = 0; ky < 3; ++ky) for (int kx = 0; kx < 3; ++kx) {
            int iy = y + ky - 1, ix = x + kx - 1;
            int8_t a = (iy >= 0 && iy < 10 && ix >= 0 && ix < 10) ? ref_v[(iy * 10 + ix) * 128 + c] : 0;
            int8_t w = get_lane_i8(weights_dw[64 + (c / 16) * 9 + ky * 3 + kx], c % 16);
            acc += static_cast<int32_t>(a) * w;
        }
        int8_t pe = ref_clamp_i8(ref_requant(acc, bias_folded[256 + c], requant_m[256 + c], requant_shift[256 + c]));
        set_lane_i8(ref11[(y * 10 + x) * 8 + c / 16], c % 16, ref_clamp_i8(static_cast<int32_t>(ref_o[(y * 10 + x) * 128 + c]) + pe));
    }
    ok &= check_words("Op11 PSABLOCK (QK+SM+AV+PE)", &act_ddr[OFF_PSA_OUT], ref11);

    if (ok) {
        std::cout << "\nALL 12 YOLO26N_SEG_TOP TESTS PASSED (ALL 10 OPCODES, 0-LSB MISMATCH)!\n";
        return 0;
    }
    return 1;
}
