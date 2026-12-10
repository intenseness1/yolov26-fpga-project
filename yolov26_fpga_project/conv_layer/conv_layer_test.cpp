#include "../gemm_engine/gemm_engine.h"  // word types, lane helpers, epilogue, Conv3x3Cfg, conv3x3_silu

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

constexpr int REF_KERNEL      = 3;
constexpr int REF_KERNEL_TAPS = REF_KERNEL * REF_KERNEL;

// ============================================================================
// Offline Helper: Realistic SiLU LUT Generator
// ============================================================================

static void build_silu_lut(int8_t lut[EPI_SILU_LUT_SIZE], int8_t out_zp) {
    // Representative quantized SiLU table mapping signed 10-bit [-512..511] -> int8
    for (int i = 0; i < EPI_SILU_LUT_SIZE; ++i) {
        const double x = static_cast<double>(i - 512) / 64.0;
        const double y = x / (1.0 + std::exp(-x));
        int32_t q = static_cast<int32_t>(std::llround(y * 16.0)) + static_cast<int32_t>(out_zp);
        if (q > 127) q = 127;
        if (q < -128) q = -128;
        lut[i] = static_cast<int8_t>(q);
    }
}

// ============================================================================
// Independent Software Reference for Epilogue Math
// ============================================================================

static int32_t ref_requant(int32_t acc, int32_t bias, uint16_t m_q16, uint8_t shift) {
    const int64_t s = shift & 0x1Fu;
    const int64_t scaled = static_cast<int64_t>(acc + bias) * static_cast<int64_t>(m_q16);
    const int64_t round_bias = (s > 0) ? (1LL << (s - 1)) : 0LL;
    return static_cast<int32_t>((scaled + round_bias) >> s);
}

// Beat holding the weight for (output channel, input channel, kernel tap).
static size_t ref_weight_beat(const Conv3x3Cfg& cfg, int oc, int c, int tap) {
    const size_t ic_blks = (cfg.ic + GEMM_IC_LANES - 1) / GEMM_IC_LANES;
    const size_t word = (static_cast<size_t>(oc / GEMM_OC_LANES) * REF_KERNEL_TAPS + tap) * ic_blks
                      + c / GEMM_IC_LANES;
    return word * GEMM_BEATS_PER_BLK + (oc % GEMM_OC_LANES) / 2;
}

static bool test_conv3x3_layer(const char* name, const Conv3x3Cfg& cfg, int8_t out_zp) {
    const int in_dim   = cfg.in_dim;
    const int out_dim  = cfg.out_dim;
    const int ic       = cfg.ic;
    const int oc_num   = cfg.oc;
    const int stride   = cfg.stride;
    const int ic_blks  = (ic + GEMM_IC_LANES - 1) / GEMM_IC_LANES;
    const int oc_tiles = (oc_num + GEMM_OC_LANES - 1) / GEMM_OC_LANES;

    // Padded to match hls_config.cfg ap_memory interface depths so XSim cosim wrapper never over-reads.
    constexpr size_t TB_MIN_ACT_WORDS = 25600;
    constexpr size_t TB_MIN_W_BEATS   = 36864;
    constexpr size_t TB_MIN_PARAMS    = 256;

    std::vector<word128_t> input(
        std::max(TB_MIN_ACT_WORDS, static_cast<size_t>(in_dim) * in_dim * ic_blks));
    std::vector<word256_t> weights(
        std::max(TB_MIN_W_BEATS, static_cast<size_t>(oc_tiles) * REF_KERNEL_TAPS * ic_blks * GEMM_BEATS_PER_BLK));
    std::vector<word128_t> output(
        std::max(TB_MIN_ACT_WORDS, static_cast<size_t>(out_dim) * out_dim * oc_tiles));

    // Input pattern is indexed in pixel-then-channel order, as in the GEMM test.
    for (int y = 0; y < in_dim; ++y) {
        for (int x = 0; x < in_dim; ++x) {
            for (int c = 0; c < ic; ++c) {
                const size_t i = (static_cast<size_t>(y) * in_dim + x) * ic + c;
                set_lane_i8(input[(y * in_dim + x) * ic_blks + c / GEMM_IC_LANES], c % GEMM_IC_LANES,
                            static_cast<int8_t>(((i * 29 + 7) % 255) - 127));
            }
        }
    }
    for (int oc = 0; oc < oc_num; ++oc) {
        for (int c = 0; c < ic; ++c) {
            for (int tap = 0; tap < REF_KERNEL_TAPS; ++tap) {
                const size_t i = (static_cast<size_t>(oc) * ic + c) * REF_KERNEL_TAPS + tap;
                word256_t& beat = weights[ref_weight_beat(cfg, oc, c, tap)];
                word128_t half = (oc & 1) ? get_hi128(beat) : get_lo128(beat);
                set_lane_i8(half, c % GEMM_IC_LANES, static_cast<int8_t>(((i * 43 + 11) % 255) - 127));
                if (oc & 1) {
                    set_hi128(beat, half);
                } else {
                    set_lo128(beat, half);
                }
            }
        }
    }

    std::vector<int32_t>  bias_folded(std::max(TB_MIN_PARAMS, static_cast<size_t>(oc_num)), 0);
    std::vector<uint16_t> requant_m(std::max(TB_MIN_PARAMS, static_cast<size_t>(oc_num)), 0);
    std::vector<uint8_t>  requant_shift(std::max(TB_MIN_PARAMS, static_cast<size_t>(oc_num)), 0);
    for (int c = 0; c < oc_num; ++c) {
        bias_folded[c]   = static_cast<int32_t>(((c * 131 + 17) % 2001) - 1000);
        requant_m[c]     = static_cast<uint16_t>(18000 + (c * 197) % 30000);
        requant_shift[c] = 22;
    }

    int8_t silu_lut[EPI_SILU_LUT_SIZE];
    build_silu_lut(silu_lut, out_zp);

    conv3x3_silu(input.data(), weights.data(), bias_folded.data(), requant_m.data(),
                 requant_shift.data(), silu_lut, output.data(), cfg);

    // Bit-exact comparison with symmetric pad=1 and cfg.in_zp border fill
    for (int oc = 0; oc < oc_num; ++oc) {
        for (int y = 0; y < out_dim; ++y) {
            for (int x = 0; x < out_dim; ++x) {
                int32_t acc = 0;
                for (int c = 0; c < ic; ++c) {
                    for (int ky = 0; ky < REF_KERNEL; ++ky) {
                        for (int kx = 0; kx < REF_KERNEL; ++kx) {
                            const int iy = stride * y + ky - 1;
                            const int ix = stride * x + kx - 1;
                            const bool inside = (iy >= 0 && iy < in_dim && ix >= 0 && ix < in_dim);
                            const int8_t act_val = inside
                                ? get_lane_i8(input[(iy * in_dim + ix) * ic_blks + c / GEMM_IC_LANES],
                                              c % GEMM_IC_LANES)
                                : cfg.in_zp;
                            const word256_t& beat = weights[ref_weight_beat(cfg, oc, c, ky * REF_KERNEL + kx)];
                            const word128_t half = (oc & 1) ? get_hi128(beat) : get_lo128(beat);
                            acc += static_cast<int32_t>(act_val)
                                 * static_cast<int32_t>(get_lane_i8(half, c % GEMM_IC_LANES));
                        }
                    }
                }

                int32_t idx = ref_requant(acc, bias_folded[oc], requant_m[oc], requant_shift[oc]) + 512;
                if (idx < 0) idx = 0;
                if (idx > 1023) idx = 1023;
                const int8_t ref = silu_lut[idx];
                const int8_t got = get_lane_i8(output[(y * out_dim + x) * oc_tiles + oc / GEMM_OC_LANES],
                                               oc % GEMM_OC_LANES);
                if (got != ref) {
                    std::cerr << "[FAIL] " << name << " oc=" << oc << " y=" << y << " x=" << x
                              << " expected=" << (int)ref << " got=" << (int)got << "\n";
                    return false;
                }
            }
        }
    }

    std::cout << "[PASS] " << name << " (" << ic << "->" << oc_num
              << ", s=" << stride << ", zp=" << (int)cfg.in_zp << ", "
              << in_dim << "x" << in_dim << " -> " << out_dim << "x" << out_dim << ")\n";
    return true;
}

int main() {
    //                      in_dim, out_dim,  ic,  oc, stride, in_zp, use_res_add
    const Conv3x3Cfg l0   = {    16,       8,   3,  16,      2,   -12, false};
    const Conv3x3Cfg l7   = {    10,       5, 128, 256,      2,   -10, false};
    const Conv3x3Cfg c3k2 = {    10,      10,  64,  64,      1,    -8, false};
    const Conv3x3Cfg p5   = {    10,      10, 256,  64,      1,     0, false};
    const Conv3x3Cfg odd  = {    10,      10,  20,  40,      1,    -5, false};

    if (test_conv3x3_layer("L0-style (s=2, ic=3)", l0, -4) &&
        test_conv3x3_layer("L7 (s=2, 128->256)", l7, -4) &&
        test_conv3x3_layer("C3k2 (s=1, 64->64)", c3k2, -4) &&
        test_conv3x3_layer("P5 head (s=1, 256->64)", p5, -4) &&
        test_conv3x3_layer("Odd ch (s=1, 20->40)", odd, -4)) {
        std::cout << "\nALL CONV3X3 BLOCK TESTS PASSED (0-LSB mismatch)!\n";
        return 0;
    }
    return 1;
}
