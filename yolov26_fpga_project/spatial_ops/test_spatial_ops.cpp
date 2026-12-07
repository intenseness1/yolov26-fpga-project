#include "spatial_ops.h"
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

int8_t read_nhwc16(const std::vector<word128_t>& buf, int W, int c_blks, int h, int w, int ch) {
    const int idx = (h * W + w) * c_blks + (ch / GEMM_IC_LANES);
    return get_lane_i8(buf[idx], ch % GEMM_IC_LANES);
}

void write_nhwc16(std::vector<word128_t>& buf, int W, int c_blks, int h, int w, int ch, int8_t val) {
    const int idx = (h * W + w) * c_blks + (ch / GEMM_IC_LANES);
    set_lane_i8(buf[idx], ch % GEMM_IC_LANES, val);
}

int8_t prng_i8(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return static_cast<int8_t>((state >> 24) - 128);
}

bool test_upsample_case(const char* name, uint16_t in_h, uint16_t in_w, uint16_t C, uint8_t scale, uint32_t seed) {
    const int c_blks = C / GEMM_IC_LANES;
    const uint16_t out_h = static_cast<uint16_t>(in_h * scale);
    const uint16_t out_w = static_cast<uint16_t>(in_w * scale);

    std::vector<word128_t> in_a(SPATIAL_MAX_ACT_WORDS, make_zero_word128());
    std::vector<word128_t> in_b(SPATIAL_MAX_ACT_WORDS, make_zero_word128());
    std::vector<word128_t> out_buf(SPATIAL_MAX_ACT_WORDS, make_zero_word128());
    std::vector<word128_t> weights_dw(SPATIAL_MAX_DW_WEIGHTS, make_zero_word128());
    std::vector<int32_t>   bias(SPATIAL_MAX_CH, 0);
    std::vector<uint16_t>  req_m(SPATIAL_MAX_CH, 1);
    std::vector<uint8_t>   req_sh(SPATIAL_MAX_CH, 0);
    int8_t  silu_lut[EPI_SILU_LUT_SIZE] = {};
    int16_t res_lut[EPI_RES_LUT_SIZE]   = {};

    uint32_t rng = seed;
    for (int h = 0; h < in_h; ++h) {
        for (int w = 0; w < in_w; ++w) {
            for (int c = 0; c < C; ++c) {
                write_nhwc16(in_a, in_w, c_blks, h, w, c, prng_i8(rng));
            }
        }
    }

    SpatialOpCfg cfg{};
    cfg.mode     = (scale == 2) ? SPATIAL_UPSAMPLE_2X : SPATIAL_UPSAMPLE_4X;
    cfg.in_h     = in_h;
    cfg.in_w     = in_w;
    cfg.channels = C;

    spatial_ops_engine(
        in_a.data(), in_b.data(), out_buf.data(),
        weights_dw.data(), bias.data(), req_m.data(), req_sh.data(),
        silu_lut, res_lut, cfg
    );

    for (int oh = 0; oh < out_h; ++oh) {
        for (int ow = 0; ow < out_w; ++ow) {
            for (int c = 0; c < C; ++c) {
                const int8_t expected = read_nhwc16(in_a, in_w, c_blks, oh / scale, ow / scale, c);
                const int8_t actual   = read_nhwc16(out_buf, out_w, c_blks, oh, ow, c);
                if (actual != expected) {
                    std::cerr << "[FAIL] " << name << " mismatch at (" << oh << "," << ow << "," << c
                              << "): expected " << static_cast<int>(expected)
                              << ", got " << static_cast<int>(actual) << '\n';
                    return false;
                }
            }
        }
    }
    std::cout << "[PASS] " << name << " (" << C << "ch, " << in_h << "x" << in_w
              << " -> " << out_h << "x" << out_w << ")\n";
    return true;
}

} // namespace

int main() {
    bool ok = true;

    // All 4 YOLO26n-seg @ 320x320 upsample shapes
    ok &= test_upsample_case("Upsample L11 Neck (2x)",   10, 10, 256, 2, 505);
    ok &= test_upsample_case("Upsample L14 Neck (2x)",   20, 20, 128, 2, 606);
    ok &= test_upsample_case("Upsample Proto26 P4 (2x)", 20, 20,  64, 2, 707);
    ok &= test_upsample_case("Upsample Proto26 P5 (4x)", 10, 10,  64, 4, 808);

    if (!ok) {
        return 1;
    }
    std::cout << "All upsample_nearest tests passed (0 mismatches)\n";
    return 0;
}
