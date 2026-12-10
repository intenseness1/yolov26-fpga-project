#include "spatial_ops.h"
#include <cmath>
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

void build_res_lut(int16_t lut[EPI_RES_LUT_SIZE], double scale_ratio) {
    for (int i = 0; i < EPI_RES_LUT_SIZE; ++i) {
        const int x = i - (EPI_RES_LUT_SIZE / 2);
        lut[i] = static_cast<int16_t>(std::lround(x * scale_ratio));
    }
}

bool test_elem_add_case(const char* name, uint16_t H, uint16_t W, uint16_t C, double ratio, uint32_t seed) {
    const int c_blks = C / GEMM_IC_LANES;
    std::vector<word128_t> in_a(SPATIAL_MAX_ACT_WORDS, make_zero_word128());
    std::vector<word128_t> in_b(SPATIAL_MAX_ACT_WORDS, make_zero_word128());
    std::vector<word128_t> out_buf(SPATIAL_MAX_ACT_WORDS, make_zero_word128());
    std::vector<word128_t> weights_dw(SPATIAL_MAX_DW_WEIGHTS, make_zero_word128());
    std::vector<int32_t>   bias(SPATIAL_MAX_CH, 0);
    std::vector<uint16_t>  req_m(SPATIAL_MAX_CH, 1);
    std::vector<uint8_t>   req_sh(SPATIAL_MAX_CH, 0);
    int8_t  silu_lut[EPI_SILU_LUT_SIZE] = {};
    int16_t res_lut[EPI_RES_LUT_SIZE]   = {};
    build_res_lut(res_lut, ratio);

    uint32_t rng = seed;
    for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
            for (int c = 0; c < C; ++c) {
                write_nhwc16(in_a, W, c_blks, h, w, c, prng_i8(rng));
                write_nhwc16(in_b, W, c_blks, h, w, c, prng_i8(rng));
            }
        }
    }

    SpatialOpCfg cfg{};
    cfg.mode     = SPATIAL_ELEM_ADD;
    cfg.in_h     = H;
    cfg.in_w     = W;
    cfg.channels = C;

    spatial_ops_engine(
        in_a.data(), in_b.data(), out_buf.data(),
        weights_dw.data(), bias.data(), req_m.data(), req_sh.data(),
        silu_lut, res_lut, cfg
    );

    for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
            for (int c = 0; c < C; ++c) {
                const int8_t a = read_nhwc16(in_a, W, c_blks, h, w, c);
                const int8_t b = read_nhwc16(in_b, W, c_blks, h, w, c);
                const int8_t expected = epilogue_res_add_lane(a, b, res_lut);
                const int8_t actual   = read_nhwc16(out_buf, W, c_blks, h, w, c);
                if (actual != expected) {
                    std::cerr << "[FAIL] " << name << " mismatch at (" << h << "," << w << "," << c
                              << "): expected " << static_cast<int>(expected)
                              << ", got " << static_cast<int>(actual) << '\n';
                    return false;
                }
            }
        }
    }
    std::cout << "[PASS] " << name << " (" << C << "ch @ " << H << "x" << W << ", ratio=" << ratio << ")\n";
    return true;
}

void build_silu_lut(int8_t lut[EPI_SILU_LUT_SIZE]) {
    for (int i = 0; i < EPI_SILU_LUT_SIZE; ++i) {
        const double x = static_cast<double>(i - (EPI_SILU_LUT_SIZE / 2)) / 8.0;
        const double y = (x / (1.0 + std::exp(-x))) * 8.0;
        lut[i] = epilogue_clamp_i8(static_cast<int32_t>(std::lround(y)));
    }
}

bool test_dwconv_case(
    const char*  name,
    uint16_t     H,
    uint16_t     W,
    uint16_t     C,
    EpilogueMode epi_mode,
    int8_t       in_zp,
    int8_t       out_zp,
    uint32_t     seed
) {
    const int c_blks = C / GEMM_IC_LANES;
    std::vector<word128_t> in_a(SPATIAL_MAX_ACT_WORDS, make_zero_word128());
    std::vector<word128_t> in_b(SPATIAL_MAX_ACT_WORDS, make_zero_word128());
    std::vector<word128_t> out_buf(SPATIAL_MAX_ACT_WORDS, make_zero_word128());
    std::vector<word128_t> weights_dw(SPATIAL_MAX_DW_WEIGHTS, make_zero_word128());
    std::vector<int32_t>   bias(SPATIAL_MAX_CH, 0);
    std::vector<uint16_t>  req_m(SPATIAL_MAX_CH, 1);
    std::vector<uint8_t>   req_sh(SPATIAL_MAX_CH, 0);
    int8_t  silu_lut[EPI_SILU_LUT_SIZE] = {};
    int16_t res_lut[EPI_RES_LUT_SIZE]   = {};
    build_silu_lut(silu_lut);

    uint32_t rng = seed;
    std::vector<int8_t> dense_in(H * W * C);
    for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
            for (int c = 0; c < C; ++c) {
                const int8_t v = prng_i8(rng);
                dense_in[(h * W + w) * C + c] = v;
                write_nhwc16(in_a, W, c_blks, h, w, c, v);
            }
        }
    }

    std::vector<int8_t> dense_w(C * 9);
    for (int cb = 0; cb < c_blks; ++cb) {
        for (int t = 0; t < 9; ++t) {
            word128_t ww = make_zero_word128();
            for (int l = 0; l < GEMM_IC_LANES; ++l) {
                const int c = cb * GEMM_IC_LANES + l;
                const int8_t wv = prng_i8(rng);
                dense_w[c * 9 + t] = wv;
                set_lane_i8(ww, l, wv);
            }
            weights_dw[cb * 9 + t] = ww;
        }
    }

    for (int c = 0; c < C; ++c) {
        bias[c]   = static_cast<int32_t>(prng_i8(rng)) * 16;
        req_m[c]  = static_cast<uint16_t>(128 + (c % 64));
        req_sh[c] = 14;
    }

    SpatialOpCfg cfg{};
    cfg.mode          = SPATIAL_DWCONV3X3;
    cfg.epi_mode      = epi_mode;
    cfg.in_h          = H;
    cfg.in_w          = W;
    cfg.channels      = C;
    cfg.weight_offset = 0;
    cfg.param_offset  = 0;
    cfg.in_zp         = in_zp;
    cfg.out_zp        = out_zp;

    spatial_ops_engine(
        in_a.data(), in_b.data(), out_buf.data(),
        weights_dw.data(), bias.data(), req_m.data(), req_sh.data(),
        silu_lut, res_lut, cfg
    );

    for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
            for (int c = 0; c < C; ++c) {
                int32_t acc = 0;
                for (int ky = 0; ky < 3; ++ky) {
                    for (int kx = 0; kx < 3; ++kx) {
                        const int iy = h + ky - 1;
                        const int ix = w + kx - 1;
                        const int8_t xv = (iy >= 0 && iy < H && ix >= 0 && ix < W)
                                              ? dense_in[(iy * W + ix) * C + c]
                                              : in_zp;
                        acc += static_cast<int32_t>(xv) * static_cast<int32_t>(dense_w[c * 9 + ky * 3 + kx]);
                    }
                }
                const int32_t biased  = epilogue_add_bias_lane(acc, bias[c]);
                const int32_t shifted = epilogue_requant_lane(biased, req_m[c], req_sh[c]);
                const int8_t expected = (epi_mode == EPI_SILU_INT8)
                                            ? epilogue_silu_i8_lane(shifted, silu_lut)
                                            : epilogue_linear_i8_lane(shifted, out_zp);
                const int8_t actual   = read_nhwc16(out_buf, W, c_blks, h, w, c);
                if (actual != expected) {
                    std::cerr << "[FAIL] " << name << " mismatch at (" << h << "," << w << "," << c
                              << "): expected " << static_cast<int>(expected)
                              << ", got " << static_cast<int>(actual) << '\n';
                    return false;
                }
            }
        }
    }
    std::cout << "[PASS] " << name << " (" << C << "ch @ " << H << "x" << W << ")\n";
    return true;
}

} // namespace

int main() {
    bool ok = true;

    // DWConv 3x3: representative YOLO26n-seg shapes (SiLU for Seg26.cv3, Linear for Attn.pe)
    ok &= test_dwconv_case("DWConv Seg26.cv3.P3 (SiLU)",  40, 40,  64, EPI_SILU_INT8,   -12,  0, 101);
    ok &= test_dwconv_case("DWConv Seg26.cv3.P4 (SiLU)",  20, 20,  80, EPI_SILU_INT8,     5,  0, 202);
    ok &= test_dwconv_case("DWConv Seg26.cv3.P5 (SiLU)",  10, 10, 256, EPI_SILU_INT8,    -3,  0, 303);
    ok &= test_dwconv_case("DWConv L10.Attn.pe (Linear)", 10, 10, 128, EPI_LINEAR_INT8,   0, -7, 404);

    // All 4 YOLO26n-seg @ 320x320 upsample shapes
    ok &= test_upsample_case("Upsample L11 Neck (2x)",   10, 10, 256, 2, 505);
    ok &= test_upsample_case("Upsample L14 Neck (2x)",   20, 20, 128, 2, 606);
    ok &= test_upsample_case("Upsample Proto26 P4 (2x)", 20, 20,  64, 2, 707);
    ok &= test_upsample_case("Upsample Proto26 P5 (4x)", 10, 10,  64, 4, 808);

    // ElemAdd rescaled (Proto26 multi-scale fusion + saturation check)
    ok &= test_elem_add_case("ElemAdd Proto26.fuse_add",  40, 40,  64, 0.75, 909);
    ok &= test_elem_add_case("ElemAdd Saturation (1.5x)", 10, 10, 128, 1.50, 910);

    if (!ok) {
        return 1;
    }
    std::cout << "All 10 spatial_ops tests passed (0 LSB mismatches)\n";
    return 0;
}
