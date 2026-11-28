#include "gemm_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

// These buffer capacities match the interface depths in hls_cosim.cfg.
// Co-simulation marshals the declared depths even when a mode ignores a port.
template <typename T>
static std::vector<T> pad_port(const std::vector<T>& data, size_t depth) {
    if (data.size() > depth) {
        throw std::length_error("GEMM test vector exceeds its HLS port depth");
    }
    std::vector<T> padded(depth);
    std::copy(data.begin(), data.end(), padded.begin());
    return padded;
}

static void run_gemm_test(
    const std::vector<word128_t>& input,
    const std::vector<word128_t>& residual,
    const std::vector<word128_t>& attention_rhs,
    std::vector<word128_t>& output,
    const std::vector<word256_t>& weights,
    const std::vector<int32_t>& bias,
    const std::vector<uint16_t>& requant_m,
    const std::vector<uint8_t>& requant_shift,
    const int8_t* silu_lut,
    const int16_t* res_lut,
    const Conv1x1LayerCfg& cfg
) {
    const auto input_port = pad_port(input, 25600);
    const auto residual_port = pad_port(residual, 25600);
    const auto rhs_port = pad_port(attention_rhs, 512);
    auto output_port = pad_port(output, 25600);
    const auto weights_port = pad_port(weights, 8192);
    const auto bias_port = pad_port(bias, 512);
    const auto multiplier_port = pad_port(requant_m, 512);
    const auto shift_port = pad_port(requant_shift, 512);

    int8_t silu_port[EPI_SILU_LUT_SIZE] = {};
    int16_t res_lut_port[EPI_RES_LUT_SIZE] = {};
    if (silu_lut != nullptr) {
        std::copy_n(silu_lut, EPI_SILU_LUT_SIZE, silu_port);
    }
    if (res_lut != nullptr) {
        std::copy_n(res_lut, EPI_RES_LUT_SIZE, res_lut_port);
    }

    conv1x1_gemm_engine(
        input_port.data(), residual_port.data(), rhs_port.data(), output_port.data(),
        weights_port.data(), bias_port.data(), multiplier_port.data(), shift_port.data(),
        silu_port, res_lut_port, cfg
    );

    // Keep earlier deconvolution phases in the output across successive calls.
    std::copy_n(output_port.data(), output.size(), output.data());
}

// ============================================================================
// Offline Helpers: Weight Packer & Realistic LUT Generators
// ============================================================================

static void pack_weights_ddr(
    const std::vector<int8_t>& raw,
    uint16_t oc,
    uint16_t ic,
    std::vector<word256_t>& ddr,
    uint32_t offset_256
) {
    const uint16_t oc_tiles = (oc + GEMM_OC_LANES - 1) / GEMM_OC_LANES;
    const uint16_t ic_blks  = (ic + GEMM_IC_LANES - 1) / GEMM_IC_LANES;
    const size_t needed = offset_256 + static_cast<size_t>(oc_tiles) * ic_blks * GEMM_BEATS_PER_BLK;
    if (ddr.size() < needed) {
        ddr.resize(needed);
    }

    for (uint16_t ot = 0; ot < oc_tiles; ++ot) {
        for (uint16_t ib = 0; ib < ic_blks; ++ib) {
            for (uint8_t pair = 0; pair < GEMM_BEATS_PER_BLK; ++pair) {
                word128_t lo, hi;
                for (int il = 0; il < GEMM_IC_LANES; ++il) {
                    const uint16_t c_in   = static_cast<uint16_t>(ib * GEMM_IC_LANES + il);
                    const uint16_t c_out0 = static_cast<uint16_t>(ot * GEMM_OC_LANES + pair * 2);
                    const uint16_t c_out1 = static_cast<uint16_t>(ot * GEMM_OC_LANES + pair * 2 + 1);

                    const int8_t w0 = (c_out0 < oc && c_in < ic) ? raw[c_out0 * ic + c_in] : 0;
                    const int8_t w1 = (c_out1 < oc && c_in < ic) ? raw[c_out1 * ic + c_in] : 0;
                    set_lane_i8(lo, il, w0);
                    set_lane_i8(hi, il, w1);
                }
                word256_t beat;
                set_lo128(beat, lo);
                set_hi128(beat, hi);

                const uint32_t idx = offset_256
                                   + (static_cast<uint32_t>(ot) * ic_blks + ib) * GEMM_BEATS_PER_BLK
                                   + pair;
                ddr[idx] = beat;
            }
        }
    }
}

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

static void build_res_lut(int16_t lut[EPI_RES_LUT_SIZE]) {
    // Representative residual rescale table mapping int8 [-128..127] -> int16 delta
    for (int i = 0; i < EPI_RES_LUT_SIZE; ++i) {
        const int32_t r = i - 128;
        lut[i] = static_cast<int16_t>((r * 3) / 4 + 2);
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

// ============================================================================
// Test 1: MODE_CONV1X1 (Linear INT8, SiLU INT8, SiLU + ResAdd, Head FX16)
// ============================================================================

static bool test_conv1x1_layer(
    const char* name,
    uint16_t h,
    uint16_t w,
    uint16_t ic,
    uint16_t oc,
    EpilogueMode epi_mode,
    bool use_res_add,
    int8_t out_zp,
    uint32_t weight_offset_256,
    uint32_t param_offset
) {
    const uint32_t num_pixels = static_cast<uint32_t>(h) * w;
    const uint16_t ic_blks    = (ic + GEMM_IC_LANES - 1) / GEMM_IC_LANES;
    const uint16_t oc_tiles   = (oc + GEMM_OC_LANES - 1) / GEMM_OC_LANES;

    std::vector<int8_t> in_raw(static_cast<size_t>(num_pixels) * ic);
    std::vector<int8_t> w_raw(static_cast<size_t>(oc) * ic);
    for (size_t i = 0; i < in_raw.size(); ++i) {
        in_raw[i] = static_cast<int8_t>(((i * 29 + 7) % 255) - 127);
    }
    for (size_t i = 0; i < w_raw.size(); ++i) {
        w_raw[i] = static_cast<int8_t>(((i * 43 + 11) % 255) - 127);
    }

    std::vector<word128_t> in_buf(static_cast<size_t>(num_pixels) * ic_blks);
    for (uint32_t p = 0; p < num_pixels; ++p) {
        for (uint16_t ib = 0; ib < ic_blks; ++ib) {
            word128_t word;
            for (int il = 0; il < GEMM_IC_LANES; ++il) {
                const uint16_t c = static_cast<uint16_t>(ib * GEMM_IC_LANES + il);
                set_lane_i8(word, il, (c < ic) ? in_raw[p * ic + c] : 0);
            }
            in_buf[p * ic_blks + ib] = word;
        }
    }

    std::vector<word256_t> ddr;
    pack_weights_ddr(w_raw, oc, ic, ddr, weight_offset_256);

    const size_t param_total = param_offset + oc;
    std::vector<int32_t>  bias_folded(param_total, 0);
    std::vector<uint16_t> requant_m(param_total, 0);
    std::vector<uint8_t>  requant_shift(param_total, 0);
    for (uint16_t c = 0; c < oc; ++c) {
        bias_folded[param_offset + c]   = static_cast<int32_t>(((c * 131 + 17) % 2001) - 1000);
        requant_m[param_offset + c]     = static_cast<uint16_t>(18000 + (c * 197) % 30000);
        requant_shift[param_offset + c] = static_cast<uint8_t>(epi_mode == EPI_HEAD_FX16 ? 15 : 22);
    }

    int8_t  silu_lut[EPI_SILU_LUT_SIZE];
    int16_t res_lut[EPI_RES_LUT_SIZE];
    build_silu_lut(silu_lut, out_zp);
    build_res_lut(res_lut);

    std::vector<word128_t> res_buf;
    if (use_res_add) {
        res_buf.resize(static_cast<size_t>(num_pixels) * oc_tiles);
        for (size_t i = 0; i < res_buf.size(); ++i) {
            word128_t rw;
            for (int ol = 0; ol < GEMM_OC_LANES; ++ol) {
                set_lane_i8(rw, ol, static_cast<int8_t>((((i * 19 + ol * 7) % 255) - 127)));
            }
            res_buf[i] = rw;
        }
    }

    const size_t words_per_tile = (epi_mode == EPI_HEAD_FX16) ? 2 : 1;
    std::vector<word128_t> out_buf(static_cast<size_t>(num_pixels) * oc_tiles * words_per_tile);

    Conv1x1LayerCfg cfg{};
    cfg.mode              = MODE_CONV1X1;
    cfg.epi_mode          = epi_mode;
    cfg.in_h              = h;
    cfg.in_w              = w;
    cfg.ic                = ic;
    cfg.oc                = oc;
    cfg.weight_offset_256 = weight_offset_256;
    cfg.param_offset      = param_offset;
    cfg.out_zp            = out_zp;
    cfg.use_res_add       = use_res_add;
    cfg.is_unsigned_act   = false;

    run_gemm_test(
        in_buf, res_buf, {}, out_buf, ddr, bias_folded, requant_m, requant_shift,
        (epi_mode == EPI_SILU_INT8) ? silu_lut : nullptr,
        use_res_add ? res_lut : nullptr,
        cfg
    );

    // Bit-exact comparison
    for (uint32_t p = 0; p < num_pixels; ++p) {
        for (uint16_t ot = 0; ot < oc_tiles; ++ot) {
            const uint32_t tile_idx = p * oc_tiles + ot;
            for (int ol = 0; ol < GEMM_OC_LANES; ++ol) {
                const uint16_t c_out = static_cast<uint16_t>(ot * GEMM_OC_LANES + ol);
                int32_t acc = 0;
                int32_t shifted = 0;
                if (c_out < oc) {
                    for (uint16_t c_in = 0; c_in < ic; ++c_in) {
                        acc += static_cast<int32_t>(in_raw[p * ic + c_in])
                             * static_cast<int32_t>(w_raw[c_out * ic + c_in]);
                    }
                    shifted = ref_requant(
                        acc,
                        bias_folded[param_offset + c_out],
                        requant_m[param_offset + c_out],
                        requant_shift[param_offset + c_out]
                    );
                }

                if (epi_mode == EPI_HEAD_FX16) {
                    const int16_t ref = ref_clamp_i16(shifted);
                    const int16_t got = get_lane_i16(out_buf[tile_idx * 2 + (ol / 8)], ol % 8);
                    if (got != ref) {
                        std::cerr << "[FAIL] " << name << " p=" << p << " oc=" << c_out
                                  << " expected=" << ref << " got=" << got << "\n";
                        return false;
                    }
                } else {
                    int8_t y = 0;
                    if (epi_mode == EPI_SILU_INT8) {
                        int32_t idx = shifted + 512;
                        if (idx < 0) idx = 0;
                        if (idx > 1023) idx = 1023;
                        y = silu_lut[idx];
                    } else {
                        y = ref_clamp_i8(shifted + static_cast<int32_t>(out_zp));
                    }
                    if (use_res_add) {
                        const int8_t rq = get_lane_i8(res_buf[tile_idx], ol);
                        y = ref_clamp_i8(static_cast<int32_t>(y) + static_cast<int32_t>(res_lut[rq + 128]));
                    }
                    const int8_t got = get_lane_i8(out_buf[tile_idx], ol);
                    if (got != y) {
                        std::cerr << "[FAIL] " << name << " p=" << p << " oc=" << c_out
                                  << " expected=" << (int)y << " got=" << (int)got << "\n";
                        return false;
                    }
                }
            }
        }
    }

    std::cout << "[PASS] " << name << " (" << ic << "->" << oc
              << ", " << h << "x" << w << ")\n";
    return true;
}

// ============================================================================
// Test 2: MODE_DECONV2X2 (Proto26.upsample: 4x 1x1 sub-pixel passes, 40x40->80x80)
// ============================================================================

static bool test_deconv2x2_layer(const char* name, uint16_t in_h, uint16_t in_w, uint16_t ic, uint16_t oc) {
    const uint32_t in_pixels   = static_cast<uint32_t>(in_h) * in_w;
    const uint32_t out_h       = static_cast<uint32_t>(in_h) * 2;
    const uint32_t out_w       = static_cast<uint32_t>(in_w) * 2;
    const uint32_t out_pixels  = out_h * out_w;
    const uint16_t ic_blks     = (ic + GEMM_IC_LANES - 1) / GEMM_IC_LANES;
    const uint16_t oc_tiles    = (oc + GEMM_OC_LANES - 1) / GEMM_OC_LANES;
    const uint32_t phase_beats = static_cast<uint32_t>(oc_tiles) * ic_blks * GEMM_BEATS_PER_BLK;

    std::vector<int8_t> in_raw(static_cast<size_t>(in_pixels) * ic);
    for (size_t i = 0; i < in_raw.size(); ++i) {
        in_raw[i] = static_cast<int8_t>(((i * 17 + 5) % 255) - 127);
    }

    std::vector<word128_t> in_buf(static_cast<size_t>(in_pixels) * ic_blks);
    for (uint32_t p = 0; p < in_pixels; ++p) {
        for (uint16_t ib = 0; ib < ic_blks; ++ib) {
            word128_t word;
            for (int il = 0; il < GEMM_IC_LANES; ++il) {
                set_lane_i8(word, il, in_raw[p * ic + ib * GEMM_IC_LANES + il]);
            }
            in_buf[p * ic_blks + ib] = word;
        }
    }

    std::vector<std::vector<int8_t>> w_phase(4, std::vector<int8_t>(static_cast<size_t>(oc) * ic));
    std::vector<word256_t> ddr;
    for (uint8_t phase = 0; phase < 4; ++phase) {
        for (size_t i = 0; i < w_phase[phase].size(); ++i) {
            w_phase[phase][i] = static_cast<int8_t>(((i * 31 + phase * 53 + 9) % 255) - 127);
        }
        pack_weights_ddr(w_phase[phase], oc, ic, ddr, phase * phase_beats);
    }

    std::vector<int32_t>  bias_folded(oc);
    std::vector<uint16_t> requant_m(oc);
    std::vector<uint8_t>  requant_shift(oc);
    for (uint16_t c = 0; c < oc; ++c) {
        bias_folded[c]   = static_cast<int32_t>(((c * 83 + 5) % 1001) - 500);
        requant_m[c]     = static_cast<uint16_t>(22000 + (c * 101) % 20000);
        requant_shift[c] = 21;
    }

    const int8_t out_zp = -5;
    std::vector<word128_t> out_buf(static_cast<size_t>(out_pixels) * oc_tiles);

    for (uint8_t phase = 0; phase < 4; ++phase) {
        Conv1x1LayerCfg cfg{};
        cfg.mode              = MODE_DECONV2X2;
        cfg.epi_mode          = EPI_LINEAR_INT8;
        cfg.in_h              = in_h;
        cfg.in_w              = in_w;
        cfg.ic                = ic;
        cfg.oc                = oc;
        cfg.weight_offset_256 = phase * phase_beats;
        cfg.param_offset      = 0;
        cfg.out_zp            = out_zp;
        cfg.use_res_add       = false;
        cfg.is_unsigned_act   = false;
        cfg.deconv_phase      = phase;

        run_gemm_test(
            in_buf, {}, {}, out_buf, ddr, bias_folded, requant_m, requant_shift,
            nullptr, nullptr, cfg
        );
    }

    for (uint32_t y = 0; y < in_h; ++y) {
        for (uint32_t x = 0; x < in_w; ++x) {
            const uint32_t in_p = y * in_w + x;
            for (uint8_t phase = 0; phase < 4; ++phase) {
                const uint32_t dy = (phase >> 1) & 1u;
                const uint32_t dx = phase & 1u;
                const uint32_t out_p = (2 * y + dy) * out_w + (2 * x + dx);

                for (uint16_t ot = 0; ot < oc_tiles; ++ot) {
                    const uint32_t tile_idx = out_p * oc_tiles + ot;
                    for (int ol = 0; ol < GEMM_OC_LANES; ++ol) {
                        const uint16_t c_out = static_cast<uint16_t>(ot * GEMM_OC_LANES + ol);
                        int32_t acc = 0;
                        for (uint16_t c_in = 0; c_in < ic; ++c_in) {
                            acc += static_cast<int32_t>(in_raw[in_p * ic + c_in])
                                 * static_cast<int32_t>(w_phase[phase][c_out * ic + c_in]);
                        }
                        const int32_t shifted = ref_requant(acc, bias_folded[c_out], requant_m[c_out], requant_shift[c_out]);
                        const int8_t ref = ref_clamp_i8(shifted + static_cast<int32_t>(out_zp));
                        const int8_t got = get_lane_i8(out_buf[tile_idx], ol);
                        if (got != ref) {
                            std::cerr << "[FAIL] " << name << " y=" << y << " x=" << x
                                      << " phase=" << (int)phase << " oc=" << c_out
                                      << " expected=" << (int)ref << " got=" << (int)got << "\n";
                            return false;
                        }
                    }
                }
            }
        }
    }

    std::cout << "[PASS] " << name << " (" << ic << "->" << oc
              << ", " << in_h << "x" << in_w << " -> " << out_h << "x" << out_w << ")\n";
    return true;
}

// ============================================================================
// Test 3: MODE_ATTN_QK (EPI_RAW_INT32) & MODE_ATTN_AV (uint8 x int8 -> int8)
// ============================================================================

static bool test_attention_layer(
    const char* name,
    Conv1x1Mode mode,
    EpilogueMode epi_mode,
    uint16_t n_tokens,
    uint16_t ic_valid,
    uint16_t ic_padded,
    uint16_t oc,
    bool is_unsigned_act
) {
    const uint16_t ic_blks  = (ic_padded + GEMM_IC_LANES - 1) / GEMM_IC_LANES;
    const uint16_t oc_tiles = (oc + GEMM_OC_LANES - 1) / GEMM_OC_LANES;

    std::vector<int32_t> lhs_vals(static_cast<size_t>(n_tokens) * ic_padded, 0);
    std::vector<word128_t> in_buf(static_cast<size_t>(n_tokens) * ic_blks);
    for (uint16_t t = 0; t < n_tokens; ++t) {
        for (uint16_t ib = 0; ib < ic_blks; ++ib) {
            word128_t word;
            for (int il = 0; il < GEMM_IC_LANES; ++il) {
                const uint16_t c = static_cast<uint16_t>(ib * GEMM_IC_LANES + il);
                if (c < ic_valid) {
                    if (is_unsigned_act) {
                        const uint8_t v = static_cast<uint8_t>((t * 37 + c * 13 + 140) & 0xFF);
                        set_lane_u8(word, il, v);
                        lhs_vals[t * ic_padded + c] = static_cast<int32_t>(v);
                    } else {
                        const int8_t v = static_cast<int8_t>(((t * 23 + c * 11) % 255) - 127);
                        set_lane_i8(word, il, v);
                        lhs_vals[t * ic_padded + c] = static_cast<int32_t>(v);
                    }
                } else {
                    set_lane_u8(word, il, 0);
                }
            }
            in_buf[t * ic_blks + ib] = word;
        }
    }

    std::vector<int8_t> rhs_vals(static_cast<size_t>(oc) * ic_padded, 0);
    std::vector<word128_t> rhs_buf(static_cast<size_t>(oc) * ic_blks);
    for (uint16_t o = 0; o < oc; ++o) {
        for (uint16_t ib = 0; ib < ic_blks; ++ib) {
            word128_t word;
            for (int il = 0; il < GEMM_IC_LANES; ++il) {
                const uint16_t c = static_cast<uint16_t>(ib * GEMM_IC_LANES + il);
                const int8_t v = (c < ic_valid)
                    ? static_cast<int8_t>(((o * 41 + c * 19 + 3) % 255) - 127)
                    : 0;
                set_lane_i8(word, il, v);
                rhs_vals[o * ic_padded + c] = v;
            }
            rhs_buf[o * ic_blks + ib] = word;
        }
    }

    std::vector<int32_t>  bias_folded(oc, 0);
    std::vector<uint16_t> requant_m(oc, 25000);
    std::vector<uint8_t>  requant_shift(oc, 22);
    for (uint16_t o = 0; o < oc; ++o) {
        bias_folded[o] = static_cast<int32_t>(((o * 47) % 501) - 250);
    }

    const int8_t out_zp = 3;
    const size_t words_per_tile = (epi_mode == EPI_RAW_INT32) ? 4 : 1;
    std::vector<word128_t> out_buf(static_cast<size_t>(n_tokens) * oc_tiles * words_per_tile);

    Conv1x1LayerCfg cfg{};
    cfg.mode            = mode;
    cfg.epi_mode        = epi_mode;
    cfg.in_h            = 1;
    cfg.in_w            = n_tokens;
    cfg.ic              = ic_padded;
    cfg.oc              = oc;
    cfg.param_offset    = 0;
    cfg.out_zp          = out_zp;
    cfg.use_res_add     = false;
    cfg.is_unsigned_act = is_unsigned_act;

    run_gemm_test(
        in_buf, {}, rhs_buf, out_buf, {}, bias_folded, requant_m, requant_shift,
        nullptr, nullptr, cfg
    );

    for (uint16_t t = 0; t < n_tokens; ++t) {
        for (uint16_t ot = 0; ot < oc_tiles; ++ot) {
            const uint32_t tile_idx = t * oc_tiles + ot;
            for (int ol = 0; ol < GEMM_OC_LANES; ++ol) {
                const uint16_t o = static_cast<uint16_t>(ot * GEMM_OC_LANES + ol);
                int32_t acc = 0;
                if (o < oc) {
                    for (uint16_t c = 0; c < ic_valid; ++c) {
                        acc += lhs_vals[t * ic_padded + c]
                             * static_cast<int32_t>(rhs_vals[o * ic_padded + c]);
                    }
                }

                if (epi_mode == EPI_RAW_INT32) {
                    const int32_t got = get_lane_i32(out_buf[tile_idx * 4 + (ol / 4)], ol % 4);
                    if (got != acc) {
                        std::cerr << "[FAIL] " << name << " token=" << t << " oc=" << o
                                  << " expected=" << acc << " got=" << got << "\n";
                        return false;
                    }
                } else {
                    const int32_t shifted = (o < oc)
                        ? ref_requant(acc, bias_folded[o], requant_m[o], requant_shift[o])
                        : 0;
                    const int8_t ref = ref_clamp_i8(shifted + static_cast<int32_t>(out_zp));
                    const int8_t got = get_lane_i8(out_buf[tile_idx], ol);
                    if (got != ref) {
                        std::cerr << "[FAIL] " << name << " token=" << t << " oc=" << o
                                  << " expected=" << (int)ref << " got=" << (int)got << "\n";
                        return false;
                    }
                }
            }
        }
    }

    std::cout << "[PASS] " << name << " ([" << n_tokens << "," << ic_valid
              << "] x [" << ic_valid << "," << oc << "])\n";
    return true;
}

int main() {
    bool ok = true;
    ok &= test_conv1x1_layer("SPPF.cv1 (Linear INT8)",          10, 10, 256, 128, EPI_LINEAR_INT8, false, -12,   0,   0);
    ok &= test_conv1x1_layer("SPPF.cv2 (SiLU + ResAdd)",        10, 10, 512, 256, EPI_SILU_INT8,   true,    0, 128,  64);
    ok &= test_conv1x1_layer("L16.C3k2.cv1 (SiLU 40x40)",       40, 40, 256,  64, EPI_SILU_INT8,   false,  -4,  32,  16);
    ok &= test_conv1x1_layer("L2.C3k2.cv2 (SiLU 80x80)",        80, 80,  48,  64, EPI_SILU_INT8,   false,   7,  16,  32);
    ok &= test_conv1x1_layer("Seg26.cv2.P3.2 (oc=4 HEAD_FX16)", 40, 40,  16,   4, EPI_HEAD_FX16,   false,   0,  64,  48);
    ok &= test_deconv2x2_layer("Proto26.upsample (Deconv 2x2)", 40, 40,  64,  64);
    ok &= test_attention_layer("L10.C2PSA Q^T@K (RAW_INT32)",   MODE_ATTN_QK, EPI_RAW_INT32,   100,  32,  32, 100, false);
    ok &= test_attention_layer("L10.C2PSA A@V (uint8 -> int8)", MODE_ATTN_AV, EPI_LINEAR_INT8, 100, 100, 112,  64, true);

    if (ok) {
        std::cout << "\nALL CONV1X1_GEMM_ENGINE TESTS PASSED (0-LSB mismatch across all modes & epilogues)!\n";
        return 0;
    }
    return 1;
}
