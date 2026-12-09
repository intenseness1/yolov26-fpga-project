#ifndef C3K2_DUMP_IO_H
#define C3K2_DUMP_IO_H
// Reading an export_layers.py dump (float32 .bin files) into C3k2Layer<...>::FWeights.
#include <cstdio>
#include <string>
#include "c3k2_layer.h"
 
inline bool read_f32(const std::string &path, float *dst, size_t count) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) { std::printf("    cannot open %s\n", path.c_str()); return false; }
    std::fseek(f, 0, SEEK_END);
    const long bytes = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (static_cast<size_t>(bytes) != count * sizeof(float)) {
        std::printf("    %s: %ld bytes, expected %zu -> layer parameters in the table above do not "
                    "match the dump\n", path.c_str(), bytes, count * sizeof(float));
        std::fclose(f);
        return false;
    }
    const size_t got = std::fread(dst, sizeof(float), count, f);
    std::fclose(f);
    return got == count;
}
 
template<class L>
inline bool load_weights(const std::string &d, typename L::FWeights &W) {
    constexpr int CH = L::CH, HC = L::HC, C1 = L::C1, C2 = L::C2, CAT = L::CAT;
    bool ok = read_f32(d + "/cv1_w.bin", &W.cv1_w[0][0], 2 * CH * C1) &&
              read_f32(d + "/cv1_b.bin", W.cv1_b, 2 * CH) &&
              read_f32(d + "/cv2_w.bin", &W.cv2_w[0][0], C2 * CAT) &&
              read_f32(d + "/cv2_b.bin", W.cv2_b, C2);
    for (int n = 0; ok && n < L::N; ++n) {
        if (L::INNER == 0 || L::INNER == 2) {
            const std::string p = d + "/bn" + std::to_string(n);
            ok = read_f32(p + "_c1_w.bin", &W.bottleneck_cv1_w[n][0][0][0][0], HC * CH * 9) &&
                 read_f32(p + "_c1_b.bin", W.bottleneck_cv1_b[n], HC) &&
                 read_f32(p + "_c2_w.bin", &W.bottleneck_cv2_w[n][0][0][0][0], CH * HC * 9) &&
                 read_f32(p + "_c2_b.bin", W.bottleneck_cv2_b[n], CH);
        }
        if (ok && L::INNER == 2) {   // PSABlock: qkv, depthwise pe, proj, ffn
            const std::string p = d + "/a" + std::to_string(n);
            constexpr int HQKV = L::HQKV;
            ok = read_f32(p + "_qkv_w.bin", &W.at_qkv_w[n][0][0], HQKV * CH) &&
                 read_f32(p + "_qkv_b.bin", W.at_qkv_b[n], HQKV) &&
                 read_f32(p + "_pe_w.bin", &W.at_pe_w[n][0][0], CH * 9) &&
                 read_f32(p + "_pe_b.bin", W.at_pe_b[n], CH) &&
                 read_f32(p + "_proj_w.bin", &W.at_proj_w[n][0][0], CH * CH) &&
                 read_f32(p + "_proj_b.bin", W.at_proj_b[n], CH) &&
                 read_f32(p + "_ffn1_w.bin", &W.at_ffn1_w[n][0][0], 2 * CH * CH) &&
                 read_f32(p + "_ffn1_b.bin", W.at_ffn1_b[n], 2 * CH) &&
                 read_f32(p + "_ffn2_w.bin", &W.at_ffn2_w[n][0][0], CH * 2 * CH) &&
                 read_f32(p + "_ffn2_b.bin", W.at_ffn2_b[n], CH);
        }
        if (ok && L::INNER == 1) {
            const std::string p = d + "/k" + std::to_string(n);
            ok = read_f32(p + "_cv1_w.bin", &W.k_cv1_w[n][0][0], HC * CH) &&
                 read_f32(p + "_cv1_b.bin", W.k_cv1_b[n], HC) &&
                 read_f32(p + "_cv2_w.bin", &W.k_cv2_w[n][0][0], HC * CH) &&
                 read_f32(p + "_cv2_b.bin", W.k_cv2_b[n], HC) &&
                 read_f32(p + "_cv3_w.bin", &W.k_cv3_w[n][0][0], CH * CH) &&
                 read_f32(p + "_cv3_b.bin", W.k_cv3_b[n], CH);
            for (int j = 0; ok && j < 2; ++j) {
                const std::string m = p + "_m" + std::to_string(j);
                ok = read_f32(m + "_c1_w.bin", &W.km_c1_w[n][j][0][0][0][0], HC * HC * 9) &&
                     read_f32(m + "_c1_b.bin", W.km_c1_b[n][j], HC) &&
                     read_f32(m + "_c2_w.bin", &W.km_c2_w[n][j][0][0][0][0], HC * HC * 9) &&
                     read_f32(m + "_c2_b.bin", W.km_c2_b[n][j], HC);
            }
        }
    }
    return ok;
}
 
 
#endif
 