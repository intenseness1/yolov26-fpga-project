// Testbench for the runtime-configurable kernel c3k2().
//
// For each layer of the table:
//   1) quantize it with the templated model (same flow as multi/c3k2_model_tb.cpp)
//   2) run the templated int8 model C3k2Layer<...>::run()           -> reference output
//   3) append the layer to ONE shared parameter image, build its descriptor,
//      and run the SAME compiled kernel c3k2(desc, ...)           -> runtime output
//   4) compare the two bit for bit, and report SQNR / cosine against Ultralytics
//
//   c3k2_tb <dump_root> [layer ...]
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
 
#include "c3k2_dump_io.h"   // ../multi
#include "c3k2_image.h"
 
static C3k2Image g_image;     // every layer's parameters, in one set of arrays
 
struct Result {
    bool ran = false;
    long mismatches = 0;
    double sqnr = 0, cosine = 0;
    uint32_t act_words = 0;
};
 
template<class L>
static Result run_layer(const std::string &dir) {
    constexpr int H = L::H, W = L::W, C1 = L::C1, C2 = L::C2;
    typedef float (*InF)[W][C1];
    typedef float (*OutF)[W][C2];
    typedef act_t (*InQ)[W][C1];
    typedef act_t (*OutQ)[W][C2];
    Result r;
 
    std::vector<float> xf(size_t(H) * W * C1), ref(size_t(H) * W * C2), yf(ref.size());
    std::vector<act_t> xq(xf.size()), yref(ref.size()), yout(ref.size());
    std::vector<typename L::FWeights> fw(1);
    std::vector<typename L::QWeights> qw(1);
    std::vector<typename L::CalibStats> st(1);
    std::memset(&st[0], 0, sizeof(st[0]));
 
    if (!load_weights<L>(dir, fw[0])) return r;
    int K = 0;
    for (;; ++K) {
        FILE *f = std::fopen((dir + "/in_" + std::to_string(K) + ".bin").c_str(), "rb");
        if (!f) break;
        std::fclose(f);
    }
    if (K < 1) { std::printf("    no in_0.bin in %s\n", dir.c_str()); return r; }
    // one image: calibrate and test on the same image (bring-up); two or more: last one is held out
    const int Kcal = K >= 2 ? K - 1 : 1;
    if (K == 1) std::printf("    (one image: calibration and test use the same image)\n    ");
 
    for (int k = 0; k < Kcal; ++k) {
        if (!read_f32(dir + "/in_" + std::to_string(k) + ".bin", xf.data(), xf.size())) return r;
        L::float_run(reinterpret_cast<InF>(xf.data()), reinterpret_cast<OutF>(yf.data()), fw[0], &st[0]);
    }
    const typename L::Scales sc = L::quantize(fw[0], st[0], qw[0]);
 
    const std::string last = std::to_string(K - 1);
    if (!read_f32(dir + "/in_" + last + ".bin", xf.data(), xf.size()) ||
        !read_f32(dir + "/out_" + last + ".bin", ref.data(), ref.size())) return r;
    for (size_t i = 0; i < xf.size(); ++i)
        xq[i] = static_cast<act_t>(std::max(-127L, std::min(127L, std::lround(xf[i] / sc.x))));
 
    // reference: the templated int8 model
    L::run(reinterpret_cast<InQ>(xq.data()), reinterpret_cast<OutQ>(yref.data()), qw[0]);
 
    // runtime kernel: descriptor + shared image + DDR activation pool
    uint32_t cursor = 0;
    const C3k2Desc d = add_layer<L>(g_image, qw[0], cursor);
    std::vector<word128_t> act(cursor);
    r.act_words = cursor;
    const uint32_t w_in = C1 / 16;
    for (uint32_t p = 0; p < uint32_t(H) * W; ++p)
        for (uint32_t b = 0; b < w_in; ++b) {
            word128_t wd = make_zero_word128();
            for (int l = 0; l < 16; ++l) set_lane_i8(wd, l, xq[p * C1 + b * 16 + l]);
            act[d.in_off + p * w_in + b] = wd;
        }
 
    c3k2(d, act.data(), g_image.w1.data(), g_image.w3.data(), g_image.w3p.data(), g_image.bias.data(),
            g_image.req_m.data(), g_image.req_shift.data(), g_image.luts.data(), g_image.recs.data());
 
    const uint32_t w_out = C2 / 16;
    for (uint32_t p = 0; p < uint32_t(H) * W; ++p)
        for (uint32_t b = 0; b < w_out; ++b) {
            const word128_t wd = act[d.out_off + p * w_out + b];
            for (int l = 0; l < 16; ++l) yout[p * C2 + b * 16 + l] = get_lane_i8(wd, l);
        }
 
    double sig = 0, err = 0, dot = 0, tt = 0;
    for (size_t i = 0; i < yout.size(); ++i) {
        r.mismatches += (yout[i] != yref[i]);
        const double v = double(yout[i]) * sc.o, e = v - ref[i];
        sig += double(ref[i]) * ref[i]; err += e * e; dot += double(ref[i]) * v; tt += v * v;
    }
    r.sqnr = 10.0 * std::log10(sig / std::max(err, 1e-30));
    r.cosine = dot / std::max(std::sqrt(sig * tt), 1e-30);
    r.ran = true;
    return r;
}
 
using L2  = C3k2Layer<80, 80,  32,  16,  64, 1, 0>;
using L4  = C3k2Layer<40, 40,  64,  32, 128, 1, 0>;
using L6  = C3k2Layer<20, 20, 128,  64, 128, 1, 1>;
using L8  = C3k2Layer<10, 10, 256, 128, 256, 1, 1>;
using L13 = C3k2Layer<20, 20, 384,  64, 128, 1, 1>;
using L16 = C3k2Layer<40, 40, 256,  32,  64, 1, 1>;
using L19 = C3k2Layer<20, 20, 192,  64, 128, 1, 1>;
using L22 = C3k2Layer<10, 10, 384, 128, 256, 1, 2>;
 
int main(int argc, char **argv) {
    const std::string root = argc > 1 ? argv[1] : "dump";
    std::vector<int> only;
    for (int i = 2; i < argc; ++i) only.push_back(std::atoi(argv[i]));
 
    struct Entry { int layer; const char *desc; Result (*fn)(const std::string &); };
    const Entry table[] = {
        {2, "Bottleneck", run_layer<L2>}, {4, "Bottleneck", run_layer<L4>},
        {6, "C3k", run_layer<L6>},        {8, "C3k", run_layer<L8>},
        {13, "C3k", run_layer<L13>},      {16, "C3k", run_layer<L16>},
        {19, "C3k", run_layer<L19>},
        {22, "Attention", run_layer<L22>},
    };
 
    std::printf("one kernel c3k2(), one shared parameter image, layer chosen by descriptor\n\n");
    std::printf("%-6s %-11s %-12s %-10s %-8s %s\n", "layer", "inner", "act pool", "SQNR dB", "cosine",
                "runtime kernel vs templated model");
    int ran = 0, bad = 0;
    for (const Entry &e : table) {
        if (!only.empty() && std::find(only.begin(), only.end(), e.layer) == only.end()) continue;
        std::printf("L%-5d %-11s ", e.layer, e.desc);
        std::fflush(stdout);
        const Result r = e.fn(root + "/l" + std::to_string(e.layer));
        if (!r.ran) { std::printf("SKIPPED (no usable dump)\n"); continue; }
        ++ran;
        std::printf("%-12u %-10.1f %-8.4f %ld mismatches   %s\n", r.act_words, r.sqnr, r.cosine,
                    r.mismatches, r.mismatches == 0 ? "BIT-EXACT" : "FAIL");
        if (r.mismatches) ++bad;
    }
    std::printf("\nshared image: %zu 1x1 weight words, %zu 3x3 weights, %zu params, %zu LUT entries, "
                "%zu conv records\n", g_image.w1.size(), g_image.w3.size(), g_image.bias.size(),
                g_image.luts.size(), g_image.recs.size());
    std::printf("%d layer(s) run, %d not bit-exact\n", ran, bad);
    return (ran > 0 && bad == 0) ? 0 : 1;
}
 