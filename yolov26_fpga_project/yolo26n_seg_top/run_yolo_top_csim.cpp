// Host C++ runner: loads model_export/yolo_top_bundle/*.bin + an INT8 input tensor,
// executes the full 169-op YOLO26n-seg graph through synthesizable `yolo26n_seg_top`,
// and dumps the activation arena (outputs) to disk for Python decode & PyTorch comparison.

#include "yolo26n_seg_top.h"

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

template <typename T>
static std::vector<T> read_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::cerr << "Failed to open: " << path << "\n";
        std::exit(1);
    }
    const size_t bytes = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<T> buf(bytes / sizeof(T));
    f.read(reinterpret_cast<char*>(buf.data()), bytes);
    return buf;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0] << " <bundle_dir> <input_bin> <arena_words> <out_arena_bin>\n";
        return 1;
    }
    const std::string bundle_dir = argv[1];
    const std::string input_path = argv[2];
    const size_t arena_words = std::stoull(argv[3]);
    const std::string out_path = argv[4];

    auto ops_u32       = read_bin<uint32_t>(bundle_dir + "/ops_u32.bin");
    auto weights_256   = read_bin<word256_t>(bundle_dir + "/weights_256.bin");
    auto weights_dw    = read_bin<word128_t>(bundle_dir + "/weights_dw.bin");
    auto bias_folded   = read_bin<int32_t>(bundle_dir + "/bias_folded.bin");
    auto requant_m     = read_bin<uint16_t>(bundle_dir + "/requant_m.bin");
    auto requant_shift = read_bin<uint8_t>(bundle_dir + "/requant_shift.bin");
    auto silu_luts     = read_bin<int8_t>(bundle_dir + "/silu_luts.bin");
    auto res_luts      = read_bin<int16_t>(bundle_dir + "/res_luts.bin");
    auto input_words   = read_bin<word128_t>(input_path);

    const uint32_t num_ops = static_cast<uint32_t>(ops_u32.size() / YOLO_OP_U32_WORDS);
    std::vector<word128_t> act_ddr(arena_words, make_zero_word128());
    std::copy(input_words.begin(), input_words.end(), act_ddr.begin());

    auto t0 = std::chrono::steady_clock::now();
    yolo26n_seg_top(act_ddr.data(), ops_u32.data(), weights_256.data(), weights_dw.data(),
                    bias_folded.data(), requant_m.data(), requant_shift.data(),
                    reinterpret_cast<const uint32_t*>(silu_luts.data()),
                    reinterpret_cast<const uint32_t*>(res_luts.data()), num_ops);
    auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "Executed " << num_ops << " ops on yolo26n_seg_top in " << ms << " ms (host C++)\n";

    std::ofstream out(out_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(act_ddr.data()), act_ddr.size() * sizeof(word128_t));
    return 0;
}
