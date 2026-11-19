// Run Shanker's existing 320x320 SPPF pooling functions on captured activations.
#include "sppf.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <vector>

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(channels == 128 && height == 10 && width == 10);

bool write_output(const char* path, const std::vector<float>& buffer) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(buffer.data()), buffer.size() * sizeof(float));
    file.close();
    return file.good();
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: sppf_reference_driver INPUT MAX_POOL_OUTPUT CONCAT_OUTPUT\n";
        return 2;
    }
    const unsigned endian_check = 1;
    if (*reinterpret_cast<const unsigned char*>(&endian_check) != 1) {
        std::cerr << "This driver expects a little-endian machine.\n";
        return 2;
    }
    std::vector<float> input(elements);
    std::ifstream file(argv[1], std::ios::binary);
    if (!file.read(reinterpret_cast<char*>(input.data()), input.size() * sizeof(float)) ||
        file.peek() != std::char_traits<char>::eof()) {
        std::cerr << "Expected exactly 128 x 10 x 10 FP32 values.\n";
        return 2;
    }

    std::vector<float> max_output(elements);
    std::vector<float> concat_output(4 * elements);
    max_pool(input.data(), max_output.data());
    sppf_pool_concat(input.data(), concat_output.data());
    if (!write_output(argv[2], max_output) || !write_output(argv[3], concat_output)) {
        std::cerr << "Could not write the output tensors.\n";
        return 2;
    }
}
