#include "sppf.h"
#include <cmath>
#include <iostream>

int main() {
    float input[elements];
    float output[elements];

    for (int i = 0; i < elements; ++i) {
        input[i] = -5.0;
    }
    input[0] = 7.0;

    max_pool(input, output);

    for(int ch = 0; ch < channels; ++ch) {
        for(int h = 0; h < height; ++h) {
            for(int w = 0; w < width; ++w) {
                const int index = (ch * height + h) * width + w;
                const float expected = (ch == 0 && h <= 2 && w <= 2) ? 7.0 : -5.0;

                if (output[index] != expected) {
                    std::cerr << "Mismatch at (" << ch << ", " << h << ", " << w << "): expected " << expected << ", got " << output[index] << '\n';
                    return 1;
                }
            }
        }
    }
    std::cout << "Max pool test passed\n";

    float concat[4*elements];
    sppf_pool_concat(input, concat);

    for(int part = 0; part < 4; ++part) {
        for(int ch = 0; ch < channels; ++ch) {
            for(int h = 0; h < height; ++h) {
                for(int w = 0; w < width; ++w) {
                    const int ind = part*elements + ch*height*width + h*width + w;
                    const float expected = (ch == 0 && h <= 2*part && w <= 2*part) ? 7.0 : -5.0;

                    if (concat[ind] != expected) {
                        std::cerr << "Mismatch in array " << part << " at (" << ch << ", " << h << ", " << w << "): expected " << expected << ", got " << concat[ind] << '\n';
                        return 1;
                    }
                }
            }
        }
    }
    std::cout << "SPPF pool and concat test passed\n";

    constexpr int spatial_size = height*width;
    static float sppf_input[2*elements] = {};
    static float sppf_output[2*elements] = {};
    static float weights1[channels * (2*channels)] = {};
    static float bias1[channels] = {};
    static float weights2[(2*channels) * (4*channels)] = {};
    static float bias2[2*channels] = {};

    for(int i = 0; i < spatial_size; ++i) {
        sppf_input[i] = -1.0;
        sppf_input[spatial_size + i] = -3.0;
    }
    sppf_input[0] = 1.0;

    // First projection maps channel 0 to channel 0 and subtracts 1.
    weights1[0] = 1.0;
    bias1[0] = -1.0;

    // Second projection sends channel 0 of the third pool to output channel 1.
    weights2[4*channels + 3*channels] = 1.0;
    bias2[1] = 2.0;

    sppf(sppf_input, weights1, bias1, weights2, bias2, sppf_output);

    for(int ch = 0; ch < 2*channels; ++ch) {
        for(int h = 0; h < height; ++h) {
            for(int w = 0; w < width; ++w) {
                const int index = (ch * height + h) * width + w;
                // The third pool's corner response covers a 7x7 region.
                // Inside it the second projection gives 2, and SiLU(2) is about 1.76159416.
                const float expected = sppf_input[index] + ((ch == 1 && h <= 6 && w <= 6) ? 1.76159416 : 0.0);

                if (!(std::abs(sppf_output[index] - expected) <= 0.000001)) {
                    std::cerr << "Full SPPF mismatch at (" << ch << ", " << h << ", " << w << "): expected " << expected << ", got " << sppf_output[index] << '\n';
                    return 1;
                }
            }
        }
    }
    std::cout << "Full SPPF test passed\n";

    return 0;
}
