#include "sppf.h"
#include "../conv/conv1x1.h"

void max_pool(const float input[elements], float output[elements]) {
    // fill each output element with max in 5x5 window
    for(int ch = 0; ch < channels; ++ch) {
        for(int h = 0; h < height; ++h) {
            for(int w = 0; w < width; ++w) {
                const int ind1 = ch*height*width + h*width + w;
                float max = input[ind1];
                for(int r = h-2; r < h+3; ++r) {
                    for(int c = w-2; c < w+3; ++c) {
                        if(0 <= r && r < height && 0 <= c && c < width) {
                            int ind2 = ch*height*width + r*width + c;
                            if(input[ind2] > max) {
                                max = input[ind2];
                            } 
                        }
                    }
                }
                output[ind1] = max;
            }
        }
    }
}

void sppf_pool_concat(const float input[elements], float output[4*elements]) {
    // calls max pool three times and concatenates results together 
    for(int i = 0; i < elements; ++i) {
        output[i] = input[i];
    }
    max_pool(input, output+elements);
    max_pool(output+elements, output+2*elements);
    max_pool(output+2*elements, output+3*elements);
}

void sppf(const float input[2*elements],
          const float weights1[channels * (2*channels)],
          const float bias1[channels],
          const float weights2[(2*channels) * (4*channels)],
          const float bias2[2*channels],
          float output[2*elements]) {
    // full sppf block
    float projected[elements];
    float concat[4*elements];

    conv1x1<2*channels, channels, height, width>(input, weights1, bias1, projected);
    sppf_pool_concat(projected, concat);
    conv1x1<4*channels, 2*channels, height, width, true>(concat, weights2, bias2, output);

    // residual connection
    for(int i = 0; i < 2*elements; ++i) {
        output[i] += input[i];
    }
}
