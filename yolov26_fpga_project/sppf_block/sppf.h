#ifndef SPPF_H
#define SPPF_H

constexpr int channels = 128;
constexpr int height = 10;
constexpr int width = 10;
constexpr int elements = channels * height * width;

// buffers stored in channels, height, width order 
void max_pool(const float input[elements], float output[elements]);

// calls max pool three times and concatenates results together 
void sppf_pool_concat(const float input[elements], float output[4 * elements]);

// runs full sppf block 
void sppf(const float input[2*elements],
          const float weights1[channels * (2*channels)], // first 1x1 convolution 
          const float bias1[channels],
          const float weights2[(2*channels) * (4*channels)], // second 1x1 convolution 
          const float bias2[2*channels],
          float output[2*elements]);

#endif