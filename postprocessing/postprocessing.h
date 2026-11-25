#ifndef YOLO26_POSTPROCESSING_H
#define YOLO26_POSTPROCESSING_H

namespace postprocessing {

constexpr int kPrototypeSize = 80;
constexpr int kCanvasSize = 320;
constexpr int kMaskChannels = 32;
constexpr int kPrototypePixels = kPrototypeSize * kPrototypeSize;
constexpr int kCanvasPixels = kCanvasSize * kCanvasSize;
constexpr int kMaxDetections = 300;

}  // namespace postprocessing

// All buffers are contiguous and non-overlapping. A count of zero uses no
// buffers; counts outside [0, 300] return -1 before accessing memory.
// Prototypes [32,80,80], coefficients [count,32], logits [count,80,80], FP32.
extern "C" int mask_proto_gemm(const float* prototypes, const float* coefficients,
                               float* logits, int count);
extern "C" int mask_proto_gemm_optimized(const float* prototypes, const float* coefficients,
                                         float* logits, int count);

// Logits [count,80,80] and canvas xyxy boxes [count,4] are FP32.
// Masks [count,320,320] are row-major unsigned bytes with values 0 and 1.
extern "C" int mask_upsample_bin(const float* logits, const float* boxes_xyxy,
                                 unsigned char* masks, int count);
extern "C" int mask_upsample_bin_optimized(const float* logits, const float* boxes_xyxy,
                                           unsigned char* masks, int count);

#endif
