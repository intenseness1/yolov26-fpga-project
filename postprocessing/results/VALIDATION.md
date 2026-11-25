# 320 × 320 mask post-processing results

Both baseline and optimized C++ pipelines reproduced the pinned Ultralytics binary masks exactly on **all six fixture sets**. The largest GEMM difference from PyTorch was **2.86 × 10⁻⁶** and the baseline and optimized GEMM output values were identical.

## What was tested

The real fixtures use the repo's pretrained YOLO26n-seg weights and Ultralytics 8.4.202 on the CPU. The generator captures the prototypes and coefficients from the real head, runs Ultralytics NMS, and checks that its masks and original-image boxes reproduce `predict()`. C++ reads the saved tensors and compares each stage with its Python output, followed by the assembled two-stage pipeline. The synthetic fixtures exercise strict zero thresholding, tiny positive and negative logits, exact cancellation, fractional and out-of-frame crops, and empty input.

| Fixture | Selected rows | GEMM maximum absolute error | GEMM mean absolute error | Pipeline pixel differences, either version | Minimum mask IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bus image | 5 | 1.91 × 10⁻⁶ | 2.01 × 10⁻⁷ | 0 | 1.000 |
| One real bus detection | 1 | 1.91 × 10⁻⁶ | 2.47 × 10⁻⁷ | 0 | 1.000 |
| Bus image with odd letterbox padding | 5 | 2.86 × 10⁻⁶ | 2.08 × 10⁻⁷ | 0 | 1.000 |
| Empty detections | 0 | 0 | 0 | 0 | — |
| Fractional and clipped crops | 6 | 0 | 0 | 0 | 1.000 |
| Signed thresholds | 6 | 0 | 0 | 0 | 1.000 |

**48 native comparison rows passed.** Each pipeline matched all **2,355,200** reference mask bytes in the six sets. Binary mask maximum and mean absolute errors were both zero. Two empty masks count as IoU 1. The standalone upsample test feeds both variants the Python logits, while the pipeline checks use the corresponding C++ GEMM results. FP32 GEMM passes when the absolute error is at most `2e-5 + 2e-5 × abs(reference)` per value. Both mask stages require exact pixel equality. A separate native test checks all four count guards with `-1`, `0`, `300`, and `301`, including the full `K=300` output lengths and a zero count with null pointers. Address and undefined-behavior sanitizer checks also passed. [Comparison CSV](native_validation.csv)

## What improved on the laptop

| Bus image, five detections | Baseline median | Optimized median | Native speedup |
| --- | ---: | ---: | ---: |
| Mask GEMM | 53.2 µs | 48.2 µs | 1.10× |
| Mask resize, threshold and crop | 325.7 µs | 211.1 µs | 1.54× |

These measurements are from 21 calls per version after correctness checks on an arm64 Mac with Apple Clang 21, `-O3` and FP contraction disabled. They time each C++ kernel with buffers already in memory.

- The optimized **GEMM** reads each 128-pixel prototype tile once and reuses it across detections. Four pixels accumulate in parallel, keeping the same channel order per pixel. The main FP32 arrays hold about 54 KiB of logical data at the 300-detection capacity, before HLS maps them to device memory.
- The optimized **resize and crop** precomputes horizontal taps, uses two 80-float row buffers, and applies interpolation, thresholding, and crop during the byte output pass. The row buffers avoid reloading up to four input pixels for each output pixel. A full output mask is 102,400 bytes, so include DDR transfers when assessing the benefit of moving this stage onto the FPGA.

## Vitis results and integration

A separate Linux native run reproduced the software correctness results above. Balboa's Vitis HLS 2026.1 later completed C simulation, synthesis, and XSim RTL co-simulation for all four post-processing tops at 10 ns. [Hardware validation report](vitis2026.1/final/REPORT.md)

For integration, use `count × 6400` FP32 values for the intermediate logits and `count × 102400` output bytes. The selection step keeps the boxes and coefficients paired. The first physical test will use saved head outputs, the implemented Vivado image and the ARM driver's shared DDR buffer. [KR260 integration](../INTEGRATION.md)
