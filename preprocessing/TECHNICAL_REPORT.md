# YOLO26n-seg preprocessing development report

The two new C++ kernels prepare a decoded image for the YOLO26n-seg stem. Resize puts the image on a fixed square canvas without stretching it. Normalize and quantize reorder the channels and encode the normalized numbers as signed bytes. Native tests passed for the team's **320 × 320** input and the optional **640 × 640** build. The final 128-bit resize and optimized quantizer were validated at 320 on Balboa.

## What the repository specifies

I inspected `main` at `01951b5` and `origin/shanker` at `05158fe` after fetching. The existing Python reference runs `yolo26n-seg.pt` with `imgsz=320`, `rect=False` and FP32 inference. The analysis shows that its first convolution takes `[1, 3, 320, 320]` and produces `[1, 16, 160, 160]`. Shanker's branch has SPPF and a planar FP32 1 × 1 convolution used inside SPPF. The inspected revisions contain no C++ stem, hardware preprocessing kernel, shared INT8 contract, or clock constraint. The HLS config targets `xck26-sfvc784-2LV-c` and Vivado IP. The UCI course slide identifies Vitis HLS 2023.1 on the lab servers. The new flow uses that Tcl interface and a provisional 10 ns clock. [AMD K26 device information](https://docs.amd.com/r/en-US/ds987-k26-som/Functional-Overview-and-Block-Diagram)

## Resize and letterbox

I checked the installed Ultralytics 8.4.202 `LetterBox.get_params`, `LetterBox.apply_image`, and `BasePredictor.preprocess` against the repo settings. The source bus image decodes as **810 × 1080 pixels** (width × height). Its resized content is **240 × 320** at the default input size, with 40 pixels on each side. At 640 the content is **480 × 640**, with 80 on each side.

For output side length `S`, the scale is `min(S / width, S / height)`. Both kernels round the scaled dimensions to nearest with ties to even, as Python does, and keep each dimension at least one pixel. They split the remaining padding down the middle, with any extra pixel on the right or bottom. The padding value is 114 in each channel. Metadata records the original and resized dimensions, all four pads and the nominal scale as a ratio.

Bilinear interpolation maps each output pixel's center back to the input at `(destination + 0.5) × (source_size / resized_size) − 0.5`. At the edges the coordinates are clamped. The kernel blends the four neighboring pixels by their horizontal and vertical distances, using twelve fractional bits for these weights and rounding the blended channel to a byte. OpenCV `INTER_LINEAR` has its own coefficient and rounding details, so a few of the result bytes differ by one even when the resize and padding geometry is exact.

The baseline computes coordinates and reads the neighborhood directly for each output pixel. The earlier 32-bit buffered resize precomputes horizontal coordinates and caches two adjacent rows in banks intended for dual-port BRAM. That converts scattered image reads into contiguous row loads and reuses rows when successive output lines sample them. It costs 15,360 bytes of logical row storage at the 1920-pixel width limit plus the coordinate table. For downscaling it can read columns that the output never samples. The tool still has to schedule the bank reads, and row loads can interrupt the output loop. The [earlier optimization notes](results/WIDE_RESIZE_REPORT.md) explain the switch to the 128-bit port and explicit bank reads.

## Normalize and quantize

Ultralytics reverses BGR to RGB, moves the channels to separate planes, and divides by 255 to form FP32 values in [0, 1]. A signed INT8 consumer also needs a scale `s` and zero point `z`. The affine contract used here is `q = clamp(round_even((p / 255) / s) + z, −128, 127)`. The host supplies `gain_q24 = round_even(2^24 / (255 × s))` in `[1, 2^31 − 1]`, with `z` in `[−128, 127]`. The kernel multiplies the byte by the gain, shifts by 24 and rounds using the discarded bits. The largest product is below `2^39` and is stored in a 64-bit unsigned intermediate. For this nonnegative input range, a legal zero point bounds the lower end. Upper saturation clips out-of-range values before the final cast.

Both versions use the same integer arithmetic. The baseline walks one channel plane at a time. The optimized version reads each packed pixel once and writes R, G and B in the same loop iteration. This trades potentially more multiplier and port resources for fewer input reads and a target of one **three-channel RGB pixel** per cycle. The supplied ports use memory-mapped AXI and can burst contiguous accesses. A direct AXI stream between the two kernels would need a later dataflow design.

For the bus check, I used `s = 1/255`, `z = −128` as a provisional byte-preserving test. It is exactly reversible, so it isolates resizing from quantization in the detection comparison. A calibrated scale for the real INT8 stem is still a team dependency. Q24 rounds a requested scale to the nearest supported gain. The rounded pixel value can change if that approximation crosses a half-integer threshold. Validate the chosen team parameters using the actual downstream quantizer.

## What passed on the laptop

Clang ran both kernels at both sizes with address and undefined-behavior sanitizers. The suite checks the repo image, portrait and landscape, odd padding, square and identity cases, upscaling, downscaling, single rows and columns, a one-pixel image, and the supported dimension limits. Quantization fixtures exercise every byte value in all three channels, ties to even, saturation, minimum and maximum gain, and nonzero zero points. Separate native builds ran each of the four selections used by the HLS testbench.

| Check | 320 × 320 | 640 × 640 |
| --- | ---: | ---: |
| Recorded comparisons passed | 51 / 51 | 51 / 51 |
| Resize max absolute error vs. OpenCV, all cases | 1 byte level | 1 byte level |
| Bus mean absolute resize error, per channel value | 0.08589 | 0.12121 |
| Bus channel values that differ | 26,385 / 307,200 (8.59%) | 148,937 / 1,228,800 (12.12%) |
| Resize baseline vs. optimized | Exact | Exact |
| INT8 vs. NumPy for the configured Q24 gain | Exact | Exact |
| INT8 baseline vs. optimized | Exact | Exact |

The resize tests allowed an absolute error of 1 in the resized content and required exact metadata, format and padding. The INT8 tests allowed zero error. Invalid controls were rejected in the native suite. Per-case max and mean errors, mismatch counts and percentages are in `results/correctness.csv`.

I fed the native output back into the original CPU Ultralytics predictor as dequantized FP32 NCHW and used the same postprocessing and original image. Both versions detected the same four people and one bus at each input size. At 320, the largest box-coordinate change was **0.624 px**, and the lowest paired mask IoU was **0.99729**, with 27 differing mask pixels in total across the five masks. At 640, those numbers were **0.344 px**, **0.99800**, and 135 pixels. Pairing uses prediction order and checks the class sequence. This is an interface and numerical smoke test on one image. Dataset accuracy and INT8 inference through a quantized stem have yet to be evaluated.

## Vitis HLS results

The final 320 comparison passed C simulation, synthesis and RTL co-simulation for all four designs. The earlier 640 hardware experiments used the 32-bit resize. The comparison tables, tool fixes and limitations are in [the Vitis HLS report](results/VITIS_HLS_REPORT.md). Use the commands in the [README](README.md) to reproduce the lab tests. Integrated transfers and throughput still need a KR260 run.
