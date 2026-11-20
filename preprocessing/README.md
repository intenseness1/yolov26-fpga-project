# YOLO26n-seg preprocessing

The default output is **320 × 320**, matching the team's Python reference. On the bus fixture, the final resize and quantization kernels took a combined **3.773 ms** versus **8.708 ms** for the baselines, or **2.31× faster**. The total adds the two kernel latencies from independent RTL co-simulations at 100 MHz. The board run still needs to measure integrated latency and data transfers. See the [final comparison and correctness report](results/VITIS_HLS_REPORT.md).

## Connect the kernels

```text
Decoded BGR image → letterbox_resize_wide → packed BGR 320 × 320
                  → norm_quant_stream_optimized → signed INT8 RGB CHW [3, 320, 320]
```

| Stage | Baseline | Final | Buffers |
| --- | --- | --- | --- |
| Resize and letterbox | `letterbox_resize` | `letterbox_resize_wide` | Input is a decoded BGR image with tightly packed rows and width and height from 1 to 1920. Output is a square BGR image plus ten signed 32-bit metadata values. |
| Normalize and quantize | `norm_quant_stream` | `norm_quant_stream_optimized` | Input is the packed BGR resize output. Output is three signed `int8_t` planes of `model_size²` values each. |

- **128-bit AXI input.** Align the input buffer start to **16 bytes**. Pack each pixel as a little-endian 32-bit word with B in bits 7:0, G in 15:8, R in 23:16 and zero in the high byte. Four consecutive pixels form one 128-bit word, with the first pixel in the low 32 bits. Keep source rows tight, even when a row begins in the middle of a word. Round total allocation up to a multiple of four pixels and zero the unused lanes at the end of the frame. The resize output uses ordinary 32-bit packed BGR words.
- **Planar RGB CHW.** At 320, let `plane = 320 × 320`. Bind the quantizer's R, G and B output pointers to offsets `0`, `plane`, and `2 × plane` in a contiguous buffer of signed bytes. Each plane is row-major. Use disjoint input and output regions. The supplied HLS flow uses AXI4 memory-mapped buffer ports and AXI4-Lite control.
- **Configurable INT8 quantization.** For a byte `p`, the target affine formula is `q = clamp(round_even((p / 255) / scale) + zero_point, -128, 127)`. The host encodes `gain_q24 = round_even(2^24 / (255 × scale))` in the range `[1, 2^31 - 1]`. Pass this gain and a zero point in `[-128, 127]` to the kernel. The kernel applies the rounded gain, so values close to a rounding boundary can differ from a floating-point calculation using the exact scale.
- **Provisional test settings.** The bus fixture uses `scale = 1/255`, `zero_point = -128` and `gain_q24 = 16777216`, which preserves all 256 byte levels. The current FP32 stem can consume the result after dequantizing as `(q + 128) / 255`. The INT8 stem needs an agreed activation scale, zero point, weight quantization, accumulator precision and requantization rule.

The resize returns `[source_width, source_height, resized_width, resized_height, pad_left, pad_top, pad_right, pad_bottom, scale_numerator, scale_denominator]`. To restore box coordinates, subtract left/top padding, divide by the nominal scale and clip to the original image. For a mask at model-input resolution, crop away the four pads and resize to the original dimensions. Kernels return 0 on success and -1 for invalid dimension or quantization controls.

The 128-bit resize build targets 320. Native C++ also supports 640 through `YOLO_INPUT_SIZE=640`. The earlier 32-bit buffered resize remains available as `letterbox_resize_optimized`.

## Run on a laptop

On a little-endian host, use a C++14 compiler and Python 3.13, the version used for the validation. The Python requirements reuse the team's Ultralytics, PyTorch and Torchvision pins and record the NumPy and OpenCV versions used for the fixtures. Vitis supplies `ap_int.h` for the 128-bit HLS build. The native build uses a portable four-lane word.

```sh
python3.13 -m venv preprocessing/.venv
source preprocessing/.venv/bin/activate
python -m pip install -r preprocessing/requirements.txt
bash preprocessing/run_native.sh
```

The runner generates fixtures in a scratch directory, runs the original comparison and the final wide-resize checks, and runs a one-image PyTorch comparison using the 32-bit buffered output. The wide native output is separately checked against that buffered output byte for byte. The runner prints the path to its CSVs and JSON. Set `PYTHON` or `CXX` to select the interpreter or compiler. The generator and model check reuse the bus image and checkpoint in `yolov26_fpga_project/reference/`.

## Run Vitis HLS on a lab machine

Use Vitis HLS **2023.1** with part `xck26-sfvc784-2LV-c` and the **10 ns** target clock. From the checkout root, generate or copy the binary fixtures into `preprocessing/build/vectors_320/`. The directory must be new when generating it.

```sh
python preprocessing/generate_vectors.py preprocessing/build/vectors_320 --quick
```

On UCI's lab server, load the following in a csh/tcsh session:

```csh
source /ecelib/eceware/xilinx_2023.1/Vitis/2023.1/settings64.csh
```

The [final report](results/VITIS_HLS_REPORT.md#reproduce-the-comparison) lists the four commands for the baseline and final designs. Each `HLS_STAGE=cosim` run includes C simulation and synthesis. Select `HLS_STAGE=csim` or `HLS_STAGE=synth` to stop earlier. The quantization and baseline projects write under `preprocessing/build/hls/320px_10ns/`. The wide resize writes under `preprocessing/build/wide_320_cosim/solution/` for the co-simulation flow. HLS writes synthesis reports under `syn/report/` and RTL results under `sim/report/`. Use matching inputs, clock, part and tool version for comparisons. [AMD Vitis HLS Tcl flow](https://docs.amd.com/r/2023.1-English/ug1399-vitis-hls/Running-Vitis-HLS-from-the-Command-Line)

## Evidence and remaining integration

- [Final measurements](results/VITIS_HLS_REPORT.md) and [selected Vitis reports](results/hls320/README.md) cover the four 320 designs.
- [Numerical design and native validation](TECHNICAL_REPORT.md) describes the letterbox geometry, rounding and provisional quantization. [Earlier resize optimization notes](results/WIDE_RESIZE_REPORT.md) explain why the 128-bit design uses explicit bank reads.
- On the KR260, configure and check the 128-bit memory interface, buffer alignment, register setup, timing closure and integrated resource use. Validate the handoff into the quantized stem once its scale and layout are fixed. Measure end-to-end latency and real memory traffic. Compare boxes and masks after post-processing with the software reference.
