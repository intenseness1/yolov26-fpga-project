# YOLO26n-seg post-processing

These two kernels build instance masks at the team's **320 × 320** model input size. The Python fixture generator runs the existing pretrained checkpoint with **Ultralytics 8.4.202** and uses its CPU confidence filtering and class-aware NMS. Both kernels use FP32. The existing preprocessing INT8 settings apply to the model's input.

| Kernel | Input | Output |
| --- | --- | --- |
| `mask_proto_gemm` | FP32 shared prototypes `[32,80,80]`, FP32 coefficients `[K,32]` | FP32 mask logits `[K,80,80]` |
| `mask_upsample_bin` | FP32 logits `[K,80,80]`, FP32 canvas boxes `[K,4]` in `x1,y1,x2,y2` order | Unsigned byte masks `[K,320,320]`, values 0 and 1 |

Each has a baseline and an `_optimized` function with the same signature in [postprocessing.h](postprocessing.h). Buffers are contiguous, row-major and non-overlapping. Valid counts are `0 ≤ K ≤ 300`. Both kernels return `0` on success and `-1` for an invalid count. A zero count accesses no buffer.

## How it fits into the model

1. In the default team reference, the head gives the host one `[1,116,2100]` prediction tensor and one `[1,32,80,80]` prototype tensor. Use the pinned Python NMS path to select detections. Each selected row has 4 canvas box coordinates, a score, a class, and 32 coefficients. Keep their order when copying coefficients and boxes into contiguous kernel inputs.
2. Run the GEMM on those coefficients. For each kept detection, multiply each prototype by its corresponding coefficient and sum across all 32 channels.
3. Feed the logits and the still-unscaled boxes into the upsample kernel. It uses bilinear sampling with `align_corners=False` and clamps to the edge of the source. It emits 1 if the interpolated logit is strictly positive **and** the pixel is inside the half-open box `x1 ≤ x < x2`, `y1 ≤ y < y2`. The source logits stay intact during interpolation. This matches the pinned reference's resize, threshold, then crop result.
4. On the host, remove any all-zero masks together with their corresponding detection rows. Keep the default masks on the 320 × 320 canvas. To restore box coordinates, subtract the actual left/top letterbox padding, divide x and y by their effective resize gains (`resized_width / source_width` and `resized_height / source_height`), and clip to the original image. Those dimensions and pads already come from preprocessing. The optional original-size `retina_masks=True` mode has a separate Python reference and is outside this kernel interface.

The current handoff uses CPU selection and FP32 head outputs. The reference applies the binary mask cutoff directly as `logit > 0`, so binary mask generation needs no sigmoid stage. [Pinned Ultralytics mask code](https://github.com/ultralytics/ultralytics/blob/v8.4.202/ultralytics/utils/ops.py#L505-L556) · [Pinned segmentation predictor](https://github.com/ultralytics/ultralytics/blob/v8.4.202/ultralytics/models/yolo/segment/predict.py#L85-L114)

## Run on a laptop

From the repository root, use a little-endian host, a C++14 compiler, and a Python version with wheels for the pinned dependencies. The project was tested with Python 3.13.

```sh
python3.13 -m venv postprocessing/.venv
source postprocessing/.venv/bin/activate
python -m pip install -r postprocessing/requirements.txt
bash postprocessing/run_native.sh
```

The runner creates vectors under `postprocessing/build/vectors/` when there is no fixture manifest. It compiles both pairs of kernels and writes the comparison CSV under `postprocessing/build/`. Set `POSTPROCESS_BENCHMARK=1` for warmed median bus-image timings. Set `CXX` or `PYTHON` to change the compiler or interpreter.

For another image or checkpoint path, generate a new fixture directory and run the same testbench against it:

```sh
python postprocessing/generate_vectors.py postprocessing/build/custom --image /path/to/image.jpg
POSTPROCESS_VECTORS_DIR=postprocessing/build/custom bash postprocessing/run_native.sh
```

The generator finds the repository checkpoint by default. It saves little-endian tensors, a fixture manifest, and metadata including the checkpoint hash. For real cases it independently compares selected, rescaled boxes and the final masks with `predict()` before writing the fixtures. The initial fixture selection occurs before the predictor's empty-mask filter so the kernels retain one output per selected row, including empty crops.

## Integration

The [KR260 integration guide](INTEGRATION.md) covers the verified host tensor handoff, Vivado scripts, Linux ARM driver and board smoke test. Vivado built the baseline GEMM and optimized upsample design and met the 10 ns constraint. The physical board test is pending. [KR260 verification report](results/integration/KR260_SMOKE.md) · [Presentation notes](results/PRESENTATION_HANDOFF.md)

## Run Vitis HLS

All four tops passed C simulation, synthesis, and RTL co-simulation with Vitis HLS **2026.1** using part `xck26-sfvc784-2LV-c` and a **10 ns** target. Generate the vectors with the native runner above or copy them to the lab server. From the repository root on Balboa, use tcsh and run the following.

```tcsh
source /ecelib/eceware/xilinx_2026.1/2026.1/Vivado/settings64.csh
env HLS_STAGE=csim vitis-run --mode hls --tcl postprocessing/run_hls.tcl
env HLS_STAGE=cosim HLS_CASE=bus_one vitis-run --mode hls --tcl postprocessing/run_hls.tcl
```

The first run checks all generated fixtures. The second runs C simulation, synthesis, and XSim for all four tops using the one-detection bus fixture from the hardware comparison. The testbench runs a selected case twice to measure the RTL transaction interval. Set `HLS_STAGE=synth` to stop after synthesis, `HLS_TOP` to select one top, `HLS_VECTORS` to use a different fixture directory, or `HLS_BUILD_DIR` to preserve results in a separate scratch directory. The script resets the selected generated project directories on each run.

The script configures AXI4 memory ports for the three buffers and AXI4-Lite control for the addresses, count, and return value. The simulation depth is derived from the selected fixtures and the testbench pads its buffers to that depth. On hardware, allocate buffers for the count actually passed to the kernel. Use separate address ranges and verify DDR port mapping and alignment when connecting the generated IP to the KR260.

## Performance

| Kernel and fixture | Baseline | Optimized | Speedup |
| --- | ---: | ---: | ---: |
| Mask GEMM, one bus detection | 2.732 ms | 2.715 ms | 1.006× |
| Mask GEMM, five bus detections | 13.655 ms | 5.160 ms | 2.646× |
| Mask upsample, one bus detection | 4.980 ms | 1.170 ms | 4.256× |

These latencies come from XSim cycles at the 10 ns target. Physical KR260 testing is pending. Preprocessing was validated separately with Vitis HLS 2023.1. [HLS comparison](results/vitis2026.1/final/REPORT.md) · [GEMM results at larger detection counts](results/GEMM_ANALYSIS.md) · [Native validation](results/VALIDATION.md)
