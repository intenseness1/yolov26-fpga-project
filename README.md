# YOLO26n-seg on the AMD Kria KR260

This project runs 320×320 YOLO26n-seg instance segmentation on the KR260. The Cortex-A53 handles image letterboxing and detection decoding. The FPGA handles input quantization, the 224-op network schedule, mask GEMM, and mask upsampling.

- [Demo video](kr260_deploy/results/side_by_side_cpu_vs_fpga.mp4) and [segmentation example](kr260_deploy/results/bus_fpga.jpg)

## Experimental results

| Workload | Result | Data |
| --- | --- | --- |
| Cortex-A53 FP32, 100 video frames | 1,015.73 ms median, 0.97 FPS wall-clock throughput | [CPU baseline](reference/kr260_baseline/cpu_baseline_stats.json) |
| KR260, 100 sequential runs on `bus.jpg` | 86.40 ms median, 86.74 ms p95, 11.57 FPS | [Sequential benchmark](kr260_deploy/results/fpga_stats.json) |
| KR260, 100 pipelined runs on `bus.jpg` | 20.60 FPS wall-clock throughput, 48.55 ms of batch time per frame | [Pipelined benchmark](kr260_deploy/results/fpga_stats_pipelined.json) |
| KR260, 128 calibration images, sequential | 77.00 ms median, 75.21 ms mean, 13.30 FPS from the mean | [Dataset benchmark](kr260_deploy/results/fpga_dataset_stats.json) |
| KR260, 100-frame video | 68.81 ms median per frame, 11.88 FPS including demo overhead | [Video benchmark](kr260_deploy/results/fpga_100frames_stats.json) |

The 20.92× figure divides the CPU median for the video workload by the batch time per frame from the pipelined single-image workload. Report both workloads when citing it. In the sequential single-image run, median time was 4.84 ms for letterboxing, 6.74 ms for input quantization and host overhead, 42.19 ms for the network and host overhead, 19.23 ms for detection decoding, and 13.38 ms for mask processing and host overhead.

The top-level C/RTL testbench passed 12 cases covering all 10 opcodes with zero LSB error. The [FP32 agreement check](kr260_deploy/results/accuracy_stats.json) used the C++ INT8 simulator on 25 images. Mean output cosine similarity was 0.96611. At box IoU ≥ 0.5, 25 of 27 INT8 detections matched 67 FP32 detections, yielding 92.59% precision and 37.31% recall relative to FP32. These metrics describe agreement with the reference model on that sample. Ground-truth box and mask AP were outside the evaluation.

The routed build used 73,785 LUTs (63.0%), 85,605 registers (36.6%), 131 BRAM tiles (91.0%), 38 URAM blocks (59.4%), and 749 DSPs (60.0%). The board ran at 166.67 MHz for the network and 100 MHz for the other IPs. The routed report records −0.030 ns setup WNS and +0.010 ns hold slack. [Utilization](kr260_deploy/reports/utilization.rpt) · [Timing](kr260_deploy/reports/timing.rpt)

The KR260 12 V carrier rail averaged 3.640 W idle, 4.564 W during the pipelined FPGA run, and 3.766 W during the CPU run. Combining these active readings with the saved FPS gives 221.5 and 3,882.8 mJ/frame respectively. [Power data](kr260_deploy/results/power_stats.json)

## Generate the model bundle

From the repository root, use a Python environment with the [reference dependencies](reference/requirements.txt) and `requests`. The calibration helper downloads the COCO128-Seg images used in the reported runs.

```bash
python -m pip install -r reference/requirements.txt requests
python model_export/download_calib_images.py
python model_export/export_int8_model.py --calib-images model_export/calib_images
```

Pass `--pack-only` to regenerate the runtime bundle from an existing calibration export. The exporter defaults to the checked-in `reference/outputs/yolo26n-seg.pt` checkpoint.

## Reproduce the FP32 agreement check

Compile the native end-to-end runner from the repository root with a C++17 compiler.

```bash
c++ -std=c++17 -O2 -Iyolov26_fpga_project \
    yolov26_fpga_project/yolo26n_seg_top/run_yolo_top_csim.cpp \
    yolov26_fpga_project/yolo26n_seg_top/yolo26n_seg_top.cpp \
    yolov26_fpga_project/conv_layer/conv_layer.cpp \
    yolov26_fpga_project/gemm_engine/gemm_engine.cpp \
    yolov26_fpga_project/sppf_block/sppf.cpp \
    yolov26_fpga_project/spatial_ops/spatial_ops.cpp \
    -o /tmp/run_yolo_top_csim
python model_export/evaluate_agreement.py --csim /tmp/run_yolo_top_csim \
    --output /tmp/accuracy_stats.json
```

The evaluation uses `bus.jpg` and the first 24 calibration JPGs in filename order. It compares the ten dequantized output tensors with FP32 PyTorch and performs one-to-one, class-aware detection matching at confidence 0.25 and box IoU ≥ 0.5. The [saved results](kr260_deploy/results/accuracy_stats.json) report similarity, agreement precision and recall, and mean box and mask IoU for matched detections. This is a software C++ simulation comparison against FP32 on the calibration sample.

Use `model_export/verify_export.py` for the standalone 1×1 layer export check.

The [firmware directory](kr260_deploy/firmware) contains the packaged bitstream, device-tree overlay, and shell metadata for the measured build. The Linux driver uses a DMA-coherent activation arena exposed through `/dev/kr260_yolo26`.

## KR260 hardware and deployment

| IP | AXI-Lite base | Clock | DDR path |
| --- | --- | --- | --- |
| `yolo26n_seg_top` | `0xA0000000` | 166.67 MHz | HP0 for activations and parameters, HP1 for 256-bit weights |
| `mask_proto_gemm_optimized` | `0xA0010000` | 100 MHz | HP2 |
| `mask_upsample_bin_optimized` | `0xA0020000` | 100 MHz | HP2 |
| `norm_quant_stream_optimized` | `0xA0030000` | 100 MHz | HP2 |

The final build enables all four IPs. The Arm processor handles the image resize and detection decoding. See the [timing report](kr260_deploy/reports/timing.rpt) for the recorded 166.67 MHz setup violation.

## Deploy the packaged firmware

Generate the [model bundle](#generate-the-model-bundle) on the host and transfer it, the deployment directory, and the input image to the board. Run these commands from the deployment directory on the KR260. Install the headers for the running Linux kernel and use a Python environment with NumPy and OpenCV.

```bash
make -C driver
sudo install -d /lib/firmware/xilinx/kr260-yolo26
sudo install -m 0644 firmware/yolo26_kr260.bit.bin firmware/yolo26_kr260.dtbo firmware/shell.json /lib/firmware/xilinx/kr260-yolo26/
# If replacing a running deployment, stop the runner and unload its module and app first.
sudo xmutil loadapp kr260-yolo26
sudo insmod driver/kr260_yolo26.ko
ls -l /dev/kr260_yolo26
```

Set `PYTHON` to your board's Python executable and point `BUNDLE`, `IMAGE`, and `IMAGES` at the transferred inputs. Run with permission to open the device.

```bash
"$PYTHON" run_kr260_demo.py --bundle "$BUNDLE" --image "$IMAGE" \
    --benchmark 100 --save-vis bus_fpga.jpg --save-stats fpga_stats.json
"$PYTHON" run_kr260_demo.py --bundle "$BUNDLE" --image "$IMAGE" \
    --benchmark 100 --pipeline --save-stats fpga_stats_pipelined.json
"$PYTHON" run_kr260_demo.py --bundle "$BUNDLE" --image-dir "$IMAGES" \
    --save-stats fpga_dataset_stats.json
```

The demo command in the recorded board run used `make_demo_video.py --bundle "$BUNDLE" --demo-dir "$DEMO_DIR" --crop-right-sq --conf 0.18`. The demo directory holds the extracted frames and CPU reference video. See the [demo script](kr260_deploy/make_demo_video.py) for the expected paths.

## Rebuild with Vitis and Vivado 2026.1

Set `REPO` to the absolute clone path. Source Vitis 2026.1 before exporting the IPs. The top-level Tcl reproduces the 5.5 ns HLS target, synthesis, Verilog co-simulation and IP export used for the final build.

```bash
cd "$REPO/yolov26_fpga_project/yolo26n_seg_top"
vitis-run --mode hls --tcl run_final_cosim.tcl
export YOLO_IP_DIR="$PWD/build_v2_final/hls/impl/ip"
```

Use a new absolute build directory for `BUILD_DIR`. Stage the pre/post sources together for the export script.

```bash
export PREPOST_SRC_DIR="$BUILD_DIR/prepost_src"
export PREPOST_OUT_DIR="$BUILD_DIR/prepost_ip"
mkdir -p "$PREPOST_SRC_DIR"
cp "$REPO"/postprocessing/{mask_proto_gemm.cpp,mask_upsample_bin.cpp,postprocessing.h} "$PREPOST_SRC_DIR/"
cp "$REPO"/preprocessing/{norm_quant_stream.cpp,preprocessing.h} "$PREPOST_SRC_DIR/"
vitis-run --mode hls --tcl "$REPO/kr260_deploy/export_prepost_ips.tcl"
```

Source Vivado 2026.1, then implement and package the integrated design in the build directory. On Balboa the Vitis and Vivado setup scripts are under `/ecelib/eceware/xilinx_2026.1/2026.1/` in the respective tool directories.

```bash
export PREPOST_IP_DIR="$PREPOST_OUT_DIR"
export INCLUDE_PREPROC=1
cd "$BUILD_DIR"
vivado -mode batch -source "$REPO/kr260_deploy/build_bitstream.tcl"
cd release
cp "$REPO"/kr260_deploy/{bitstream.bif,shell.json,yolo26_kr260.dts} .
bootgen -arch zynqmp -image bitstream.bif -process_bitstream bin -w on
dtc -@ -I dts -O dtb -o yolo26_kr260.dtbo yolo26_kr260.dts
```

The release directory contains the firmware files and the post-route timing and utilization reports. Check those reports before deploying a freshly built image.

## Component validation

The preprocessing and postprocessing directories contain the original HLS kernels,
native testbenches, and measurement files used in the report. Install the
[reference dependencies](reference/requirements.txt) before generating test vectors.

```bash
bash preprocessing/run_native.sh
bash postprocessing/run_native.sh
```

The standalone C3k2 testbench uses generated feature maps and weights. Regenerate
them from the repository root with:

```bash
python yolov26_fpga_project/c3k2_kernel/scripts/export_layers.py \
    --weights reference/outputs/yolo26n-seg.pt --layers 2,4,6,8,13,16,19,22 \
    --images yolov26_fpga_project/c3k2_kernel/images \
    --out yolov26_fpga_project/c3k2_kernel/scripts/dump
```
