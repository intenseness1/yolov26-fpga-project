# KR260 deployment

The [firmware directory](firmware) contains the packaged bitstream, device-tree overlay, and shell metadata for the measured build. The Linux driver uses a DMA-coherent activation arena exposed through `/dev/kr260_yolo26`.

## Hardware

| IP | AXI-Lite base | Clock | DDR path |
| --- | --- | --- | --- |
| `yolo26n_seg_top` | `0xA0000000` | 166.67 MHz | HP0 for activations and parameters, HP1 for 256-bit weights |
| `mask_proto_gemm_optimized` | `0xA0010000` | 100 MHz | HP2 |
| `mask_upsample_bin_optimized` | `0xA0020000` | 100 MHz | HP2 |
| `norm_quant_stream_optimized` | `0xA0030000` | 100 MHz | HP2 |

The final build enables all four IPs. The ARM handles the image resize and detection decoding. See the [timing report](reports/timing.rpt) for the recorded 166.67 MHz setup violation.

## Deploy the packaged firmware

Generate the [model bundle](../model_export/README.md) on the host and transfer it, the deployment directory, and the input image to the board. Run these commands from the deployment directory on the KR260. Install the headers for the running Linux kernel and use a Python environment with NumPy and OpenCV.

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

The demo command in the recorded board run used `make_demo_video.py --bundle "$BUNDLE" --demo-dir "$DEMO_DIR" --crop-right-sq --conf 0.18`. The demo directory holds the extracted frames and CPU reference video. See the [demo script](make_demo_video.py) for the expected paths.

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
