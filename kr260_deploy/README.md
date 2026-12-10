# KR260 Integrated Deployment (`yolo26n_seg_top` + Hanuman Pre/Post-Processing)

## Hardware Architecture
- **`yolo26n_seg_top`** (`0xA0000000`, `PL0 = 150 MHz`, `HP0` act/par + `HP1` w256): Full L0–L23 INT8 neural network (224 ops).
- **`mask_proto_gemm`** (`0xA0010000`, `PL1 = 100 MHz`, `HP2`): Hanuman's mask prototype × coefficient GEMM.
- **`mask_upsample_bin_optimized`** (`0xA0020000`, `PL1 = 100 MHz`, `HP2`): Hanuman's bilinear upsample + crop + binarize.
- **`norm_quant_stream_optimized`** (`0xA0030000`, `PL1 = 100 MHz`, `HP2`): Hanuman's RGB→INT8 normalizer/quantizer (auto-falls back to ARM CPU if omitted).
- **ARM Cortex-A53 CPU**: `letterbox_resize` (`~1.5 ms`), one-to-one head decode (`~2 ms`), visualization.

## 1. Rebuild Bitstream on Balboa (Vivado 2026.1)
```bash
source /ecelib/eceware/xilinx_2026.1/2026.1/Vivado/settings64.sh
export YOLO_IP_DIR=~/yolo_top_check/yolo26n_seg_top/build_top_r4/hls/impl/ip
export HANUMAN_IP_DIR=~/yolo_top_check/hanuman_ips/build
export INCLUDE_PREPROC=1   # set 0 to omit norm_quant_stream_optimized
vivado -mode batch -source build_bitstream.tcl
```
Package firmware on Balboa:
```bash
cd release
cp ../bitstream.bif ../shell.json ../yolo26_kr260.dts .
bootgen -arch zynqmp -image bitstream.bif -process_bitstream bin -w on
dtc -@ -I dts -O dtb -o yolo26_kr260.dtbo yolo26_kr260.dts
```

## 2. Deploy & Run on KR260 (`ubuntu@192.168.2.20`)
```bash
# Build kernel module
make -C driver

# Install and load FPGA bitstream overlay
sudo install -d /lib/firmware/xilinx/kr260-yolo26
sudo install -m 0644 firmware/yolo26_kr260.bit.bin firmware/yolo26_kr260.dtbo firmware/shell.json /lib/firmware/xilinx/kr260-yolo26/
sudo xmutil unloadapp || true
sudo xmutil loadapp kr260-yolo26
sudo insmod driver/kr260_yolo26.ko

# Run single-image verification + 100-frame live benchmark
sudo python3 run_kr260_demo.py --bundle yolo_top_bundle --image bus.jpg --save-vis bus_fpga.jpg --benchmark 100 --save-stats fpga_stats.json
```
