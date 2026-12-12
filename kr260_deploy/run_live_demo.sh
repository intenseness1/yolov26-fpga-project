#!/usr/bin/env bash
# =============================================================================
# One-Command Live KR260 FPGA Demo Script (YOLO26n-seg 320x320 Full INT8)
#
# Run on the KR260 (over SSH from Mac):
#   ~/yolo26_fpga/run_live_demo.sh
#
# Automatically loads the bitstream + kernel driver after a cold boot, verifies
# real KR260 hardware/clocks, runs live bit-exact segmentation on bus.jpg, and
# runs live 100-frame sequential + 3-stage pipelined benchmarks (~18s total).
# =============================================================================
set -euo pipefail

DEMO_ROOT="/home/ubuntu/yolo26_fpga"
PYTHON="/home/ubuntu/yolo_env/bin/python3"
BUNDLE="${DEMO_ROOT}/bundle_v2"
IMAGE="${DEMO_ROOT}/bus.jpg"
DRIVER="${DEMO_ROOT}/driver/kr260_yolo26.ko"
FW_SRC="${DEMO_ROOT}/firmware_v2_final"
FW_DST="/lib/firmware/xilinx/kr260-yolo26"

banner() {
    echo ""
    echo "========================================================================"
    echo "  $1"
    echo "========================================================================"
}

# Cache sudo credentials upfront so the rest of the demo runs uninterrupted
sudo -v

banner "1. VERIFYING PHYSICAL AMD KRIA KR260 HARDWARE & FPGA BITSTREAM"
echo -n "Board Model : "
tr -d '\0' < /proc/device-tree/model; echo ""
echo "Kernel      : $(uname -srm)"

# Ensure final firmware is installed and loaded (handles fresh cold boots automatically)
if [ ! -e /dev/kr260_yolo26 ]; then
    echo ""
    echo "[Setup] Fresh boot detected — loading kr260-yolo26 bitstream + driver..."
    if [ -d "${FW_SRC}" ]; then
        sudo install -m 644 "${FW_SRC}"/* "${FW_DST}/"
        sync
    fi
    sudo xmutil unloadapp 2>/dev/null || true
    sudo xmutil loadapp kr260-yolo26
    sudo insmod "${DRIVER}"
    sudo chmod 666 /dev/kr260_yolo26
fi

echo ""
echo "--- Active FPGA Overlay (xmutil listapps) ---"
sudo xmutil listapps

echo ""
echo "--- Live FPGA Clocks & Kernel Driver ---"
PL0_HZ=$(sudo cat /sys/kernel/debug/clk/pl0_ref/clk_rate)
PL1_HZ=$(sudo cat /sys/kernel/debug/clk/pl1_ref/clk_rate)
echo "PL0 (yolo26n_seg_top)                      : $((PL0_HZ / 1000000)).$(((PL0_HZ % 1000000) / 10000)) MHz (${PL0_HZ} Hz)"
echo "PL1 (norm_quant + mask_proto_gemm + upsmp) : $((PL1_HZ / 1000000)).$(((PL1_HZ % 1000000) / 10000)) MHz (${PL1_HZ} Hz)"
sudo dmesg | grep -i "kr260_yolo26 online" | tail -n 1 || true

banner "2. LIVE SINGLE-FRAME INSTANCE SEGMENTATION (bus.jpg, ALL 4 HLS IPs)"
"${PYTHON}" "${DEMO_ROOT}/run_kr260_demo.py" \
    --bundle "${BUNDLE}" \
    --image "${IMAGE}" \
    --save-vis "${DEMO_ROOT}/bus_fpga_live_demo.jpg"

banner "3. LIVE 100-FRAME BENCHMARK — SEQUENTIAL (ALL 4 HLS IPs)"
"${PYTHON}" "${DEMO_ROOT}/run_kr260_demo.py" \
    --bundle "${BUNDLE}" \
    --image "${IMAGE}" \
    --benchmark 100

banner "4. LIVE 100-FRAME BENCHMARK — 3-STAGE PIPELINED (ALL 4 HLS IPs)"
"${PYTHON}" "${DEMO_ROOT}/run_kr260_demo.py" \
    --bundle "${BUNDLE}" \
    --image "${IMAGE}" \
    --benchmark 100 \
    --pipeline

banner "5. SUMMARY: KR260 ARM CPU BASELINE vs. KR260 FPGA ACCELERATOR"
cat <<'EOF'
  Platform / Mode                     | Latency / Frame | Throughput | Speedup
  ------------------------------------+-----------------+------------+--------
  KR260 ARM Cortex-A53 CPU (FP32)     |     1,015.73 ms |   0.97 FPS |   1.00x
  KR260 FPGA v1 (125 / 90.9 MHz)      |       286.37 ms |   3.49 FPS |   3.55x
  KR260 FPGA v2 Final (Sequential)    |       ~86.6  ms |  11.55 FPS |  11.73x
  KR260 FPGA v2 Final (3-Stage Pipe)  |       ~48.6  ms |  20.58 FPS |  20.91x

  Post-Route KR260 Utilization (xck26-sfvc784-2LV-c):
    LUTs: 73,785 / 117,120 (63.0%)  |  FFs:  85,605 / 234,240 (36.6%)
    BRAM:    131 /     144 (91.0%)  |  URAM:     38 /      64 (59.4%)
    DSPs:    749 /   1,248 (60.0%)  |  Clocks: PL0 166.67 MHz, PL1 100.0 MHz
EOF
echo ""
echo "Demo complete! Saved live output image -> ${DEMO_ROOT}/bus_fpga_live_demo.jpg"
