# YOLO26n-seg Reference & KR260 ARM CPU Baseline

This directory holds the team's Python reference inference assets (`run_reference.py`, `examples/`, `outputs/`) alongside the **100-frame AMD Kria KR260 ARM Cortex-A53 CPU baseline** (`benchmark_100_frames.py`, `kr260_baseline/`).

---

## 1. Measured KR260 ARM Cortex-A53 CPU Baseline (`320×320`)

- **Hardware:** AMD Kria KR260 PS (Quad-core ARM Cortex-A53, Ubuntu Server 24.04 LTS for Kria)
- **Model:** `yolo26n-seg.pt` (`ultralytics==8.4.225`, `torch==2.5.1+cpu`, `torchvision==0.20.1+cpu`)
- **Clip:** `person-bicycle-car-detection.mp4` (`768×432 @ 12.00 FPS`), 100 consecutive frames starting at `2.0 s` (frame 24)
- **Protocol:** 5 warm-up frames + 100 timed frames preloaded in RAM (disk I/O excluded from inference timing)

| Metric | Measured Value | Share of Total |
| :--- | :---: | :---: |
| **Total Wall-Clock Time (100 frames)** | **102.58 s** | — |
| **Achieved Throughput** | **0.97 FPS** | — |
| **Median Preprocess** | `3.24 ms` | `0.3%` |
| **Median NN Inference** | **`1,007.07 ms`** | **`99.1%`** |
| **Median Postprocess** | `8.39 ms` | `0.8%` |
| **Median Total Latency / Frame** | **`1,015.73 ms`** | `100%` |
| **Mean Total Latency / Frame** | `1,023.50 ms` | — |

Raw metrics are saved in [kr260_baseline/cpu_baseline_stats.json](kr260_baseline/cpu_baseline_stats.json), and a real-time sample-and-hold simulation video showing the `0.97 FPS` CPU choppiness (`8.33 s @ 12 FPS`) is in [kr260_baseline/sim_cpu_realtime.mp4](kr260_baseline/sim_cpu_realtime.mp4).

### Key Architectural Takeaways
1. **NN inference is 99.1% of CPU runtime (`1,007 ms/frame`):** Offloading the neural network to the KR260 PL fabric directly targets almost the entire latency budget.
2. **ARM postprocessing is already fast at `320×320` (`8.39 ms`):** Even before full PL postprocessing integration, offloading the NN core alone brings end-to-end latency down by **>35–50×** compared to the `0.97 FPS` CPU baseline.
3. **Single-image vs. 100-image CPU latency:** On CPU, 100 images run sequentially with no cross-frame pipelining, so per-frame wall-clock time (`1,025.8 ms`) matches single-image latency (`1,015.7 ms` median).

---

## 2. KR260 Board Bring-Up & Lessons Learned

- **OS & Access:** Fresh Ubuntu Server 24.04 LTS for Kria on microSD; UART serial console at `115200` baud; static NetworkManager profile on **`eth0` (RGMII)** at `192.168.2.20/24` (`ssh ubuntu@192.168.2.20`).
- **CRITICAL — Pin PyTorch `2.5.1` CPU Wheels on KR260:**
  - The KR260's Cortex-A53 is **ARMv8.0**. Default PyPI `torch >= 2.15` wheels emit ARMv8.2+ instructions and crash immediately with `Illegal instruction (core dumped)`.
  - Install with:
    ```bash
    pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1
    pip install ultralytics opencv-python
    ```
- **Networking Hardware Gotchas:**
  - Use **`eth0` (RGMII)** rather than `eth1` (SGMII) to avoid ZynqMP `macb` descriptor warnings.
  - When sharing internet from macOS (`bridge100`), use a reliable adapter (e.g., `AX88179A`); generic `USB 10/100/1000 LAN` dongles can corrupt bridged TX frames.
- **Safe Shutdown:** Always run `sudo shutdown -h now` and wait ~10 s before unplugging 12 V power.

---

## 3. Reproducing & Generating the Side-by-Side CPU vs. FPGA Video

**Run the 100-frame CPU baseline on the KR260:**
```bash
python3 reference/benchmark_100_frames.py \
  --model reference/outputs/yolo26n-seg.pt \
  --imgsz 320 --video intel --start-sec 2
```

**Generate the side-by-side real-time comparison video once FPGA FPS is measured on `demo_100/frames_100/`:**
```bash
python3 reference/benchmark_100_frames.py \
  --side-by-side --cpu-fps 0.97 --fpga-fps <MEASURED_FPGA_FPS>
```
This outputs `demo_100/side_by_side_cpu_vs_fpga.mp4` comparing the `0.97 FPS` KR260 ARM CPU baseline against `<MEASURED_FPGA_FPS>` on the exact same real-time clock.
