# KR260 smoke image and off-board verification

Vivado 2026.1 on Balboa implemented baseline mask GEMM with optimized mask upsample for `xck26-sfvc784-2LV-c`. The design reached bitstream generation and exported a fixed XSA with the same embedded bitstream. Bootgen 2026.1 converted the bitstream for Linux FPGA Manager. The smoke overlay compiled and applied offline to the AMD Linux `xilinx-v2025.2` KR260 revB reference device tree. That test resolved both MMIO regions, the clock, the AFI dependency and FPGA Manager's firmware name.

| Routed design | Result |
|---|---:|
| PL0 timing constraint | 10.000 ns |
| Worst setup slack | +3.447 ns |
| Worst hold slack | +0.010 ns |
| Worst pulse-width slack | +3.500 ns |
| CLB LUTs / registers | 16,721 / 24,027 |
| DSP / block RAM tiles | 33 / 5 |

Vivado reported DSP register/pipelining warnings and advisories. Block-design generation also reported that the 1-bit SmartConnect lock input takes the low bit of the 2-bit exported HLS signal. The selected HLS RTL ties its AXI lock outputs to zero. Vivado reported all user timing constraints met.

[Routed timing report](kr260_timing.rpt) · [Routed utilization report](kr260_utilization.rpt)

The generated driver headers inside the XSA matched the exported IP packages. Both verified register maps match the Linux driver. Balboa's x86-64 kernel headers built the module and the C ioctl layout check agreed with Python (48 bytes, `0xc0305900`). AMD Linux 2025.2 sources compiled the driver to an AArch64 object. The board module must still be linked against the exact running KR260 kernel.

| Test | Off-board result | Physical KR260 |
|---|---|---|
| Smoke harness tests | 5 passed | Pending |
| Native post-processing regression | 48 comparisons passed; count limits −1, 0, 300 and 301 passed | Pending |
| Mixed native pair, K=0 | Empty result | Pending |
| Mixed native pair, K=1 real bus | 102,400 matching mask bytes | Pending |
| Mixed native pair, K=5 real bus | 512,000 matching mask bytes | Pending |

The next test requires the physical board and its booted Linux image. Confirm the live base tree, kernel headers and module loading policy, AMD AFI and FPGA Manager support, then validate the real PL clock, AXI-Lite control, and shared DDR DMA path with the three cases in order. No board latency or full YOLO inference performance has been measured.

[ARM smoke test and deployment instructions](../../integration/kr260/README.md)
