# EECS 298 presentation evidence

```mermaid
flowchart LR
    A["320 × 320 model input"] --> B["YOLO26n-seg inference"]
    B --> C["CPU confidence filter + NMS"]
    B --> P["32 FP32 prototype planes"]
    C --> D["K rows: boxes + coefficients"]
    P --> E["HLS mask GEMM"]
    D --> E
    E --> F["Shared DDR logits: K × 80 × 80"]
    F --> G["HLS upsample + threshold + crop"]
    D --> G
    G --> H["Binary masks + host box restoration"]
```

The host integration check exercises live Python inference and NMS through both native C++ kernels. Each FPGA stage passed independent RTL checks. Physical DDR handoff and full on-board inference remain pending.

**Preprocessing · Vitis 2023.1 · 320 × 320.** Bilinear letterbox and normalize/INT8 quantize went from 8.708 ms to 3.773 ms, a 2.31× combined simulated kernel speedup. [Preprocessing report](../../preprocessing/results/VITIS_HLS_REPORT.md)

**Post-processing · Vitis 2026.1 · K=1 · 10 ns.** All four designs passed C simulation, synthesis, and RTL co-simulation. Both upsample outputs matched the Python mask pixels exactly.

| Kernel | Baseline → optimized XSim latency | Speedup | LUT / FF / DSP / BRAM18K, baseline → optimized |
|---|---|---:|---|
| Mask GEMM | 2.732 → 2.715 ms | 1.006× | 7,978 / 7,545 / 6 / 4 → 6,028 / 5,623 / 21 / 42 |
| Upsample, threshold, and crop | 4.980 → 1.170 ms | 4.256× | 6,364 / 5,898 / 12 / 4 → 9,800 / 6,550 / 27 / 11 |

Latency comes from XSim cycle counts at the 10 ns target. Clock and resources are estimated during synthesis. [Raw post-processing evidence](vitis2026.1/final/REPORT.md)

**Additional GEMM RTL measurements.** Optimized GEMM was **2.646×** at K=5 on real bus detections and **2.839×** at K=6 on the synthetic fixture. Both variants passed at each count. [GEMM analysis](GEMM_ANALYSIS.md)

**Contributions.** Hanuman implemented, tested, and optimized the two preprocessing and two post-processing operators and verified the live host tensor handoff. Shanker provided the Python reference and native 1×1/SPPF work. Connor provided the starter Vitis project. [Integration and branch status](../INTEGRATION.md)
