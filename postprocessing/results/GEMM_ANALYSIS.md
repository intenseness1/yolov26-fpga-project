# GEMM latency at one, five, and six detections

All measurements use Vitis HLS 2026.1, XSim, KR260 part `xck26-sfvc784-2LV-c`, and 10 ns.
The baseline and optimized runs share the same fixture within each row. The K=6 fixture is synthetic.
The K=1 runs used two transactions. The newer runs used one transaction each to measure latency, with no interval reported.

| Fixture | K | Baseline cycles (ms) | Optimized cycles (ms) | RTL results | Speedup |
| --- | ---: | ---: | ---: | --- | ---: |
| bus_one | 1 | 273,208 (2.73208) | 271,498 (2.71498) | PASS / PASS | 1.0063× |
| bus | 5 | 1,365,474 (13.65474) | 516,026 (5.16026) | PASS / PASS | 2.6461× |
| fractional_crop | 6 | 1,638,542 (16.38542) | 577,158 (5.77158) | PASS / PASS | 2.8390× |

## Integration choice

Use baseline GEMM for the first one-detection board smoke test. Select optimized GEMM for the multi-detection integration candidate if the combined design fits the BRAM/DSP budget. Both larger-count RTL measurements support that choice. Validate actual traffic and latency on the board.

## Why K=1 barely improved

The baseline traverses all 32 prototype channels for each of the 6,400 logit pixels. It repeats that work for each detection. The optimized kernel reads the same 204,800 FP32 prototype values once per call into 50 consecutive 128-pixel tiles. It caches the coefficient rows and uses four parallel pixel lanes. Each tile stays on chip while all K detections use it. At K=1 the prototype read still occurs in full and there is only one detection to use each tile.

The optimized synthesis report schedules one tile-load pipeline in 4,110 cycles and one accumulation traversal in 1,034 cycles. With 50 tiles these account for approximately 205,500 and 51,700 scheduled cycles at K=1 before initialization, output and memory overhead. The loops execute serially in the existing source. The fixed load cost explains why improving the inner loop's schedule gives little whole-kernel benefit at one detection. These are synthesis scheduling estimates, and the test does not provide a measured AXI stall breakdown.

The measured optimized calls took 271,498, 516,026, and 577,158 cycles at the three tested counts. The increments work out to 61,132 cycles per additional detection across those samples, with a common offset of 210,366 cycles. That observed offset agrees closely with the order of magnitude of the scheduled tile loads. It describes these three measurements.

The optimized design estimates 21 DSPs versus 6 for baseline and 42 BRAM18Ks versus 4. Its full coefficient cache alone uses 22 BRAM18Ks. The four prototype banks use eight more. The optimized GEMM's accumulation pipeline contributes 20 DSPs. The LUT and FF estimates decrease from 7,978 and 7,545 to 6,028 and 5,623 in the validated K=1 builds.

## Dependence warning

Vitis reports `HLS 200-1946` because it flattens the channel loop with the pixel-group loop containing `DEPENDENCE variable=partial inter false`. The flattened loop does have a recurrence when it revisits a given partial-sum group, 32 iterations later. The reported pipeline has II 1 and depth 10. In that schedule the recurrence distance is greater than the pipeline depth. The RTL checks on the measured fixtures provide functional evidence for the current 10 ns build. Changing tile size, precision, clock, or compiler calls for rechecking the recurrence and RTL outputs. The validated kernel was kept as written.

[K=1 validation and synthesis reports](vitis2026.1/final/REPORT.md)

[K=5 and K=6 XSim reports](integration/gemm-rtl) · [Comparison CSV](integration/gemm_comparison.csv)
