# YOLO26n-seg post-processing HLS validation

**All four kernels passed Vitis C simulation, synthesis, and XSim RTL co-simulation.**

Measured on Balboa with Vitis HLS **2026.1** for **`xck26-sfvc784-2LV-c`** and a **10 ns** target. RTL comparisons use one real detection from the 320 × 320 bus image, with two transactions per top.

## Matched hardware comparison

RTL latency and interval are the average XSim measurements in cycles across the two transactions. Milliseconds use the 10 ns target clock. Clock period and resource utilization are HLS synthesis estimates.

| Variant | C sim | RTL co-sim | RTL cycles | RTL ms | RTL interval (cycles) | Speedup | Est. clock (ns) | LUT | FF | DSP | BRAM18K |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GEMM baseline | PASS | PASS | 273,208 | 2.73208 | 273,228 | 1.0000× | 7.331 | 7,978 | 7,545 | 6 | 4 |
| GEMM optimized | PASS | PASS | 271,498 | 2.71498 | 271,518 | 1.0063× | 7.3 | 6,028 | 5,623 | 21 | 42 |
| Upsample baseline | PASS | PASS | 498,021 | 4.98021 | 498,047 | 1.0000× | 7.3 | 6,364 | 5,898 | 12 | 4 |
| Upsample optimized | PASS | PASS | 117,025 | 1.17025 | 117,051 | 4.2557× | 7.3 | 9,800 | 6,550 | 27 | 11 |

## Static latency estimates

HLS models the runtime detection-count range in the static estimates. The average and worst cases use the tool's trip-count assumptions. The XSim values above are the comparable K=1 measurements.

| Variant | Best cycles | Avg cycles | Worst cycles | Worst ms at target |
| --- | ---: | ---: | ---: | ---: |
| GEMM baseline | 1 | 15,360,062 | 61,440,122 | 614.40122 |
| GEMM optimized | 1 | 3,095,161 | 18,365,265 | 183.65265 |
| Upsample baseline | 1 | 30,720,042 | 122,880,083 | 1228.80083 |
| Upsample optimized | 1 | 6,688,606 | 51,940,215 | 519.40215 |

[Machine-readable comparison](hardware_comparison.csv) · [Selected synthesis and XSim reports](reports)

## Correctness

C simulation passed **7 cases per top, 28 total**. The six existing fixtures covered the real bus predictions, one selected real prediction, a second load with odd letterbox padding, no detections, fractional and clipped crops, and signed thresholds including exact zero. Their detection counts cover 0, 1, 5, and 6. The seventh fixture used the full capacity of 300 detections with alternating 0/1 coefficients on a constant first prototype plane and full-canvas boxes. Each GEMM checked 1,920,000 logits in that capacity fixture. Each upsample checked 30,720,000 output bytes. The existing native tests separately exercised the invalid counts -1 and 301.

For both GEMM variants the largest absolute C-simulation difference from PyTorch was **2.861 × 10⁻⁶**, within the existing per-value tolerance `2e-5 + 2e-5 × abs(reference)`. Both upsample variants matched the reference pixel for pixel. The RTL test used the same `bus_one` input and two transactions for each top. Each GEMM was checked against FP32 reference logits, and each upsample against the expected binary masks.

## Synthesis observations

The synthesis reports list estimated resource utilization and clock period before place and route. The static latency estimates use HLS's runtime-loop trip-count assumptions. The XSim latency and interval above come from the one-detection transactions at the configured 10 ns simulated clock.

All four tops generated Verilog with the existing C++ and Tcl. Vitis reported a batch-flow deprecation warning for `open_solution -flow_target`, a synchronous active-low reset for the AXI ports, and unused internal AXI signals tied low. The optimized GEMM also reports `HLS 200-1946` and `ANALYSIS 214-52` about its `partial` dependence pragma after loop flattening. Additional GEMM RTL checks passed at K=5 and K=6. [GEMM scheduling and larger-count results](../../GEMM_ANALYSIS.md)

The optimized GEMM's reported accumulation loop has an estimated II of 1 and a pipeline depth of 10. The same partial-sum group recurs every 32 flattened iterations. The baseline flattened loop has II 32 and processes work in a different order. The upsample output-loop estimate falls from II 4 to II 1. These loop estimates describe internal scheduling, while the measured transaction intervals reported above include the complete kernel call in XSim.

## CPU and FPGA handoff

| Buffer | Layout | Bytes |
| --- | --- | ---: |
| Shared mask prototypes | FP32, contiguous `[32,80,80]` | 819,200 |
| Selected mask coefficients | FP32, contiguous `[K,32]` | `128 × K` |
| Intermediate logits | FP32, contiguous `[K,80,80]` | `25,600 × K` |
| Selected canvas boxes | FP32 `xyxy`, contiguous `[K,4]` | `16 × K` |
| Final binary masks | Row-major `uint8` `[K,320,320]` | `102,400 × K` |

The CPU runs the pinned reference's confidence filtering and class-aware NMS and keeps each selected canvas box paired with its coefficients. GEMM writes FP32 logits directly in the layout the upsample kernel reads. Connect both to the same DDR logits allocation and wait for GEMM completion before calling the upsample kernel. Its output uses byte masks with values 0 or 1. Keep the boxes in 320 × 320 canvas coordinates through crop, then remove empty mask/detection pairs and restore returned boxes using the letterbox metadata on the host.

All four synthesis reports expose separate **32-bit AXI4 memory-mapped data ports with 64-bit addresses** for the three buffers and a **32-bit AXI4-Lite control** interface for buffer addresses, count, and return status. The mask port uses byte strobes on its external 32-bit bus. The software buffer remains a contiguous byte array. Allocate disjoint buffers per call, size them for runtime K, and pass the selected-row count consistently to both blocks. The hardware measurement used a co-simulation transfer depth sized for one detection.

The pinned Python reference and native C++ test cover the software handoff. Each RTL kernel passed its fixture independently. Vivado later implemented the baseline GEMM and optimized upsample pair and met routed timing. The Linux driver and smoke test use saved head outputs to check physical AXI control and DDR handoff on the KR260. The board run, live inference integration and hardware latency measurements are pending. [KR260 verification](../../integration/KR260_SMOKE.md)

## Reproduction and evidence

Use the existing fixtures and Tcl with Vitis HLS 2026.1. On Balboa source `/ecelib/eceware/xilinx_2026.1/2026.1/Vivado/settings64.csh` in tcsh. Run the Tcl with `vitis-run --mode hls --tcl`. Set `HLS_STAGE=csim` with the full fixture manifest for C simulation and `HLS_STAGE=cosim HLS_CASE=bus_one` for the matched synthesis and RTL runs. The testbench invokes the selected case twice to measure the RTL transaction interval. To reproduce the capacity fixture, set prototype plane 0 to 1 and all other planes to 0, use alternating 0 and 1 for coefficient 0 across the 300 detections, zero the remaining coefficients, and use boxes `[0,0,320,320]`. The expected logits and masks are constant 0 or 1 per detection, alternating with the coefficients.

The checked-in reports contain synthesis estimates and XSim transaction summaries for the four selected runs. Baseline GEMM reuses the passing one-detection smoke result after verifying that final baseline synthesis generated byte-identical RTL. The other three RTL tests reopened the projects generated by the final synthesis run.
