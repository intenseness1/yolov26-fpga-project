# Vitis evidence for the final 320 × 320 comparison

These reports come from Vitis HLS 2023.1 and XSim runs on UCI's Balboa server for `xck26-sfvc784-2LV-c` with a 10 ns clock target. The top-level reports recorded a 7.300 ns estimated period and zero URAM for all four designs.

| Design | Synthesis | Co-simulation | Per-fixture cycles |
| --- | --- | --- | --- |
| Baseline resize | [Summary](letterbox_resize/csynth.rpt) | [Status](letterbox_resize/cosim.rpt) | [Transactions](letterbox_resize/transactions.rpt) |
| Final 128-bit resize | [Summary](letterbox_resize_wide/csynth.rpt) | [Status](letterbox_resize_wide/cosim.rpt) | [Transactions](letterbox_resize_wide/transactions.rpt) |
| Baseline quantizer | [Summary](norm_quant_stream/csynth.rpt) | [Status](norm_quant_stream/cosim.rpt) | [Transactions](norm_quant_stream/transactions.rpt) |
| Final quantizer | [Summary](norm_quant_stream_optimized/csynth.rpt) | [Status](norm_quant_stream_optimized/cosim.rpt) | [Transactions](norm_quant_stream_optimized/transactions.rpt) |

Synthesis summaries show loop initiation intervals, resource estimates and AXI widths. Lab account paths in the summaries were shortened to repository-relative paths. Trailing whitespace was removed. Counts and source line numbers are preserved. Line numbers refer to the sources used during the run.

For each design, XSim transaction 0 is the bus fixture. Transaction 1 is the portrait fixture for resize or the rounding-tie fixture for quantization. [Correctness rows](correctness.csv) were extracted from the Vitis C simulation and post-RTL testbench output. Resize allows one byte level of interpolation error and requires exact padding and metadata. Quantization requires an exact match.

The measured wide RTL run used a dedicated testbench. The packaged shared testbench uses the same top and fixtures and passed Vitis C simulation. The quantizer bus fixture uses software-letterboxed pixels. The [final comparison](../VITIS_HLS_REPORT.md) adds independent kernel times to estimate sequential work. The integrated KR260 measurement remains open.
