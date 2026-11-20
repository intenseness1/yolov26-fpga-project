# Final YOLO26n-seg preprocessing results

At **320 × 320**, the final resize and INT8 quantization kernels cut the combined simulated processing time for the bus image from **8.708 ms to 3.773 ms**. That is **56.7% less latency**, or **2.31× faster**. The total adds the two independently simulated kernel times. It estimates sequential kernel work and excludes the memory transfer between kernels, ARM overhead, and board effects. The quantizer was tested on the software-letterboxed bus fixture.

| 320 × 320 test | Baseline cycles (ms) | Final cycles (ms) | Speedup |
| --- | ---: | ---: | ---: |
| Quantize bus image | 307,362 (3.074) | 102,534 (1.025) | 3.00× |
| Resize bus image | 563,458 (5.635) | 274,738 (2.747) | 2.05× |
| Resize portrait image | 490,486 (4.905) | 167,806 (1.678) | 2.92× |
| **Combined kernel time for the bus** | **870,820 (8.708)** | **377,272 (3.773)** | **2.31×** |

The final resize reads four packed pixels per 128-bit memory beat and uses two explicitly addressed row banks. The output loop reached II = 1, down from II = 4 in the baseline. The final quantizer reads each packed pixel once and writes the three RGB values in the same iteration, reaching II = 1 per complete RGB pixel.

All four designs in the comparison passed C simulation, synthesis, and RTL co-simulation. Resize matched OpenCV within one byte level, with exact padding and metadata, and quantization matched NumPy exactly. The final wide resize also matched the previous buffered implementation byte for byte on the full native fixtures at 320 and 640. The 128-bit resize was synthesized and RTL-tested at 320. Earlier 640 HLS runs used the 32-bit resize.

## What it costs on the FPGA

| Design | DSPs | BRAM18K | LUTs | Flip-flops |
| --- | ---: | ---: | ---: | ---: |
| Baseline resize | 61 | 12 | 22,572 | 25,095 |
| Final resize | 82 | 41 | 20,067 | 22,974 |
| Baseline quantizer | 6 | 10 | 5,433 | 4,532 |
| Final quantizer | 6 | 10 | 5,096 | 4,330 |

Vitis HLS 2023.1 targeted `xck26-sfvc784-2LV-c` with a 10 ns clock on UCI's Balboa server. HLS estimated a 7.300 ns clock period and zero URAM for each design. The 100 MHz target was used to convert RTL cycles to milliseconds. The wider resize needs a 16-byte-aligned input buffer with storage rounded up to a multiple of four packed pixels, plus an interconnect configured for the 128-bit input. Combined timing, transfers and resource use still need to be checked on the KR260.

## Reproduce the comparison

From the checkout root with the Python reference dependencies installed, generate the two quick fixtures per operation. The fixture directory must be new.

```sh
python preprocessing/generate_vectors.py preprocessing/build/vectors_320 --quick
```

With Vitis HLS 2023.1 loaded, run the four designs:

```sh
env HLS_STAGE=cosim HLS_TOP=letterbox_resize vitis_hls -f preprocessing/run_hls.tcl
env HLS_STAGE=cosim HLS_TOP=norm_quant_stream vitis_hls -f preprocessing/run_hls.tcl
env HLS_STAGE=cosim HLS_TOP=norm_quant_stream_optimized vitis_hls -f preprocessing/run_hls.tcl
env HLS_STAGE=cosim vitis_hls -f preprocessing/run_hls_wide.tcl
```

Each co-simulation command also runs C simulation and synthesis. Set `HLS_STAGE=csim` for a quick correctness check. See the [selected synthesis and co-simulation reports](hls320/README.md) for the transaction cycles and correctness checks.
