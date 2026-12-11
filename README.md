# YOLO26n-seg on the AMD Kria KR260

This project runs 320×320 YOLO26n-seg instance segmentation on the KR260. The Cortex-A53 handles image letterboxing and detection decoding. The FPGA handles input quantization, the 224-op network schedule, mask GEMM, and mask upsampling.

- [Deployment and bitstream rebuild](kr260_deploy/README.md)
- [Model export and FP32-to-INT8 comparison](model_export/README.md)
- [Demo video](kr260_deploy/results/side_by_side_cpu_vs_fpga.mp4) and [segmentation example](kr260_deploy/results/bus_fpga.jpg)

## Experimental results

| Workload | Result | Data |
| --- | --- | --- |
| Cortex-A53 FP32, 100 video frames | 1,015.73 ms median, 0.97 FPS wall-clock throughput | [CPU baseline](reference/kr260_baseline/cpu_baseline_stats.json) |
| KR260, 100 sequential runs on `bus.jpg` | 86.40 ms median, 86.74 ms p95, 11.57 FPS | [Sequential benchmark](kr260_deploy/results/fpga_stats.json) |
| KR260, 100 pipelined runs on `bus.jpg` | 20.60 FPS wall-clock throughput, 48.55 ms of batch time per frame | [Pipelined benchmark](kr260_deploy/results/fpga_stats_pipelined.json) |
| KR260, 128 calibration images, sequential | 77.00 ms median, 75.21 ms mean, 13.30 FPS from the mean | [Dataset benchmark](kr260_deploy/results/fpga_dataset_stats.json) |
| KR260, 100-frame video | 68.81 ms median per frame, 11.88 FPS including demo overhead | [Video benchmark](kr260_deploy/results/fpga_100frames_stats.json) |

The 20.92× figure divides the CPU median for the video workload by the batch time per frame from the pipelined single-image workload. Report both workloads when citing it. In the sequential single-image run, median time was 4.84 ms for letterboxing, 6.74 ms for input quantization and host overhead, 42.19 ms for the network and host overhead, 19.23 ms for detection decoding, and 13.38 ms for mask processing and host overhead.

The top-level C/RTL testbench passed 12 cases covering all 10 opcodes with zero LSB error. The [FP32 agreement check](kr260_deploy/results/accuracy_stats.json) used the C++ INT8 simulator on 25 images. Mean output cosine similarity was 0.96611. At box IoU ≥ 0.5, 25 of 27 INT8 detections matched 67 FP32 detections, yielding 92.59% precision and 37.31% recall relative to FP32. These metrics describe agreement with the reference model on that sample. Ground-truth box and mask AP were outside the evaluation.

The routed build used 73,785 LUTs (63.0%), 85,605 registers (36.6%), 131 BRAM tiles (91.0%), 38 URAM blocks (59.4%), and 749 DSPs (60.0%). The board ran at 166.67 MHz for the network and 100 MHz for the other IPs. The routed report records −0.030 ns setup WNS and +0.010 ns hold slack. [Utilization](kr260_deploy/reports/utilization.rpt) · [Timing](kr260_deploy/reports/timing.rpt)

The KR260 12 V carrier rail averaged 3.640 W idle, 4.564 W during the pipelined FPGA run, and 3.766 W during the CPU run. Combining these active readings with the saved FPS gives 221.5 and 3,882.8 mJ/frame respectively. [Power data](kr260_deploy/results/power_stats.json)
