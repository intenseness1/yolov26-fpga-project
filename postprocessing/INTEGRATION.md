# KR260 post-processing integration

## KR260 smoke test

The local integration includes a Linux ARM driver, a device-tree overlay and a smoke runner for baseline GEMM plus optimized upsample. Vivado 2026.1 completed implementation and exported a bitstream and XSA for that pair. Routed setup and hold slack were +3.447 ns and +0.010 ns at the 10 ns target. The overlay resolved against AMD Linux's KR260 revB reference device tree. [Build and board instructions](integration/kr260/README.md)

The next step needs the physical KR260 and its Linux image. Compile and load the module against the running kernel, load the matching firmware and overlay, then run K=0, K=1 and K=5. Verify the two nonempty cases byte for byte through physical DDR before connecting live inference. The hardware segmentation-head producer and preprocessing-to-stem quantization remain full-pipeline integration work.

## Verified software handoff

Run `python postprocessing/check_integration.py` with the existing pinned environment from the repository root. It reuses the fixture generator's checkpoint, predictor, and CPU NMS path, packs live tensors into the C++ layouts, and calls both baseline and optimized pairs through a single shared logits buffer. It compares with PyTorch and exercises the bus image, odd letterbox padding, and an actual blank-image inference with K=0. [Host integration results](results/host_integration.json)

The pinned default 320 × 320 head produces FP32 predictions `[1,116,2100]` and prototypes `[1,32,80,80]`. Candidate channels contain 4 decoded canvas xywh coordinates, 80 class scores and 32 mask coefficients. CPU confidence filtering and class-aware NMS output `K × 38` rows with canvas xyxy, score, class ID and 32 coefficients. The row count before empty-mask filtering is K. Keep each box, coefficient row, score and class paired throughout. The end-to-end `nms=False` head is a separate interface with selection inside the head.

| Owner | Input or output buffer | Layout | Bytes |
|---|---|---|---:|
| Model → GEMM | Prototypes | FP32 CHW `[32,80,80]`, squeeze batch | 819,200 |
| CPU NMS → GEMM | Coefficients | FP32 contiguous `[K,32]` from columns 6–37 | `128 × K` |
| CPU NMS → upsample | Boxes | FP32 contiguous canvas xyxy `[K,4]` from columns 0–3 | `16 × K` |
| GEMM → upsample | Logits | FP32 contiguous `[K,80,80]` | `25,600 × K` |
| Upsample → CPU | Masks | Row-major uint8 `[K,320,320]`, each byte 0 or 1 | `102,400 × K` |

NMS row slices have a 38-float stride. Copy them to dense FP32 buffers before dispatch. Pass the same signed 32-bit K to both IPs, with valid range 0–300, and return an empty result on the host for K=0. Convert a non-FP32 producer to FP32 explicitly using its agreed scale and zero point before packing. The existing provisional INT8 preprocessing scale applies to model input. For an FP32 stem, dequantize as `(q - zero_point) × scale` and retain planar RGB CHW.

Upsample bilinearly, threshold strictly above zero, then crop. Keep canvas xyxy for the crop. After receiving masks, discard empty mask/detection pairs and restore output boxes using actual resized dimensions, left/top padding and clipping. Use `resized_width / source_width` for x and `resized_height / source_height` for y. The default binary masks remain on the 320 × 320 canvas. The optional original-size Ultralytics path is separate.

## Vivado IP and validated off-board AXI map

On Balboa source `/ecelib/eceware/xilinx_2026.1/2026.1/Vivado/settings64.csh` in tcsh. Synthesize with the existing runner at 10 ns and the KR260 part. Set `VALIDATED_BUILD` to the directory containing the synthesized top projects, set `HLS_TOP` to one of the four top names, then run `vitis-run --mode hls --tcl postprocessing/integration/export_ip.tcl`. The catalog archive is under `<top>/solution/impl/ip`. Add the extracted IP directories to the Vivado IP repository and instantiate the selected GEMM and upsample variants. [AMD IP packaging](https://docs.amd.com/r/en-US/ug1399-vitis-hls/Project-Commands)

- **Control path.** Route PS `M_AXI_HPM0_FPD` through SmartConnect to both AXI4-Lite slaves. The validated design assigns separate 64 KiB control windows at `0xA0000000` for GEMM and `0xA0010000` for upsample. Use those windows in the matching device tree.
- **Data path.** Connect the six 32-bit AXI4 masters through SmartConnect to PS `S_AXI_HP0_FPD`. Both low and high DDR apertures are assigned. QSPI and OCM are excluded. These are AXI routing apertures. The ARM driver must still use addresses returned by the DMA API for real allocated DDR. The exported IP uses 64-bit addresses and byte strobes on the mask port. Drive all blocks from a 100 MHz PL clock and a synchronized active-low peripheral reset. [AMD PS–PL port reference](https://docs.amd.com/r/en-US/ug1085-zynq-ultrascale-trm/PL-PS-Interface-Specifics)
- **Verified IP register offsets.** AP_CTRL is `0x00`, return status is `0x10`, three buffer address low words are `0x18`, `0x24`, and `0x30`. The high words are at +4, and K is at `0x3c`. GEMM address order is prototypes, coefficients, logits. Upsample address order is logits, boxes, masks. Check the generated `*_hw.h` for the selected package. AP_CTRL bit 0 starts the kernel and bit 1 is the clear-on-read completion bit. Disable auto-restart for bring-up.

To reproduce offline validation, use a fresh writable directory, the same licensed Vivado tcsh setup, and the exported IP directories under `VALIDATED_BUILD`. Set `GEMM_TOP` to `mask_proto_gemm` or `mask_proto_gemm_optimized`, then run `vivado -mode batch -source .../postprocessing/integration/create_block_design.tcl`. It selects KR260 SOM board preset 2.0, instantiates both kernels, and runs `validate_bd_design`. Both GEMM choices passed block-design validation. [Implemented baseline GEMM and optimized upsample](results/integration/KR260_SMOKE.md)

When importing the downloadable IP bundle on another host, extract each nested top ZIP into `VALIDATED_BUILD/<top>/solution/impl/ip/` so that `component.xml` is directly under that IP directory. This matches the block-design script. The script currently uses polling and leaves the interrupt outputs unconnected.

## ARM driver sequence

1. Establish a DMA address space visible to both PL masters. A first implementation can use a Linux platform driver with both MMIO ranges and DMA-coherent allocations mapped to userspace using the DMA API. Use DMA addresses for IP registers. If the two devices map DDR differently, map the shared buffer for each device and use the corresponding DMA address. Size each allocation from the table and avoid overlapping buffers.
2. Run the model, CPU confidence filtering and NMS, then pack the selected rows and prototypes. Populate a single logits allocation for both stages. Use the platform's MMIO accessors and the required memory ordering before asserting start. With streaming mappings, synchronize CPU-written inputs for the device before dispatch and device-written outputs for CPU access only after completion. Coherent memory still needs ordering.
3. Program GEMM pointers and K, start, poll AP_CTRL with a timeout or handle its completion IRQ, then read the signed return status. Ensure its DDR writes are complete before starting upsample with the same logits allocation. A device-to-device handoff can keep the buffer device-owned. Synchronize or remap for the second master if required by its DMA mapping.
4. Start upsample, wait with a timeout, then read its return status and synchronize the mask output for CPU consumption. Remove empty results with their companion rows and restore the original-image boxes. Keep each input buffer alive until the corresponding IP finishes. [Linux DMA API guide](https://docs.kernel.org/core-api/dma-api-howto.html)

The physical KR260 is required for programming the bitstream, verifying clock/reset and MMIO, DDR mapping and cache ordering, and measuring transfer and execution latency. The smoke driver uses polling. After the saved fixtures pass on the board, connect a live CPU inference backend once its ARM runtime and tensor interface are verified.

## Teammate status

- GitHub `main` and `feature/yolo26-preprocessing` at `4ddf405` contain the Python reference, preprocessing and starter HLS configuration. Preprocessing passed independent 2023.1 HLS checks.
- `origin/shanker` at `05158fe` contains the FP32 1×1 convolution and full SPPF with native testbenches. Prior native verification passed, including the saved PyTorch SPPF fixture. No synthesis or RTL evidence is checked in for those blocks.
- The fetched branches show no standalone 3×3 FPGA implementation, hardware segmentation head, ARM integration, or board overlay. The pretrained Python model can supply the head outputs while those components are developed.
- This checkout contains independently validated post-processing kernels, the ARM smoke test and local integration evidence. The minimum board demonstration uses saved head outputs and both post-processing IPs. A complete on-board YOLO inference demonstration still depends on the model producer and board integration.

[Measured GEMM selection and scheduling analysis](results/GEMM_ANALYSIS.md) · [Presentation diagram and comparison](results/PRESENTATION_HANDOFF.md)
