c3k2_kernel

Vitis HLS kernel for the C3k2 blocks of YOLO26n-seg at 320x320 (INT8). One synthesizable function, c3k2(), serves all C3k2 layers (2, 4, 6, 8, 13, 16, 19, 22); the layer is chosen by a descriptor at run time. 1x1 convs and the attention matmuls run on the shared 1x1 engine (gemm_engine).

Layout:

source/      -- synthesizable code
  c3k2.cpp / c3k2.h          -- top function c3k2() and the layer descriptor
  conv_rec.h                 -- ConvRec: where one conv's parameters sit in the shared arrays
  engine_util.h              -- DDR<->on-chip slice copies, 1x1 conv helper
  attention_engine.cpp / .h  -- multi-head attention on the engine (reusable by C2PSA)
  c3k2_attn.h                -- integer softmax constants, depthwise 3x3, shared with the model
testbench/   -- host-only code : float reference, calibration, quantizer,
             -- parameter-image builder, testbench
scripts/     export_layers.py (dump real Ultralytics weights/activations), \
             make_synthetic_dump.py,
             includes existing dumps in dump directory
images/      test images

Needs the 1x1 engine from ../yolov26_fpga_project/gemm_engine (gemm_engine.cpp/.h).

What was quantized: 
The kernel only does integer math (int8 activations/weights, int32 bias, per-channel requant multiplier+shift, SiLU/softmax lookup tables). Quantization happens on the host, in the testbench headers: calibrate on images, compute scales, convert weights, pack everything into the DDR arrays the kernel reads.

Build / test (host csim)
Export a dump from the real model: 
python scripts/export_layers.py <checkpoint.pt> <image> scripts/dump
--------------------------------------------------------------------------------------------------
(i recommend sourcing the files below in vitis and running tb from there)
g++ (from c3k2_kernel): g++ -std=c++14 -O2 -Isource -Itestbench -I../yolov26_fpga_project/gemm_engine
testbench/<tb>.cpp source/c3k2.cpp source/attention_engine.cpp
../yolov26_fpga_project/gemm_engine/gemm_engine.cpp -o c3k2_tb ./c3k2_tb scripts/dump [layer ...] 
--Prints per layer SQNR / cosine vs Ultralytics and whether the runtime kernel is bit-exact vs the templated model.
Vitis HLS
---------------------------------------------------------------------------------------------------

Top function c3k2. Synthesis sources: source/c3k2.cpp, source/attention_engine.cpp, gemm_engine.cpp. 
Include dirs: source, the gemm_engine folder (testbench also: testbench). Optional cflag -DC3K2_USE_URAM=1 puts the two 25,600-word buffers in URAM.

Status
csim: all 8 layers bit-exact vs the templated model on synthetic dumps; layer 22 on a real dump: SQNR 22.8 dB, cosine 0.997 (one image, optimistic).
Not yet done: all layers on the real dump with several calibration images, cosim, agreeing the input scale with the preprocessing/3x3/1x1 convs