# `model_export/` — Offline INT8 Quantization & Hardware Weight Packer

Self-contained offline pipeline for converting `yolo26n-seg.pt` (`320×320`) into
the exact packed binary tensors, folded biases, fixed-point requantization scales,
and lookup tables consumed by `yolov26_fpga_project/gemm_engine/` (and `conv3x3_engine`).

## Files
- `export_int8_model.py` — Runs PTQ calibration, folds `Conv + BatchNorm2d` and input
  zero-points into `int32` biases, computes per-channel `(M_q16, shift)`, builds
  1024-entry quantized SiLU LUTs, splits `Proto26.upsample` (`Deconv 2×2`) into 4
  dense `1×1` passes, packs DDR4 256-bit weight bursts, and generates `manifest.json`
  and `layer_configs.h`.
- `verify_export.py` — Unpacks `weights_1x1_ddr.bin` and simulates the exact
  `conv1x1_gemm_engine` + `epilogue_int8.h` integer math against PyTorch FP32
  outputs (reporting MAE, MaxErr, and cosine similarity).

## Usage
```zsh
# Export INT8 binaries + manifest + layer_configs.h
python model_export/export_int8_model.py \
  --checkpoint reference/outputs/yolo26n-seg.pt \
  --calib-images reference/examples/bus.jpg

# Verify exported 1x1 layers against PyTorch FP32
python model_export/verify_export.py \
  --checkpoint reference/outputs/yolo26n-seg.pt \
  --image reference/examples/bus.jpg
```
