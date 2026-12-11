# Offline INT8 quantization and model packing

The exporter calibrates the 320×320 model, folds Conv + BatchNorm and activation zero points, computes per-channel fixed-point requantization, and builds the SiLU and residual lookup tables. It packs the weights and the 224-op schedule for `yolo26n_seg_top`. The generated `yolo_top_bundle/` contains the runtime manifest and binary tensors transferred to the KR260.

## Generate the model bundle

From the repository root, use a Python environment with the [reference dependencies](../reference/requirements.txt) and `requests`. The calibration helper downloads the COCO128-Seg images used in the reported runs.

```bash
python -m pip install -r reference/requirements.txt requests
python model_export/download_calib_images.py
python model_export/export_int8_model.py --calib-images model_export/calib_images
```

Pass `--pack-only` to regenerate the runtime bundle from an existing calibration export. The exporter defaults to the checked-in `reference/outputs/yolo26n-seg.pt` checkpoint.

## Reproduce the FP32 agreement check

Compile the native end-to-end runner from the repository root with a C++17 compiler.

```bash
c++ -std=c++17 -O2 -Iyolov26_fpga_project \
    yolov26_fpga_project/yolo26n_seg_top/run_yolo_top_csim.cpp \
    yolov26_fpga_project/yolo26n_seg_top/yolo26n_seg_top.cpp \
    yolov26_fpga_project/conv_layer/conv_layer.cpp \
    yolov26_fpga_project/gemm_engine/gemm_engine.cpp \
    yolov26_fpga_project/sppf_block/sppf.cpp \
    yolov26_fpga_project/spatial_ops/spatial_ops.cpp \
    -o /tmp/run_yolo_top_csim
python model_export/evaluate_agreement.py --csim /tmp/run_yolo_top_csim \
    --output /tmp/accuracy_stats.json
```

The evaluation uses `bus.jpg` and the first 24 calibration JPGs in filename order. It compares the ten dequantized output tensors with FP32 PyTorch and performs one-to-one, class-aware detection matching at confidence 0.25 and box IoU ≥ 0.5. The [saved results](../kr260_deploy/results/accuracy_stats.json) report similarity, agreement precision and recall, and mean box and mask IoU for matched detections. This is a software C++ simulation comparison against FP32 on the calibration sample.

Use `verify_export.py` for the standalone 1×1 layer export check.
