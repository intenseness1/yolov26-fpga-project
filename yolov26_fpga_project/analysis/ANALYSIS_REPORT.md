# YOLO26n-seg analysis for EECS 298

I used the team's existing `yolo26n-seg.pt` checkpoint and bus image at 320 × 320. Shanker's Python script ran on my laptop and reproduced the saved prediction image exactly. Connor's Vitis project setup is on `main`. Shanker's pooling code is under `yolov26_fpga_project/sppf_block/` on his branch.

## What I'd try on the FPGA first

The segmentation head does about 48% of the arithmetic in the fused model. Its biggest convolution is `model.23.proto.cv2`, which helps generate the object masks. It takes about 236 million multiply-accumulates (MACs), and its input and output are each about 1.56 MiB in FP32.

I'd start with `model.5`, a 3 × 3 stride-2 backbone convolution. It takes about 59 million MACs, and we already have its input, weights, and expected output ready to test. `model.3` takes the same number of MACs but reads twice as much input data. Once the 3 × 3 kernel is working, we can try the larger mask convolution and see how much time it takes to move the data. A 1 × 1 convolution would also let Shanker hook up the two missing projections in SPPF.

These counts come from the tensor shapes. One MAC counts as two FLOPs. The fused forward pass took a median of 10.48 ms on the Apple M4 Pro CPU, with four threads, five warm-up runs, and 25 measured runs. That timing covers the model forward pass. We'll need the KR260 to measure how much time offloading saves.

## What I tested

I saved inputs and outputs from the original PyTorch model for two convolutions, full SPPF, C2PSA, and the attention block inside C2PSA. I ran each one again in Python using its saved input, and all five outputs matched exactly.

I also ran Shanker's C++ test, then fed his max-pool and pool-and-concatenate functions the actual numbers that went into pooling during the YOLO run. Both C++ outputs matched PyTorch exactly. The full C++ SPPF block still needs its two convolution calls connected. We also still need to compare the convolution and C2PSA kernels against the saved Python outputs when the kernels are ready.

## Where to find things

- `results/model_architecture.csv` has the module names and tensor shapes.
- `results/layer_compute_analysis.csv` and `results/expensive_layers_ranking.csv` have the arithmetic counts, memory estimates, and rankings. Filter for `fused_predictor` to see the graph used by the normal predictor. The original checkpoint is also included because that's where the reference tensors came from.
- `results/cpu_benchmark.csv` has the laptop timings. `results/validation.json` has the comparison errors.
- `generated_reference/320/` has the test inputs, expected outputs, weights, and a `metadata.json` file for each case. Activations are little-endian FP32 in NCHW order. Convolution weights use OIHW order. Each convolution case includes the original weights and batch-normalization values, plus weights and bias with batch normalization already folded in.

## Run it again

From the repo root, with the packages in `yolov26_fpga_project/reference/requirements.txt` installed:

```sh
python yolov26_fpga_project/analysis/analyze_model.py --output /tmp/yolo26-analysis
python yolov26_fpga_project/analysis/export_reference.py --output /tmp/yolo26-reference
```

To check a kernel, pass its reference folder and the output file from C++ or HLS to `compare_outputs.py`. For example:

```sh
python yolov26_fpga_project/analysis/compare_outputs.py \
  /tmp/yolo26-reference/320/backbone_conv /path/to/kernel_output.f32
```

The script reports maximum and mean absolute error. You can set the tolerances with `--atol` and `--rtol`. To reproduce the SPPF C++ check, compile `analysis/sppf_reference_driver.cpp` with Shanker's `sppf.cpp` and add his `sppf_block/` folder to the include path. Pass the driver `pool_input.f32` and two output paths. Compare those files with `--tensor max_pool_output` and `--tensor pool_concat_output`, respectively, using zero tolerance.
