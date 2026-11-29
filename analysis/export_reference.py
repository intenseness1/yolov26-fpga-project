"""Capture original YOLO26n-seg activations and export C++-ready FP32 tensors."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_weights
from ultralytics.nn.modules import Attention, Conv

from common import ANALYSIS_DIR, input_arguments, load_inputs, prepare_image, write_json

SELECTED = {
    "backbone_conv": "model.5",
    "proto_conv": "model.23.proto.cv2",
    "sppf": "model.9",
    "c2psa": "model.10",
    "attention": "model.10.m.0.attn",
}


def array(tensor):
    return np.array(tensor.detach().cpu().numpy(), dtype="<f4", order="C", copy=True)


def save_case(directory, source, arrays, convolutions=None, details=None):
    directory.mkdir(parents=True)
    tensors = {}
    for name, (tensor, layout) in arrays.items():
        filename = f"{name}.f32"
        tensor.tofile(directory / filename)
        tensors[name] = {"file": filename, "shape": list(tensor.shape), "layout": layout}
    write_json(directory / "metadata.json", {
        "source_module": source, "dtype": "float32", "byte_order": "little",
        "storage_order": "C", "tensors": tensors, "convolutions": convolutions or {},
        "details": details or {},
    })


def capture(model, input_tensor):
    paths = {**SELECTED, "sppf_max_pool": "model.9.m", "sppf_cv2": "model.9.cv2"}
    inputs, outputs = {}, {}

    def pre_hook(name):
        def hook(module, args):
            if name not in inputs:
                inputs[name] = array(args[0])
        return hook

    def post_hook(name):
        def hook(module, args, output):
            if name not in outputs:
                outputs[name] = array(output)
        return hook

    with ExitStack() as stack:
        for name, path in paths.items():
            module = model.get_submodule(path)
            stack.callback(module.register_forward_pre_hook(pre_hook(name)).remove)
            stack.callback(module.register_forward_hook(post_hook(name)).remove)
        model(input_tensor)
    return inputs, outputs


def export_parameters(module, case_arrays):
    convolutions = {}
    for name, child in module.named_modules():
        if not isinstance(child, Conv):
            continue
        prefix = name or "conv"
        conv, bn = child.conv, child.bn
        assert isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d)
        folded_weight, folded_bias = fuse_conv_bn_weights(
            conv.weight, conv.bias, bn.running_mean, bn.running_var, bn.eps, bn.weight, bn.bias,
        )
        state = {
            "raw_weight": (conv.weight, "OIHW"),
            "bn_scale": (bn.weight, "C"),
            "bn_bias": (bn.bias, "C"),
            "bn_mean": (bn.running_mean, "C"),
            "bn_variance": (bn.running_var, "C"),
            "folded_weight": (folded_weight, "OIHW"),
            "folded_bias": (folded_bias, "C"),
        }
        if conv.bias is not None:
            state["raw_bias"] = (conv.bias, "C")
        for key, (tensor, layout) in state.items():
            case_arrays[f"{prefix}.{key}"] = (array(tensor), layout)
        convolutions[prefix] = {
            "weight_tensor_prefix": prefix, "in_channels": conv.in_channels,
            "out_channels": conv.out_channels, "groups": conv.groups,
            "kernel": conv.kernel_size, "stride": conv.stride, "padding": conv.padding,
            "padding_mode": conv.padding_mode, "dilation": conv.dilation,
            "activation_after_normalization": type(child.act).__name__,
            "bn_epsilon": bn.eps, "raw_has_bias": conv.bias is not None,
        }
    return convolutions


def attention_details(module):
    return {
        "heads": module.num_heads, "key_dim_per_head": module.key_dim,
        "value_dim_per_head": module.head_dim, "query_scale": module.scale,
        "qkv_order_per_head": ["query", "key", "value"], "token_order": "row-major H,W",
        "softmax_axis": "key tokens",
    }


def case_details(name, module):
    if name == "sppf":
        return {
            "pool": {"kernel": module.m.kernel_size, "stride": module.m.stride,
                     "padding": module.m.padding, "dilation": module.m.dilation,
                     "padding_value": "-infinity", "iterations": module.n},
            "concat_axis": 1,
            "concat_order": ["projection", "pool 1", "pool 2", "pool 3"],
            "residual_add": module.add,
        }
    if name == "c2psa":
        return {
            "split_channels": [module.c, module.c],
            "concat_order": ["bypass", "processed"],
            "blocks": [{"path": path, "residual_add": block.add,
                        "attention": attention_details(block.attn)}
                       for path, block in module.m.named_children()],
        }
    if isinstance(module, Attention):
        return attention_details(module)
    return {}


@torch.inference_mode()
def main():
    parser = input_arguments(__doc__)
    parser.add_argument("--output", type=Path, default=ANALYSIS_DIR / "generated_reference")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output directory. Already exists: {args.output}")
    model, image, metadata = load_inputs(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="reference-", dir=args.output.parent) as temp:
        staging = Path(temp) / "data"
        for size in args.sizes:
            input_tensor = prepare_image(image, size)
            inputs, outputs = capture(model, input_tensor)
            base = staging / str(size)
            save_case(base / "model_input", "model input", {"input": (array(input_tensor), "NCHW")})
            for name, path in SELECTED.items():
                module = model.get_submodule(path)
                arrays = {"input": (inputs[name], "NCHW"), "output": (outputs[name], "NCHW")}
                if name == "sppf":
                    arrays.update({
                        "pool_input": (inputs["sppf_max_pool"], "NCHW"),
                        "max_pool_output": (outputs["sppf_max_pool"], "NCHW"),
                        "pool_concat_output": (inputs["sppf_cv2"], "NCHW"),
                    })
                convolutions = export_parameters(module, arrays)
                save_case(base / name, path, arrays, convolutions, case_details(name, module))
            print(f"Captured reference tensors at {size} × {size}", flush=True)
        write_json(staging / "manifest.json", {**metadata, "sizes": args.sizes, "modules": SELECTED,
                                               "preprocessing": "square letterbox, RGB, divide by 255"})
        args.output.mkdir(exist_ok=False)
        try:
            staging.replace(args.output)
        except OSError:
            args.output.rmdir()
            raise


if __name__ == "__main__":
    main()
