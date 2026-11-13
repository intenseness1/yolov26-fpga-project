"""Inventory modules, count eager inference operations and benchmark CPU inference."""

import json
from copy import deepcopy
import math
import platform
import statistics
import subprocess
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from common import ANALYSIS_DIR, input_arguments, load_inputs, prepare_image, write_csv, write_json


def tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from tensors(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from tensors(item)


def shapes(value):
    if isinstance(value, torch.Tensor):
        return list(value.shape)
    if isinstance(value, dict):
        return {key: shapes(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [shapes(item) for item in value]
    return value


def tensor_bytes(value):
    unique = {id(tensor): tensor for tensor in tensors(value)}
    return sum(tensor.nbytes for tensor in unique.values())


def direct_state(module, recurse):
    params = list(module.parameters(recurse=recurse))
    return {
        "parameters": sum(param.numel() for param in params),
        "parameter_bytes": sum(param.nbytes for param in params),
        "buffer_bytes": sum(buffer.nbytes for buffer in module.buffers(recurse=recurse)),
    }


def transposed_positions(x, y, weights, stride, padding, dilation):
    """Count non-cropped scatter positions in each spatial dimension."""
    totals = []
    for source, target, kernel, step, pad, rate in zip(
            x.shape[-2:], y.shape[-2:], weights.shape[-2:], stride, padding, dilation):
        totals.append(sum(
            0 <= index * step - pad + tap * rate < target
            for index in range(source) for tap in range(kernel)
        ))
    return math.prod(totals)


def pool_comparisons(args, output):
    x, kernel, stride, padding, dilation = args[:5]
    valid_taps = []
    for source, target, width, step, pad, rate in zip(
            x.shape[-2:], output.shape[-2:], kernel, stride, padding, dilation):
        valid_taps.append(sum(
            0 <= index * step - pad + tap * rate < source
            for index in range(target) for tap in range(width)
        ))
    return math.prod(x.shape[:-2]) * math.prod(valid_taps) - output.numel()


def operation_cost(name, args, output):
    macs = extra_flops = comparisons = 0
    coverage = "shape_or_data_movement"
    if name in {"conv2d", "conv_transpose2d", "convolution"}:
        x, weights, bias = args[:3]
        transposed = name == "conv_transpose2d" or (name == "convolution" and args[6])
        if transposed:
            stride, padding = args[3:5]
            dilation = args[5] if name == "convolution" else args[7] if len(args) > 7 else (1, 1)
            macs = (x.shape[0] * x.shape[1] * weights.shape[1]
                    * transposed_positions(x, output, weights, stride, padding, dilation))
        else:
            macs = output.numel() * math.prod(weights.shape[1:])
        extra_flops = output.numel() if bias is not None else 0
        coverage = "convolution_and_bias"
    elif name in {"matmul", "bmm", "mm"}:
        macs = output.numel() * args[0].shape[-1]
        coverage = "matrix_multiply"
    elif name in {"batch_norm", "_native_batch_norm_legit_no_training"}:
        y = output[0] if isinstance(output, tuple) else output
        extra_flops = 2 * y.numel()
        coverage = "equivalent_eval_affine"
    elif name in {"add", "sub", "mul", "div"}:
        if output.is_floating_point():
            extra_flops = output.numel()
        coverage = "elementwise"
    elif name == "max_pool2d":
        comparisons = pool_comparisons(args, output)
        coverage = "valid_window_comparisons"
    elif name in {"silu_", "silu", "sigmoid", "softmax", "_softmax"}:
        coverage = "nonlinear_uncounted"
    elif name not in {"cat", "view", "chunk", "transpose", "upsample_nearest2d", "split_with_sizes",
                      "reshape", "zeros", "unsqueeze", "detach", "expand", "permute", "arange",
                      "slice", "select", "empty", "clone", "copy_", "_unsafe_view", "stack",
                      "full", "contiguous", "alias", "squeeze"}:
        coverage = "uncounted"
    return macs, extra_flops, comparisons, coverage


class ModelTrace(TorchDispatchMode):
    """Record actual eager operator calls and their enclosing PyTorch modules."""

    def __init__(self, model, size, graph):
        self.modules = dict(model.named_modules())
        self.size = size
        self.graph = graph
        self.stack = []
        self.calls = Counter()
        self.module_shapes = {}
        self.operations = []
        self.hooks = ExitStack()

    def __enter__(self):
        for name, module in self.modules.items():
            self.hooks.callback(module.register_forward_pre_hook(self.enter_module(name)).remove)
            self.hooks.callback(module.register_forward_hook(self.exit_module(name)).remove)
        return super().__enter__()

    def __exit__(self, *exc):
        try:
            return super().__exit__(*exc)
        finally:
            self.hooks.close()

    def enter_module(self, name):
        def hook(module, args):
            self.stack.append(name)
            self.calls[name] += 1
        return hook

    def exit_module(self, name):
        def hook(module, args, output):
            self.module_shapes[name] = (
                json.dumps(shapes(args)), json.dumps(shapes(output)),
                tensor_bytes(args), tensor_bytes(output),
            )
            self.stack.pop()
        return hook

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        if not self.stack:
            return output
        name = str(func).split(".")[1]
        path = self.stack[-1]
        kwargs = kwargs or {}
        normalized = tuple(
            args[index] if index < len(args) else kwargs.get(arg.name, arg.default_value)
            for index, arg in enumerate(func._schema.arguments)
        )
        macs, extra, comparisons, coverage = operation_cost(name, normalized, output)
        groups = kernel = stride = padding = dilation = ""
        if name in {"conv2d", "conv_transpose2d", "convolution"}:
            parameters = sum(t.numel() for t in normalized[1:3] if t is not None)
            parameter_bytes = tensor_bytes(normalized[1:3])
            inputs = args[0]
            config = dict(zip((arg.name for arg in func._schema.arguments), normalized))
            groups = config["groups"]
            kernel = json.dumps(list(config["weight"].shape[-2:]))
            stride, padding, dilation = (json.dumps(config[key]) for key in ("stride", "padding", "dilation"))
        elif name in {"batch_norm", "_native_batch_norm_legit_no_training"}:
            parameters = sum(t.numel() for t in normalized[1:3] if t is not None)
            parameter_bytes = tensor_bytes(normalized[1:3])
            inputs = args[0]
        else:
            parameters = parameter_bytes = 0
            inputs = args
        self.operations.append({
            "size": self.size, "graph": self.graph, "scope": "operation", "path": path or "(model)",
            "operator_index": len(self.operations) + 1,
            "type": name, "calls": 1, "input_shapes": json.dumps(shapes(tuple(tensors(inputs)))),
            "output_shapes": json.dumps(shapes(output)), "macs": macs, "mac_flops": 2 * macs,
            "extra_flops": extra, "counted_flops": 2 * macs + extra,
            "pool_comparisons": comparisons, "parameters": parameters,
            "parameter_bytes": parameter_bytes, "buffer_bytes": "",
            "input_activation_bytes": tensor_bytes(inputs), "output_activation_bytes": tensor_bytes(output),
            "coverage": coverage, "kernel": kernel, "stride": stride, "padding": padding,
            "dilation": dilation, "groups": groups,
        })
        return output

    def rows(self):
        architecture = []
        compute = []
        fields = ("macs", "mac_flops", "extra_flops", "counted_flops", "pool_comparisons")
        totals = defaultdict(Counter)
        for op in self.operations:
            prefix = ".".join(op["path"].split(".")[:2])
            for field in fields:
                totals[prefix][field] += op[field]
        for path, module in self.modules.items():
            if not path:
                continue
            top_level = path.startswith("model.") and path.count(".") == 1
            scope = "top_level" if top_level else "internal"
            state = direct_state(module, recurse=top_level)
            if path in self.module_shapes:
                input_shapes, output_shapes, input_bytes, output_bytes = self.module_shapes[path]
            else:
                input_shapes = output_shapes = input_bytes = output_bytes = ""
            architecture.append({
                "size": self.size, "graph": self.graph, "scope": scope, "path": path,
                "type": type(module).__name__,
                "from": json.dumps(module.f) if top_level else "", "calls": self.calls[path],
                "input_shapes": input_shapes, "output_shapes": output_shapes,
                **state,
            })
            if top_level:
                compute.append({
                    "size": self.size, "graph": self.graph, "scope": scope, "path": path,
                "type": type(module).__name__,
                    "operator_index": "", "calls": self.calls[path], "input_shapes": input_shapes,
                    "output_shapes": output_shapes,
                    **{field: totals[path][field] for field in fields}, **state,
                    "input_activation_bytes": input_bytes, "output_activation_bytes": output_bytes,
                    "coverage": "inclusive_top_level", "kernel": "", "stride": "", "padding": "",
                    "dilation": "", "groups": "",
                })
        return architecture, compute + self.operations


def timing_stats(samples, size, scope, path, kind, warmups, threads, cpu):
    samples = [sample / 1_000_000 for sample in samples]
    return {
        "size": size, "scope": scope, "path": path, "type": kind, "device": "laptop CPU",
        "cpu": cpu, "threads": threads, "warmups": warmups, "repeats": len(samples),
        "median_ms": round(statistics.median(samples), 4), "mean_ms": round(statistics.mean(samples), 4),
        "min_ms": round(min(samples), 4), "max_ms": round(max(samples), 4),
        "p90_ms": round(statistics.quantiles(samples, n=10, method="inclusive")[8], 4),
    }


def benchmark(model, image, size, warmups, repeats, cpu):
    for _ in range(warmups):
        model(image)
    totals = []
    for _ in range(repeats):
        start = perf_counter_ns()
        model(image)
        totals.append(perf_counter_ns() - start)
    threads = torch.get_num_threads()
    rows = [timing_stats(totals, size, "forward", "(model)", type(model).__name__, warmups, threads, cpu)]
    starts = {}
    samples = defaultdict(list)

    def start_module(module, args):
        starts[module.i] = perf_counter_ns()

    def end_module(module, args, output):
        samples[module.i].append(perf_counter_ns() - starts[module.i])

    with ExitStack() as stack:
        for module in model.model:
            stack.callback(module.register_forward_pre_hook(start_module).remove)
            stack.callback(module.register_forward_hook(end_module).remove)
        for _ in range(warmups):
            model(image)
        samples.clear()
        for _ in range(repeats):
            model(image)
    for module in model.model:
        rows.append(timing_stats(samples[module.i], size, "top_level", f"model.{module.i}",
                                 type(module).__name__, warmups, threads, cpu))
    return rows


def cpu_name():
    if platform.system() == "Darwin":
        profile = subprocess.run(["system_profiler", "SPHardwareDataType"], text=True,
                                 capture_output=True, check=False).stdout
        for line in profile.splitlines():
            if line.strip().startswith(("Chip:", "Processor Name:")):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def rank_operations(rows):
    by_scope = {
        "top_level": [row for row in rows if row["scope"] == "top_level"],
        "convolution": [row for row in rows if row["coverage"] == "convolution_and_bias"],
        "operation": [row for row in rows if row["scope"] == "operation" and row["macs"]],
    }
    total = sum(row["macs"] for row in by_scope["top_level"])
    for scope, ranked in by_scope.items():
        ranked.sort(key=lambda row: -row["macs"])
        for rank, row in enumerate(ranked, 1):
            yield {
                "ranking": scope, "rank": rank, "share_of_model_macs_pct": round(row["macs"] * 100 / total, 4),
                **row,
            }


@torch.inference_mode()
def main():
    parser = input_arguments(__doc__)
    parser.add_argument("--output", type=Path, default=ANALYSIS_DIR / "results")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=25)
    args = parser.parse_args()
    if args.warmups < 1 or args.repeats < 2:
        parser.error("Use at least one warm-up and two repetitions.")
    model, image, metadata = load_inputs(args)
    cpu = cpu_name()
    metadata.update({"cpu": cpu, "platform": platform.platform(), "python": platform.python_version(),
                     "sizes": args.sizes, "warmups": args.warmups, "repeats": args.repeats,
                     "graphs": {}})
    fused = deepcopy(model).fuse(verbose=False)
    architecture, compute, rankings, timings = [], [], [], []
    for graph, network in (("checkpoint", model), ("fused_predictor", fused)):
        metadata["graphs"][graph] = {
            "parameters": sum(param.numel() for param in network.parameters()),
            "fused": network.is_fused(),
            "runtime_end2end": network.end2end,
            "one_to_one_head_present": getattr(network.model[-1], "one2one_cv2", None) is not None,
        }
        for size in args.sizes:
            input_tensor = prepare_image(image, size)
            timings.extend({"graph": graph, **row} for row in
                           benchmark(network, input_tensor, size, args.warmups, args.repeats, cpu))
            with ModelTrace(network, size, graph) as trace:
                network(input_tensor)
            modules, costs = trace.rows()
            architecture.extend(modules)
            compute.extend(costs)
            rankings.extend(rank_operations(costs))
            print(f"Completed {graph} at {size} × {size} on {cpu}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "model_architecture.csv", architecture)
    write_csv(args.output / "layer_compute_analysis.csv", compute)
    write_csv(args.output / "expensive_layers_ranking.csv", rankings)
    write_csv(args.output / "cpu_benchmark.csv", timings)
    write_json(args.output / "run_metadata.json", metadata)


if __name__ == "__main__":
    main()
