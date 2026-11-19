"""Compare C++ or HLS FP32 output with a tensor described by reference metadata."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def load_tensor(path, dtype, shape, *, allow_flat):
    size = math.prod(shape)
    if path.suffix == ".npy":
        data = np.load(path, allow_pickle=False)
    elif path.suffix in {".txt", ".csv"}:
        data = np.loadtxt(path, dtype=np.float64, delimiter="," if path.suffix == ".csv" else None)
        data = data.reshape(-1)
    else:
        if path.stat().st_size != size * dtype.itemsize:
            raise ValueError(f"{path}: expected {size * dtype.itemsize} bytes, found {path.stat().st_size}")
        data = np.fromfile(path, dtype=dtype)
    if data.shape == shape:
        return data
    if allow_flat and data.size == size and data.ndim <= 1:
        return data.reshape(shape)
    raise ValueError(f"{path}: expected shape {shape} or {size} flat values, found {data.shape}")


def compare(case, tensor_name, actual_path, atol, rtol):
    metadata = json.loads((case / "metadata.json").read_text())
    spec = metadata["tensors"][tensor_name]
    shape = tuple(spec["shape"])
    dtype = np.dtype("<f4")
    expected = load_tensor(case / spec["file"], dtype, shape, allow_flat=True).astype(np.float64)
    actual = load_tensor(actual_path, dtype, shape, allow_flat=True)
    if actual.dtype.kind not in "fiu":
        raise ValueError(f"{actual_path}: expected real numeric values, found {actual.dtype}")
    actual = actual.astype(np.float64)
    finite = np.isfinite(expected) & np.isfinite(actual)
    with np.errstate(invalid="ignore", over="ignore"):
        error = np.abs(actual - expected)
        passing = finite & np.isfinite(error) & (error <= atol + rtol * np.abs(expected))
    valid_errors = bool(finite.all() and np.isfinite(error).all())
    return {
        "reference": tensor_name, "shape": list(shape), "atol": atol, "rtol": rtol,
        "max_absolute_error": float(error.max()) if valid_errors else None,
        "mean_absolute_error": float(error.mean()) if valid_errors else None,
        "nonfinite_elements": int(finite.size - finite.sum()),
        "failing_elements": int(passing.size - passing.sum()), "passed": bool(passing.all()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="Reference folder containing metadata.json")
    parser.add_argument("actual", type=Path, help="Little-endian FP32 binary, .npy, .txt, or .csv")
    parser.add_argument("--tensor", default="output")
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    args = parser.parse_args()
    if any(value < 0 or not math.isfinite(value) for value in (args.atol, args.rtol)):
        parser.error("Tolerances must be finite and nonnegative.")
    try:
        result = compare(args.case, args.tensor, args.actual, args.atol, args.rtol)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Comparison error: {error}\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
