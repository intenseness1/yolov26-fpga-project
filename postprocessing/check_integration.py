"""Feed live YOLO26n-seg head outputs through both native C++ mask stages."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils import ops

from generate_vectors import CANVAS, VERSION, capture_image, find_checkpoint, make_masks, real_images


@torch.inference_mode()
def check_image(model, image, library):
    prototypes, detections, _ = capture_image(model, image)
    if prototypes.dtype != torch.float32 or detections.dtype != torch.float32:
        raise RuntimeError("The kernel interfaces require FP32 prototypes and selected rows")
    count = detections.shape[0]
    packed_prototypes = np.ascontiguousarray(prototypes.cpu().numpy())
    boxes = np.ascontiguousarray(detections[:, :4].cpu().numpy())
    coefficients = np.ascontiguousarray(detections[:, 6:].cpu().numpy())
    logits = np.empty((count, 80, 80), dtype=np.float32)
    masks = np.empty((count, *CANVAS), dtype=np.uint8)
    expected_logits = (detections[:, 6:] @ prototypes.flatten(1)).reshape(count, 80, 80)
    expected_masks = make_masks(prototypes, detections[:, 6:], detections[:, :4]).cpu().numpy()

    fp32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    uint8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    for suffix in ("", "_optimized"):
        gemm = getattr(library, "mask_proto_gemm" + suffix)
        upsample = getattr(library, "mask_upsample_bin" + suffix)
        gemm.argtypes = [fp32, fp32, fp32, ctypes.c_int]
        upsample.argtypes = [fp32, fp32, uint8, ctypes.c_int]
        gemm.restype = upsample.restype = ctypes.c_int
        if gemm(packed_prototypes, coefficients, logits, count) != 0:
            raise RuntimeError("GEMM rejected the selected detections")
        if upsample(logits, boxes, masks, count) != 0:
            raise RuntimeError("Upsample rejected the selected detections")
        np.testing.assert_allclose(logits, expected_logits.cpu().numpy(), rtol=2e-5, atol=2e-5)
        np.testing.assert_array_equal(masks, expected_masks)

    keep = masks.any(axis=(1, 2))
    original_boxes = ops.scale_boxes(CANVAS, detections[keep, :4].clone(), image.shape[:2])
    return {
        "detections": int(count),
        "nonempty_masks": int(keep.sum()),
        "original_image_boxes": original_boxes.tolist(),
        "buffers_bytes": {
            "prototypes": packed_prototypes.nbytes, "coefficients": coefficients.nbytes,
            "canvas_boxes": boxes.nbytes, "logits": logits.nbytes, "masks": masks.nbytes,
        },
        "baseline_and_optimized": "PASS",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    checkpoint = find_checkpoint(args.checkpoint)
    if checkpoint is None or ultralytics.__version__ != VERSION:
        parser.error(f"This test requires the repository checkpoint and Ultralytics {VERSION}")

    here = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="yolo26-host-integration-") as temporary:
        library = Path(temporary) / "mask_kernels.so"
        subprocess.run(
            [os.environ.get("CXX", "c++"), "-std=c++14", "-O2", "-ffp-contract=off",
             "-shared", "-fPIC", str(here / "mask_proto_gemm.cpp"),
             str(here / "mask_upsample_bin.cpp"), "-o", str(library)],
            check=True,
        )
        kernels = ctypes.CDLL(str(library))
        model = YOLO(str(checkpoint))
        images = list(real_images([]))
        images.append(("blank", np.zeros((320, 320, 3), dtype=np.uint8), "synthetic"))
        results = {}
        for name, image, _ in images:
            results[name] = check_image(model, image, kernels)
        if results["blank"]["detections"] != 0:
            raise RuntimeError("The blank-image fixture did not exercise K=0")
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
