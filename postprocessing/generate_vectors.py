#!/usr/bin/env python3
"""Capture YOLO26n-seg tensors and generate golden mask post-processing vectors."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils import ASSETS, nms, ops
from ultralytics.utils.patches import imread


VERSION = "8.4.202"
CANVAS = (320, 320)
PROTO_SHAPE = (32, 80, 80)
HEAD_SHAPE = (1, 116, 2100)
MAX_DETECTIONS = 300
REPO_CHECKPOINT = Path("yolov26_fpga_project/reference/outputs/yolo26n-seg.pt")


def find_checkpoint(explicit_path):
    if explicit_path is not None:
        return explicit_path if explicit_path.is_file() else None

    search_roots = (Path.cwd(), *Path(__file__).resolve().parents)
    for root in search_roots:
        candidate = root / REPO_CHECKPOINT
        if candidate.is_file():
            return candidate
    return None


def write_tensor(path, tensor, dtype):
    np.ascontiguousarray(tensor.cpu().numpy(), dtype=dtype).tofile(path)


def make_masks(prototypes, coefficients, boxes):
    return ops.process_mask(prototypes, coefficients, boxes, CANVAS, upsample=True)


def write_case(output, name, prototypes, coefficients, boxes, detections=None):
    case_dir = output / name
    case_dir.mkdir(exist_ok=True)
    count = coefficients.shape[0]
    logits = (coefficients @ prototypes.flatten(1)).view(count, *PROTO_SHAPE[1:])
    masks = make_masks(prototypes, coefficients, boxes)
    write_tensor(case_dir / "prototypes.f32", prototypes, "<f4")
    write_tensor(case_dir / "coefficients.f32", coefficients, "<f4")
    write_tensor(case_dir / "boxes.f32", boxes, "<f4")
    write_tensor(case_dir / "logits.f32", logits, "<f4")
    write_tensor(case_dir / "masks.u8", masks, "u1")
    if detections is not None:
        write_tensor(case_dir / "detections.f32", detections, "<f4")
    return count


def capture_image(model, image):
    result = model.predict(
        source=image,
        imgsz=CANVAS[0],
        rect=False,
        device="cpu",
        max_det=MAX_DETECTIONS,
        save=False,
        verbose=False,
    )[0]
    predictor = model.predictor
    input_tensor = predictor.preprocess([image])
    (head, proto_batch), _ = predictor.inference(input_tensor)
    if (
        tuple(input_tensor.shape) != (1, 3, *CANVAS)
        or tuple(head.shape) != HEAD_SHAPE
        or tuple(proto_batch.shape) != (1, *PROTO_SHAPE)
        or predictor.model.end2end
    ):
        raise RuntimeError("Checkpoint output does not match the 320 × 320 YOLO26n-seg reference head.")

    args = predictor.args
    detections = nms.non_max_suppression(
        head,
        args.conf,
        args.iou,
        args.classes,
        args.agnostic_nms,
        max_det=args.max_det,
        nc=len(predictor.model.names),
        end2end=predictor.model.end2end,
    )[0]
    prototypes = proto_batch[0]
    boxes = detections[:, :4]
    coefficients = detections[:, 6:]
    masks = make_masks(prototypes, coefficients, boxes)
    keep = masks.amax(dim=(-2, -1)) > 0
    originals = detections[:, :6].clone()
    originals[:, :4] = ops.scale_boxes(CANVAS, originals[:, :4], image.shape[:2])
    torch.testing.assert_close(originals[keep], result.boxes.data, rtol=0, atol=0)
    if result.masks is None:
        if result.boxes.data.shape[0] != 0 or masks.shape[0] != 0:
            raise RuntimeError("The reference omitted masks even though NMS kept detections.")
    else:
        torch.testing.assert_close(masks[keep], result.masks.data, rtol=0, atol=0)

    info = {
        "source_height_width": list(image.shape[:2]),
        "conf": args.conf,
        "iou": args.iou,
        "nonempty_masks": int(keep.sum()),
    }
    return prototypes, detections, info


def real_images(image_paths):
    if not image_paths:
        bus = imread(ASSETS / "bus.jpg")
        if bus is None:
            raise RuntimeError("The installed Ultralytics package is missing assets/bus.jpg.")
        yield "bus", bus, "Ultralytics assets/bus.jpg"
        # 807 × 1080 becomes 239 × 320, with left/right padding of 40/41 pixels.
        yield "bus_odd_padding", np.ascontiguousarray(bus[:, :807]), "bus.jpg with the rightmost 3 columns removed"
        return

    for i, path in enumerate(image_paths):
        image = imread(path)
        if image is None:
            raise RuntimeError(f"Could not read input image {path}.")
        stem = re.sub(r"[^a-z0-9_-]+", "_", path.stem.lower()).strip("_")
        yield f"image_{i + 1}_{stem or 'input'}", image, path.name


def synthetic_cases():
    prototypes = torch.zeros(PROTO_SHAPE, dtype=torch.float32)
    yield "empty", prototypes, torch.empty((0, 32)), torch.empty((0, 4))

    # Positive logits make the crop geometry visible, including empty and clipped boxes.
    prototypes = prototypes.clone()
    prototypes[0].fill_(1.0)
    boxes = torch.tensor(
        [
            [10.25, 20.75, 301.50, 290.25],
            [-4.50, -1.50, 2.50, 3.75],
            [317.25, 318.75, 320.50, 321.00],
            [79.75, 80.75, 80.25, 81.25],
            [110.00, 120.00, 110.00, 121.00],
            [-6.00, 140.00, -1.00, 146.50],
        ],
        dtype=torch.float32,
    )
    coefficients = torch.zeros((len(boxes), 32), dtype=torch.float32)
    coefficients[:, 0] = 1
    yield "fractional_crop", prototypes, coefficients, boxes

    # Dyadic inputs create reproducible cancellation, strict zeroes, and near-zero signs.
    row = torch.arange(PROTO_SHAPE[1]).view(-1, 1)
    col = torch.arange(PROTO_SHAPE[2]).view(1, -1)
    prototypes = ((row + col + torch.arange(32).view(-1, 1, 1)) % 17 - 8).float() / 16
    prototypes[0] = torch.where((row + col) % 2 == 0, 2**-19, -(2**-19))
    prototypes[1] = prototypes[0]
    prototypes[2].fill_(2**-20)
    coefficients = torch.zeros((6, 32), dtype=torch.float32)
    coefficients[0, 0] = 1
    coefficients[1, :2] = torch.tensor([1, -1])
    coefficients[2, 2] = 1
    coefficients[3, 2] = -1
    coefficients[4] = (torch.arange(32) % 7 - 3).float() / 4
    boxes = torch.tensor([0, 0, CANVAS[1], CANVAS[0]], dtype=torch.float32).repeat(len(coefficients), 1)
    yield "signed_thresholds", prototypes, coefficients, boxes


@torch.inference_mode()
def generate(output, checkpoint, image_paths):
    output.mkdir(parents=True, exist_ok=True)
    model = YOLO(checkpoint)
    case_counts = {}
    real_metadata = {}

    for name, image, source in real_images(image_paths):
        prototypes, detections, info = capture_image(model, image)
        case_counts[name] = write_case(output, name, prototypes, detections[:, 6:], detections[:, :4], detections)
        real_metadata[name] = {"source": source, **info}
        if name == "bus":
            if len(detections) < 2:
                raise RuntimeError("The default bus fixture must contain multiple detections.")
            one = detections[:1]
            case_counts["bus_one"] = write_case(output, "bus_one", prototypes, one[:, 6:], one[:, :4], one)
            real_metadata["bus_one"] = {"derived_from": "bus", "row": 0}

    for name, prototypes, coefficients, boxes in synthetic_cases():
        case_counts[name] = write_case(output, name, prototypes, coefficients, boxes)

    manifest = "".join(f"{name}\t{count}\n" for name, count in case_counts.items())
    (output / "manifest.tsv").write_text(manifest, encoding="utf-8")
    checkpoint_digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    metadata = {
        "ultralytics": ultralytics.__version__,
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": checkpoint_digest,
        "canvas_height_width": CANVAS,
        "prototype_shape": PROTO_SHAPE,
        "head_shape": HEAD_SHAPE,
        "detections_format": "canvas xyxy, score, class id, 32 mask coefficients",
        "case_counts_before_empty_mask_filtering": case_counts,
        "captured_images": real_metadata,
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {len(case_counts)} cases to {output}.")
    print("Real-image reference checks matched predict() boxes and masks exactly.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Path to the pinned YOLO26n-seg .pt checkpoint.")
    parser.add_argument("--image", action="extend", nargs="+", type=Path, default=[], help="Replace the default bus images.")
    args = parser.parse_args()

    if ultralytics.__version__ != VERSION:
        parser.error(f"Install requirements.txt to use Ultralytics {VERSION}.")
    checkpoint = find_checkpoint(args.checkpoint)
    if checkpoint is None:
        parser.error("YOLO26n-seg checkpoint missing. Pass --checkpoint PATH to the pretrained .pt file.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    generate(args.output_dir, checkpoint, args.image)


if __name__ == "__main__":
    main()
