"""Shared inputs and output helpers for the YOLO26n-seg analysis."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

ANALYSIS_DIR = Path(__file__).resolve().parent
REFERENCE_DIR = ANALYSIS_DIR.parent / "yolov26_fpga_project" / "reference"
OFFICIAL_SHA256 = "361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f"


def input_arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--checkpoint", type=Path,
                        default=REFERENCE_DIR / "outputs/yolo26n-seg.pt")
    parser.add_argument("--image", type=Path, default=REFERENCE_DIR / "examples/bus.jpg")
    parser.add_argument("--sizes", type=int, nargs="+", default=[320])
    parser.add_argument("--threads", type=int, default=4)
    return parser


def load_inputs(args):
    if args.threads < 1 or any(size < 32 or size % 32 for size in args.sizes):
        raise SystemExit("Use at least one thread and positive input sizes divisible by 32.")
    if len(set(args.sizes)) != len(args.sizes):
        raise SystemExit("Specify each input size once.")
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint is missing: {args.checkpoint}")
    digest = sha256(args.checkpoint)
    if digest != OFFICIAL_SHA256:
        raise SystemExit(f"Checkpoint does not match the official YOLO26n-seg SHA-256: {digest}")
    if not args.image.is_file() or (image := cv2.imread(str(args.image))) is None:
        raise SystemExit(f"Cannot read image: {args.image}")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    model = YOLO(str(args.checkpoint)).model.cpu().float().eval()
    head = model.model[-1]
    if (model.__class__.__name__, model.yaml.get("yaml_file"), model.yaml.get("scale"),
            head.__class__.__name__, head.nc) != (
                "SegmentationModel", "yolo26n-seg.yaml", "n", "Segment26", 80):
        raise SystemExit("Unexpected checkpoint architecture.")
    metadata = {
        "checkpoint": args.checkpoint.name,
        "checkpoint_sha256": digest,
        "image": args.image.name,
        "image_sha256": sha256(args.image),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "opencv": cv2.__version__,
        "architecture": model.yaml["yaml_file"],
        "classes": head.nc,
        "checkpoint_yaml_end2end": model.yaml.get("end2end"),
        "runtime_end2end": model.end2end,
        "one_to_one_head_present": getattr(head, "one2one_cv2", None) is not None,
        "fused": model.is_fused(),
        "device": "cpu",
        "dtype": "float32",
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
    }
    return model, image, metadata


def prepare_image(image, size):
    bgr = LetterBox(new_shape=(size, size), auto=False)(image=image)
    rgb_chw = bgr[:, :, ::-1].transpose(2, 0, 1).copy()
    return torch.from_numpy(rgb_chw).unsqueeze(0).float().div_(255)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")
