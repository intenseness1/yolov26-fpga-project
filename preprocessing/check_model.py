"""Compare bus predictions using Ultralytics and native preprocessing outputs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from generate_vectors import IMAGES, GAIN_UNIT


def unpack_bgr(path, size):
    packed = np.fromfile(path, dtype="<u4").reshape(size, size)
    return np.stack((packed & 255, (packed >> 8) & 255, (packed >> 16) & 255), axis=-1).astype(np.uint8)


def prediction_diff(expected, actual):
    first, second = expected.boxes.data.cpu(), actual.boxes.data.cpu()
    classes_agree = torch.equal(first[:, 5], second[:, 5])
    difference = {
        "reference_classes": first[:, 5].int().tolist(),
        "actual_classes": second[:, 5].int().tolist(),
        "same_classes_in_output_order": classes_agree,
    }
    if classes_agree and len(first):
        difference["max_box_coordinate_difference_px"] = (first[:, :4] - second[:, :4]).abs().max().item()
        difference["max_confidence_difference"] = (first[:, 4] - second[:, 4]).abs().max().item()
    if classes_agree and expected.masks is not None and actual.masks is not None:
        left, right = expected.masks.data.cpu().bool(), actual.masks.data.cpu().bool()
        intersection = (left & right).sum(dim=(1, 2))
        union = (left | right).sum(dim=(1, 2))
        difference["mask_iou_in_output_order"] = torch.where(union > 0, intersection / union, 1).tolist()
        difference["mask_pixels_differing_total"] = int((left != right).sum())
    return difference


@torch.inference_mode()
def check(work, image_path, checkpoint, size):
    original = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if original is None:
        raise ValueError(f"Cannot read sample image {image_path}")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    torch.set_num_threads(4)
    model = YOLO(str(checkpoint))
    reference = model.predict(source=original, imgsz=size, rect=False, device="cpu", verbose=False)[0]
    predictor = model.predictor
    reference_input = predictor.preprocess([original])
    if tuple(reference_input.shape) != (1, 3, size, size):
        raise ValueError(f"Unexpected model input: {tuple(reference_input.shape)}")

    label = "resize_optimized_vs_ultralytics"
    native_bgr = unpack_bgr(work / f"{label}.bgr", size)
    native_rgb = np.ascontiguousarray(native_bgr[:, :, ::-1].transpose(2, 0, 1))
    direct = torch.from_numpy(native_rgb).unsqueeze(0).float().div_(255)
    settings = json.loads((work / "vectors/quant_settings.json").read_text())["quant_bus"]
    signed = np.fromfile(work / f"{label}.int8", dtype=np.int8).reshape(1, 3, size, size)
    # Provisional gain=1 and zero point=-128 preserve all 256 byte levels.
    if settings["gain_q24"] != GAIN_UNIT or settings["zero_point"] != -128:
        raise ValueError("The bus fixture requires the provisional byte-preserving quantization")
    dequantized = (torch.from_numpy(signed).float() - settings["zero_point"]).div_(255)
    torch.testing.assert_close(dequantized, direct, rtol=0, atol=0)

    result = {
        "input_size": size, "image": image_path.name, "checkpoint": checkpoint.name,
        "input_max_abs_error": (dequantized - reference_input).abs().max().item(),
        "input_mean_abs_error": (dequantized - reference_input).abs().mean().item(),
        "input_values_differing": int((dequantized != reference_input).sum()),
        "dequantized_vs_native_float_exact": True,
    }
    output = predictor.inference(dequantized)
    actual = predictor.postprocess(output, dequantized, [original])[0]
    result["predictions"] = prediction_diff(reference, actual)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--image", type=Path, default=IMAGES / "bus.jpg")
    parser.add_argument("--checkpoint", type=Path, default=IMAGES.parent / "outputs/yolo26n-seg.pt")
    parser.add_argument("--size", type=int, choices=(320, 640), default=320)
    args = parser.parse_args()
    print(json.dumps(check(args.work, args.image, args.checkpoint, args.size), indent=2))


if __name__ == "__main__":
    main()
