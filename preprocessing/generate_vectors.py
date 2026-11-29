"""Generate little-endian HLS test vectors using the pinned Ultralytics and NumPy references."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics.data.augment import LetterBox

HERE = Path(__file__).resolve().parent
IMAGES = HERE.parent / "yolov26_fpga_project/reference/examples"
GAIN_UNIT = 1 << 24
MAX_GAIN = 0x7FFFFFFF


def pack_bgr(image):
    b, g, r = np.moveaxis(image.astype("<u4"), -1, 0)
    return b | (g << 8) | (r << 16)


def rgb_chw(image):
    return np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))


def quant_gain(scale):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Scale must be finite and positive")
    unrounded = (GAIN_UNIT / 255) / float(scale)
    if not np.isfinite(unrounded):
        raise ValueError("Scale is outside the representable Q24 range")
    gain = round(unrounded)
    if not 1 <= gain <= MAX_GAIN:
        raise ValueError("Scale is outside the representable Q24 range")
    return gain


def letterbox_reference(image, size):
    transform = LetterBox(new_shape=(size, size), auto=False, scale_fill=False,
                          scaleup=True, center=True, padding_value=114, interpolation=cv2.INTER_LINEAR)
    params = transform.get_params({"img": image})
    height, width = image.shape[:2]
    inner_width, inner_height = params["new_unpad"]
    metadata = [width, height, inner_width, inner_height, params["left"], params["top"],
                params["right"], params["bottom"], size, max(width, height)]
    return transform(image=image), metadata


def quant_reference(image, gain, zero_point):
    # Float64 represents all possible p * gain_q24 products and powers-of-two divisions exactly.
    rgb = rgb_chw(image).astype(np.float64)
    return (np.rint(rgb * (gain / GAIN_UNIT)) + zero_point).clip(-128, 127).astype(np.int8)


def generate(directory, image_path, size, quick):
    directory.mkdir(parents=True, exist_ok=False)
    bus = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bus is None:
        raise ValueError(f"Cannot read sample image {image_path}")
    rng = np.random.default_rng(298)
    shapes = {
        "landscape_odd_pad": (197, 499),
        "portrait_odd_pad": (499, 197),
        "square_upscale": (113, 113),
        "square_identity": (size, size),
        "half_pixel_tie": (9, 1280),
        "thin_column": (1173, 1),
        "thin_row": (1, 1173),
        "single_pixel": (1, 1),
        "max_side": (1079, 1920),
        "max_height": (1920, 1079),
    }
    # Co-simulation uses two useful cases to keep sim time and staged files small.
    if quick:
        shapes = {k: shapes[k] for k in ("portrait_odd_pad",)}
    images = {"bus": bus, **{name: rng.integers(0, 256, (*shape, 3), dtype=np.uint8)
                            for name, shape in shapes.items()}}
    with (directory / "resize.txt").open("w") as index:
        for name, image in images.items():
            letterboxed, metadata = letterbox_reference(image, size)
            pack_bgr(image).tofile(directory / f"{name}.input")
            pack_bgr(letterboxed).tofile(directory / f"{name}.letterbox")
            np.asarray(metadata, dtype="<i4").tofile(directory / f"{name}.meta")
            print(name, image.shape[1], image.shape[0], file=index)

    # Every channel visits all 256 values, at different offsets to catch BGR/RGB swaps.
    values = np.arange(size * size, dtype=np.int32).reshape(size, size)
    ramp = np.stack((values % 256, (values + 73) % 256, (values + 167) % 256), axis=-1).astype(np.uint8)
    configs = [
        ("quant_bus", letterbox_reference(bus, size)[0], 1 / 255, -128),
        ("quant_ties", ramp, 2 / 255, -17),
        ("quant_saturation", ramp, 1 / (3 * 255), -128),
        ("quant_fractional", ramp, 0.00997, 13),
        ("quant_max_gain", ramp, GAIN_UNIT / (255 * MAX_GAIN), -128),
        ("quant_min_gain", ramp, GAIN_UNIT / 255, 127),
    ]
    if quick:
        configs = configs[:2]
    metadata = {}
    with (directory / "quant.txt").open("w") as index:
        for name, letterboxed, scale, zero_point in configs:
            gain = quant_gain(scale)
            pack_bgr(letterboxed).tofile(directory / f"{name}.input")
            expected = quant_reference(letterboxed, gain, zero_point)
            expected.tofile(directory / f"{name}.int8")
            requested = (np.rint(rgb_chw(letterboxed).astype(np.float64) / (255 * scale))
                         + zero_point).clip(-128, 127).astype(np.int8)
            metadata[name] = {"scale": scale, "gain_q24": gain, "zero_point": zero_point,
                              "q24_vs_requested_mismatches": int(np.count_nonzero(expected != requested))}
            print(name, gain, zero_point, file=index)
    (directory / "quant_settings.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--image", type=Path, default=IMAGES / "bus.jpg")
    parser.add_argument("--size", type=int, choices=(320, 640), default=320)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    generate(args.directory, args.image, args.size, args.quick)


if __name__ == "__main__":
    main()
