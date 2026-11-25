#!/usr/bin/env python3
"""Run saved YOLO26 segmentation fixtures through the KR260 postprocessing pair."""

import argparse
import ctypes
import errno
import fcntl
import os
import platform
import struct
import sys
from dataclasses import dataclass
from pathlib import Path


CASES = (("empty", 0), ("bus_one", 1), ("bus", 5))
CANVAS = 320
MASK_BYTES = CANVAS * CANVAS
DEVICE = "/dev/kr260_postprocess"
REQUEST = struct.Struct("=QQQQIiii")
# Linux arm64 uses asm-generic _IOWR('Y', 0, struct kr260_postprocess_run).
RUN_IOCTL = (3 << 30) | (REQUEST.size << 16) | (ord("Y") << 8)
STAGES = ("request", "DMA", "GEMM", "upsample", "copy to userspace")


@dataclass(frozen=True)
class Fixture:
    name: str
    count: int
    prototypes: bytes
    coefficients: bytes
    boxes: bytes
    expected: bytes


def load_counts(vectors):
    counts = {}
    for row in (vectors / "manifest.tsv").read_text(encoding="utf-8").splitlines():
        name, count = row.split("\t")
        if name in counts:
            raise ValueError(f"duplicate fixture in manifest: {name}")
        counts[name] = int(count)
    return counts


def load_fixture(vectors, name, count):
    folder = vectors / name

    def read(name, size):
        data = (folder / name).read_bytes()
        if len(data) != size:
            raise ValueError(f"{folder / name}: expected {size} bytes, got {len(data)}")
        return data

    expected = read("masks.u8", MASK_BYTES * count)
    if expected.translate(None, b"\x00\x01"):
        raise ValueError(f"{folder / 'masks.u8'} contains a non-binary reference pixel")
    if count and 1 not in expected:
        raise ValueError(f"{folder / 'masks.u8'} contains no foreground pixels")
    return Fixture(name, count, read("prototypes.f32", 32 * 80 * 80 * 4),
                   read("coefficients.f32", 32 * 4 * count),
                   read("boxes.f32", 4 * 4 * count), expected)


def compare_masks(actual, expected):
    if len(actual) != len(expected):
        raise ValueError(f"expected {len(expected)} mask bytes, got {len(actual)}")
    if actual == expected:
        return
    for i, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            detection, pixel = divmod(i, MASK_BYTES)
            y, x = divmod(pixel, CANVAS)
            raise ValueError(
                f"first mismatch at detection={detection}, y={y}, x={x} "
                f"(byte {i}): got {got}, expected {want}"
            )


def run_on_device(fd, fixture):
    if fixture.count:
        prototypes = ctypes.create_string_buffer(fixture.prototypes, len(fixture.prototypes))
        coefficients = ctypes.create_string_buffer(fixture.coefficients, len(fixture.coefficients))
        boxes = ctypes.create_string_buffer(fixture.boxes, len(fixture.boxes))
        masks = ctypes.create_string_buffer(len(fixture.expected))
        pointers = tuple(ctypes.addressof(buf) for buf in (prototypes, coefficients, boxes, masks))
    else:
        pointers = (0, 0, 0, 0)

    request = bytearray(REQUEST.pack(*pointers, fixture.count, 0, 0, 0))
    fcntl.ioctl(fd, RUN_IOCTL, request)
    *_, result, stage, hw_status = REQUEST.unpack(request)
    if result:
        name = STAGES[stage] if 0 <= stage < len(STAGES) else f"stage {stage}"
        detail = f"{name}: {os.strerror(-result)} (errno={-result}, ap_return={hw_status})"
        if result in (-errno.ETIMEDOUT, -errno.ESHUTDOWN):
            detail += "; leave the overlay loaded and power cycle the board before retrying"
        raise RuntimeError(detail)
    return masks.raw if fixture.count else b""


def run_cases(vectors, backend=None):
    counts = load_counts(vectors)
    for name, count in CASES:
        if counts.get(name) != count:
            raise ValueError(f"expected {name} with K={count} in fixture manifest")
        fixture = load_fixture(vectors, name, count)
        try:
            if backend is None:
                print(f"FIXTURE OK {name} K={count}, {len(fixture.expected):,} reference bytes",
                      flush=True)
                continue
            print(f"RUN {name} K={count}", flush=True)
            compare_masks(backend(fixture), fixture.expected)
        except (OSError, RuntimeError, ValueError) as exc:
            raise RuntimeError(f"{name} K={count}: {exc}") from exc
        print(f"PASS {name} K={count}, {len(fixture.expected):,} matching mask bytes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vectors", type=Path, help="directory produced by generate_vectors.py")
    parser.add_argument("--fixtures-only", action="store_true", help="validate files without hardware")
    args = parser.parse_args()
    try:
        if args.fixtures_only:
            run_cases(args.vectors)
            return 0
        if sys.platform != "linux" or platform.machine() not in ("aarch64", "arm64"):
            raise RuntimeError("run the hardware test on KR260 ARM64 Linux, or use --fixtures-only")
        with open(DEVICE, "rb+", buffering=0) as device:
            run_cases(args.vectors, lambda fixture: run_on_device(device.fileno(), fixture))
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
