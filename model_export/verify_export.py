"""Sanity-check exported INT8 weights, folded biases, requant multipliers, and
SiLU LUTs against real PyTorch FP32 outputs on YOLO26n-seg (320x320)."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from export_int8_model import (
    IC_LANES,
    OC_LANES,
    SILU_LUT_SIZE,
    default_reference_path,
    load_model,
    prepare_image,
)


def unpack_1x1_weights_ddr(ddr_bytes: bytes, offset_256: int, oc: int, ic: int) -> np.ndarray:
    """Inverse of pack_1x1_weights_ddr: recover [oc, ic] int8 weight matrix."""
    oc_tiles = (oc + OC_LANES - 1) // OC_LANES
    ic_blks = (ic + IC_LANES - 1) // IC_LANES
    start = offset_256 * 32
    nbytes = oc_tiles * ic_blks * OC_LANES * IC_LANES
    packed = np.frombuffer(ddr_bytes[start:start + nbytes], dtype=np.int8)
    packed = packed.reshape(oc_tiles, ic_blks, OC_LANES, IC_LANES)
    unpacked = packed.transpose(0, 2, 1, 3).reshape(oc_tiles * OC_LANES, ic_blks * IC_LANES)
    return unpacked[:oc, :ic]


def simulate_int8_1x1(x_fp32: np.ndarray, w_q: np.ndarray, b_q: np.ndarray,
                      m_q16: np.ndarray, shifts: np.ndarray, rec: dict,
                      silu_luts: np.ndarray) -> np.ndarray:
    """Bit-exact NumPy simulation of conv1x1_gemm_engine + epilogue_int8.h."""
    s_x, z_x = rec["in_scale"], rec["in_zp"]
    x_q = np.clip(np.round(x_fp32 / s_x) + z_x, -128, 127).astype(np.int32)
    # x_q: [1, ic, H, W] -> [H*W, ic]
    _, ic, h, w = x_q.shape
    x_mat = x_q[0].reshape(ic, h * w).T  # [H*W, ic]
    acc = x_mat @ w_q.astype(np.int32).T + b_q[None, :]  # [H*W, oc]

    s = (shifts & 0x1F).astype(np.int64)
    scaled = acc.astype(np.int64) * m_q16.astype(np.int64)[None, :]
    round_bias = np.where(s > 0, np.left_shift(1, np.maximum(s - 1, 0)), 0)
    shifted = np.right_shift(scaled + round_bias[None, :], s[None, :]).astype(np.int32)

    epi = rec["epi_enum"]
    if epi == "EPI_HEAD_FX16":
        y_q = np.clip(shifted, -32768, 32767).astype(np.float64)
        y_deq = y_q / 1024.0
    elif epi == "EPI_SILU_INT8":
        lut = silu_luts[rec["silu_lut_idx"]]
        idx = np.clip(shifted + (SILU_LUT_SIZE // 2), 0, SILU_LUT_SIZE - 1)
        y_q = lut[idx].astype(np.float64)
        y_deq = (y_q - rec["out_zp"]) * rec["out_scale"]
    else:
        y_q = np.clip(shifted + rec["out_zp"], -128, 127).astype(np.float64)
        y_deq = (y_q - rec["out_zp"]) * rec["out_scale"]

    return y_deq.T.reshape(1, rec["oc"], h, w)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", type=Path, default=Path(__file__).resolve().parent / "exported_int8")
    parser.add_argument("--checkpoint", type=Path, default=default_reference_path("outputs/yolo26n-seg.pt"))
    parser.add_argument("--image", type=Path, default=default_reference_path("examples/bus.jpg"))
    parser.add_argument("--layers", nargs="+", default=[
        "model.9.cv1", "model.9.cv2", "model.16.cv1", "model.2.cv2", "model.23.proto.cv3",
    ])
    args = parser.parse_args()

    manifest = json.loads((args.export_dir / "manifest.json").read_text())
    ddr_bytes = (args.export_dir / "weights_1x1_ddr.bin").read_bytes()
    bias_all = np.fromfile(args.export_dir / "bias_folded.bin", dtype="<i4")
    m_all = np.fromfile(args.export_dir / "requant_m.bin", dtype="<u2")
    shift_all = np.fromfile(args.export_dir / "requant_shift.bin", dtype="u1")
    silu_luts = np.fromfile(args.export_dir / "silu_luts.bin", dtype="i1").reshape(-1, SILU_LUT_SIZE)

    by_name = {r["name"]: r for r in manifest["layers"]}
    model, _ = load_model(args.checkpoint, threads=4)

    captured = {}
    handles = []
    for lname in args.layers:
        mod = model.get_submodule(lname)
        def make_hook(name):
            def hook(_m, inp, out):
                captured[name] = (inp[0].detach().cpu().numpy(), out.detach().cpu().numpy())
            return hook
        handles.append(mod.register_forward_hook(make_hook(lname)))

    model(prepare_image(args.image, manifest["input_size"]))
    for h in handles:
        h.remove()

    print(f"Checking {len(args.layers)} exported 1x1 layers against PyTorch FP32:\n")
    for lname in args.layers:
        rec = by_name[lname]
        x_fp32, y_fp32 = captured[lname]
        oc, ic = rec["oc"], rec["ic"]
        p0 = rec["param_offset"]

        w_q = unpack_1x1_weights_ddr(ddr_bytes, rec["weight_offset_256"], oc, ic)
        y_sim = simulate_int8_1x1(
            x_fp32, w_q, bias_all[p0:p0 + oc], m_all[p0:p0 + oc], shift_all[p0:p0 + oc], rec, silu_luts
        )

        err = np.abs(y_sim - y_fp32)
        mae = float(err.mean())
        max_err = float(err.max())
        cos_sim = float(np.dot(y_sim.ravel(), y_fp32.ravel()) /
                        (np.linalg.norm(y_sim.ravel()) * np.linalg.norm(y_fp32.ravel()) + 1e-12))
        print(f"  {lname:22s} [{rec['epi_enum']:15s}]  MAE={mae:.5f}  MaxErr={max_err:.4f}  CosSim={cos_sim:.6f}")


if __name__ == "__main__":
    main()
