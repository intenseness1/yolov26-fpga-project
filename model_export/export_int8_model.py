"""Offline INT8 calibration, BN/ZP folding, LUT generation, and DDR4 weight
packing for YOLO26n-seg (320x320) targeting the KR260 FPGA accelerator.

Produces:
  - weights_1x1_ddr.bin : 256-bit AXI-packed INT8 weights for Conv 1x1 & Deconv 2x2
  - bias_folded.bin     : Per-channel int32 biases (BatchNorm + input zero-point folded)
  - requant_m.bin       : Per-channel uint16 fixed-point requantization multipliers
  - requant_shift.bin   : Per-channel uint8 right-shift amounts
  - silu_luts.bin       : Per-layer 1024-entry int8 quantized SiLU lookup tables
  - weights_3x3.bin     : Per-channel INT8 weights for 3x3 / depthwise conv layers
  - manifest.json       : Full per-layer shapes, scales, zero-points, and byte offsets
  - layer_configs.h     : Auto-generated C++ Conv1x1LayerCfg table for HLS/host tests
"""

import argparse
import hashlib
import json
import math
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_weights
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.nn.modules import Conv

REPO_ROOT = Path(__file__).resolve().parent.parent
OFFICIAL_SHA256 = "361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f"

OC_LANES = 16
IC_LANES = 16
SILU_LUT_SIZE = 1024
RES_LUT_SIZE = 256

# Final Segment26 / Proto26 1x1 projections that preserve Q6.10 (ap_fixed<16,6>) output
HEAD_FX16_SUFFIXES = (
    ".cv2.0.2", ".cv2.1.2", ".cv2.2.2",
    ".cv3.0.2", ".cv3.1.2", ".cv3.2.2",
    ".cv4.0.2", ".cv4.1.2", ".cv4.2.2",
    ".one2one_cv2.0.2", ".one2one_cv2.1.2", ".one2one_cv2.2.2",
    ".one2one_cv3.0.2", ".one2one_cv3.1.2", ".one2one_cv3.2.2",
    ".one2one_cv4.0.2", ".one2one_cv4.1.2", ".one2one_cv4.2.2",
    ".proto.cv3",
)


def default_reference_path(rel_path: str) -> Path:
    """Locate reference assets whether under repo root or yolov26_fpga_project/."""
    for base in (REPO_ROOT / "reference", REPO_ROOT / "yolov26_fpga_project" / "reference"):
        candidate = base / rel_path
        if candidate.exists():
            return candidate
    return REPO_ROOT / "reference" / rel_path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_image(image_path: Path, size: int) -> torch.Tensor:
    image = cv2.imread(str(image_path))
    if image is None:
        raise SystemExit(f"Cannot read image: {image_path}")
    bgr = LetterBox(new_shape=(size, size), auto=False)(image=image)
    rgb_chw = bgr[:, :, ::-1].transpose(2, 0, 1).copy()
    return torch.from_numpy(rgb_chw).unsqueeze(0).float().div_(255.0)


def collect_image_paths(paths):
    images = []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for p in paths:
        if p.is_dir():
            images.extend(sorted(x for x in p.iterdir() if x.suffix.lower() in exts))
        elif p.is_file():
            images.append(p)
        else:
            raise SystemExit(f"Calibration image/directory not found: {p}")
    if not images:
        raise SystemExit("No calibration images found.")
    return images


def load_model(checkpoint: Path, threads: int):
    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint is missing: {checkpoint}")
    digest = sha256(checkpoint)
    if digest != OFFICIAL_SHA256:
        raise SystemExit(f"Checkpoint SHA-256 mismatch: {digest}")

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    model = YOLO(str(checkpoint)).model.cpu().float().eval()
    head = model.model[-1]
    if (model.__class__.__name__, model.yaml.get("yaml_file"), model.yaml.get("scale"),
            head.__class__.__name__, head.nc) != (
                "SegmentationModel", "yolo26n-seg.yaml", "n", "Segment26", 80):
        raise SystemExit("Unexpected checkpoint architecture.")
    return model, digest


def compute_asym_qparams(vmin: float, vmax: float):
    """Per-tensor asymmetric INT8 quantization in [-128, 127] containing 0.0."""
    vmin = min(float(vmin), 0.0)
    vmax = max(float(vmax), 0.0)
    scale = max((vmax - vmin) / 255.0, 1e-8)
    zp = int(round(-vmin / scale)) - 128
    zp = max(-128, min(127, zp))
    return scale, zp


def quantize_weights_per_channel(w_fp32: np.ndarray):
    """Symmetric per-output-channel INT8 quantization (Z_w = 0, [-127, 127])."""
    oc = w_fp32.shape[0]
    flat = w_fp32.reshape(oc, -1)
    max_abs = np.max(np.abs(flat), axis=1)
    s_w = np.maximum(max_abs / 127.0, 1e-8).astype(np.float64)
    w_q = np.clip(np.round(flat / s_w[:, None]), -127, 127).astype(np.int8)
    return w_q.reshape(w_fp32.shape), s_w


def fold_zero_point_bias(b_fp32: np.ndarray, w_q: np.ndarray, s_x: float, z_x: int, s_w: np.ndarray):
    """Fold FP32 bias and input zero-point into int32 bias_folded[oc]."""
    oc = w_q.shape[0]
    w_sum = np.sum(w_q.reshape(oc, -1).astype(np.int64), axis=1)
    b_int = np.round(b_fp32.astype(np.float64) / (s_x * s_w)).astype(np.int64)
    return (b_int - int(z_x) * w_sum).astype(np.int32)


def quantize_multiplier_q16(m_eff: np.ndarray):
    """Convert per-channel float multipliers into (M_q16 in uint16, shift in uint8)."""
    m_q16 = np.zeros(len(m_eff), dtype=np.uint16)
    shifts = np.zeros(len(m_eff), dtype=np.uint8)
    for i, val in enumerate(m_eff):
        val = max(float(val), 1e-12)
        _, exp = math.frexp(val)
        shift = max(0, min(31, 16 - exp))
        scaled = int(round(val * (1 << shift)))
        if scaled >= 65536 and shift > 0:
            shift -= 1
            scaled = int(round(val * (1 << shift)))
        m_q16[i] = max(0, min(65535, scaled))
        shifts[i] = shift
    return m_q16, shifts


def build_silu_lut(s_pre_silu: float, s_out: float, z_out: int) -> np.ndarray:
    """Precompute 1024-entry int8 SiLU LUT mapping signed 10-bit [-512..511] -> int8."""
    idx = np.arange(SILU_LUT_SIZE, dtype=np.float64) - (SILU_LUT_SIZE // 2)
    x = idx * s_pre_silu
    y = x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    q = np.clip(np.round(y / s_out) + z_out, -128, 127).astype(np.int8)
    return q


def build_res_lut(s_res: float, z_res: int, s_out: float) -> np.ndarray:
    """Precompute 256-entry int16 residual rescale LUT mapping res_q [-128..127] -> output scale."""
    r = np.arange(RES_LUT_SIZE, dtype=np.float64) - (RES_LUT_SIZE // 2)
    delta = np.round((r - z_res) * (s_res / s_out))
    return np.clip(delta, -32768, 32767).astype(np.int16)


def pack_1x1_weights_ddr(w_q_2d: np.ndarray) -> bytes:
    """Pack [oc, ic] int8 weights into 256-bit DDR4 beats:
    [oc_tile = ceil(oc/16)][ic_blk = ceil(ic/16)][oc_lane = 0..15][ic_lane = 0..15].
    Each 16x16 block is 256 bytes (8 x 256-bit beats, 2 oc_lanes per beat).
    """
    oc, ic = w_q_2d.shape
    oc_pad = ((oc + OC_LANES - 1) // OC_LANES) * OC_LANES
    ic_pad = ((ic + IC_LANES - 1) // IC_LANES) * IC_LANES
    padded = np.zeros((oc_pad, ic_pad), dtype=np.int8)
    padded[:oc, :ic] = w_q_2d

    oc_tiles = oc_pad // OC_LANES
    ic_blks = ic_pad // IC_LANES
    # [oc_tiles, OC_LANES, ic_blks, IC_LANES] -> [oc_tiles, ic_blks, OC_LANES, IC_LANES]
    packed = padded.reshape(oc_tiles, OC_LANES, ic_blks, IC_LANES).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(packed, dtype=np.int8).tobytes()


def discover_layers(model: nn.Module):
    """Collect all Conv (Conv2d+BN+Act), standalone Conv2d, and ConvTranspose2d ops."""
    layers = []
    visited = set()
    for name, mod in model.named_modules():
        if isinstance(mod, Conv):
            layers.append((name, "conv_block", mod))
            visited.add(id(mod.conv))
        elif isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d)) and id(mod) not in visited:
            kind = "deconv2x2" if isinstance(mod, nn.ConvTranspose2d) else "conv_raw"
            layers.append((name, kind, mod))
    return layers


@torch.inference_mode()
def calibrate_model(model: nn.Module, layers, image_paths, size: int):
    """Run calibration images and track min/max ranges + spatial shapes per layer."""
    stats = {}

    def update_range(entry, key_min, key_max, tensor):
        t_min = float(tensor.min().item())
        t_max = float(tensor.max().item())
        entry[key_min] = min(entry[key_min], t_min) if key_min in entry else t_min
        entry[key_max] = max(entry[key_max], t_max) if key_max in entry else t_max

    with ExitStack() as stack:
        for name, kind, mod in layers:
            stats[name] = {"seen": False}

            def make_hook(layer_name, layer_kind):
                def hook(_m, args, output):
                    x = args[0]
                    e = stats[layer_name]
                    e["seen"] = True
                    e["in_shape"] = list(x.shape)
                    e["out_shape"] = list(output.shape)
                    update_range(e, "in_min", "in_max", x)
                    update_range(e, "out_min", "out_max", output)
                return hook

            stack.callback(mod.register_forward_hook(make_hook(name, kind)).remove)

            if kind == "conv_block" and isinstance(mod.act, nn.SiLU):
                def make_pre_act_hook(layer_name):
                    def hook(_m, _args, output):
                        update_range(stats[layer_name], "pre_min", "pre_max", output)
                    return hook
                stack.callback(mod.bn.register_forward_hook(make_pre_act_hook(name)).remove)

        for img_path in image_paths:
            inp = prepare_image(img_path, size)
            model(inp)

    return stats


def is_head_fx16(name: str) -> bool:
    return any(name.endswith(sfx) for sfx in HEAD_FX16_SUFFIXES)


def write_cpp_layer_configs(path: Path, configs):
    lines = [
        "#ifndef EXPORTED_LAYER_CONFIGS_H",
        "#define EXPORTED_LAYER_CONFIGS_H",
        "",
        '#include "../yolov26_fpga_project/gemm_engine/gemm_engine.h"',
        "",
        f"constexpr int EXPORTED_NUM_1X1_OPS = {len(configs)};",
        "",
        "static const Conv1x1LayerCfg EXPORTED_1X1_CFGS[EXPORTED_NUM_1X1_OPS] = {",
    ]
    for cfg in configs:
        lines.append(
            f"    {{ {cfg['mode_enum']}, {cfg['epi_enum']}, "
            f"{cfg['in_h']}, {cfg['in_w']}, {cfg['ic']}, {cfg['oc']}, "
            f"{cfg['weight_offset_256']}u, {cfg['param_offset']}u, "
            f"{cfg['out_zp']}, {'true' if cfg['use_res_add'] else 'false'}, "
            f"{'true' if cfg['is_unsigned_act'] else 'false'}, {cfg['deconv_phase']} }}, "
            f"// {cfg['name']}"
        )
    lines.extend(["};", "", "#endif // EXPORTED_LAYER_CONFIGS_H", ""])
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=default_reference_path("outputs/yolo26n-seg.pt"))
    parser.add_argument("--calib-images", type=Path, nargs="+", default=[default_reference_path("examples/bus.jpg")])
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "exported_int8")
    args = parser.parse_args()

    image_paths = collect_image_paths(args.calib_images)
    model, ckpt_sha = load_model(args.checkpoint, args.threads)
    layers = discover_layers(model)
    stats = calibrate_model(model, layers, image_paths, args.size)

    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    weights_1x1_chunks = []
    weights_3x3_chunks = []
    bias_list, m_list, shift_list = [], [], []
    silu_luts = []
    layer_records = []
    cpp_configs = []

    weight_offset_256 = 0
    weight_3x3_offset_bytes = 0
    param_offset = 0

    for name, kind, mod in layers:
        st = stats[name]
        if not st["seen"]:
            continue

        s_x, z_x = compute_asym_qparams(st["in_min"], st["in_max"])
        s_out, z_out = compute_asym_qparams(st["out_min"], st["out_max"])

        if kind == "conv_block":
            conv, bn = mod.conv, mod.bn
            w_t, b_t = fuse_conv_bn_weights(
                conv.weight, conv.bias, bn.running_mean, bn.running_var, bn.eps, bn.weight, bn.bias
            )
            w_fp32 = w_t.detach().cpu().numpy().astype(np.float32)
            b_fp32 = b_t.detach().cpu().numpy().astype(np.float32)
            has_silu = isinstance(mod.act, nn.SiLU)
            kernel = tuple(conv.kernel_size)
            stride = tuple(conv.stride)
            groups = conv.groups
        elif kind == "conv_raw":
            w_fp32 = mod.weight.detach().cpu().numpy().astype(np.float32)
            b_fp32 = (mod.bias.detach().cpu().numpy().astype(np.float32)
                      if mod.bias is not None else np.zeros(w_fp32.shape[0], dtype=np.float32))
            has_silu = False
            kernel = tuple(mod.kernel_size)
            stride = tuple(mod.stride)
            groups = mod.groups
        else:  # deconv2x2 (nn.ConvTranspose2d, weight shape [ic, oc, 2, 2])
            w_fp32 = mod.weight.detach().cpu().numpy().astype(np.float32)
            b_fp32 = (mod.bias.detach().cpu().numpy().astype(np.float32)
                      if mod.bias is not None else np.zeros(w_fp32.shape[1], dtype=np.float32))
            has_silu = False
            kernel = tuple(mod.kernel_size)
            stride = tuple(mod.stride)
            groups = mod.groups

        in_h, in_w = int(st["in_shape"][2]), int(st["in_shape"][3])
        out_h, out_w = int(st["out_shape"][2]), int(st["out_shape"][3])
        ic, oc = int(st["in_shape"][1]), int(st["out_shape"][1])

        # Determine epilogue mode & target scale
        if is_head_fx16(name) and not has_silu:
            epi_enum = "EPI_HEAD_FX16"
            s_target = 1.0 / 1024.0  # Q6.10 (ap_fixed<16,6>)
            silu_lut_idx = -1
        elif has_silu:
            epi_enum = "EPI_SILU_INT8"
            pre_abs = max(abs(st.get("pre_min", st["out_min"])), abs(st.get("pre_max", st["out_max"])), 1e-6)
            s_target = pre_abs / 511.0  # Map pre-SiLU range onto signed 10-bit [-512..511]
            silu_lut_idx = len(silu_luts)
            silu_luts.append(build_silu_lut(s_target, s_out, z_out))
        else:
            epi_enum = "EPI_LINEAR_INT8"
            s_target = s_out
            silu_lut_idx = -1

        if kind == "deconv2x2" and kernel == (2, 2) and stride == (2, 2):
            # Split [ic, oc, 2, 2] into 4 dense 1x1 [oc, ic] weight tensors (phases 0..3)
            for phase in range(4):
                dy, dx = (phase >> 1) & 1, phase & 1
                w_phase = w_fp32[:, :, dy, dx].T.copy()  # [oc, ic]
                w_q, s_w = quantize_weights_per_channel(w_phase)
                b_q = fold_zero_point_bias(b_fp32, w_q, s_x, z_x, s_w)
                m_q16, shifts = quantize_multiplier_q16((s_x * s_w) / s_target)
                packed = pack_1x1_weights_ddr(w_q)

                rec = {
                    "name": f"{name}.phase{phase}",
                    "engine": "gemm_1x1",
                    "mode_enum": "MODE_DECONV2X2",
                    "epi_enum": epi_enum,
                    "in_h": in_h, "in_w": in_w, "out_h": out_h, "out_w": out_w,
                    "ic": ic, "oc": oc, "deconv_phase": phase,
                    "weight_offset_256": weight_offset_256,
                    "param_offset": param_offset,
                    "in_scale": s_x, "in_zp": z_x, "out_scale": s_out, "out_zp": z_out,
                    "silu_lut_idx": silu_lut_idx,
                    "use_res_add": False, "is_unsigned_act": False,
                }
                layer_records.append(rec)
                cpp_configs.append(rec)

                weights_1x1_chunks.append(packed)
                weight_offset_256 += len(packed) // 32
                bias_list.append(b_q)
                m_list.append(m_q16)
                shift_list.append(shifts)
                param_offset += oc
            continue

        # Standard Conv2d (1x1 dense goes to gemm_1x1; 3x3 / DWConv exported alongside)
        w_q, s_w = quantize_weights_per_channel(w_fp32)
        b_q = fold_zero_point_bias(b_fp32, w_q, s_x, z_x, s_w)
        m_q16, shifts = quantize_multiplier_q16((s_x * s_w) / s_target)

        if kernel == (1, 1) and groups == 1:
            packed = pack_1x1_weights_ddr(w_q.reshape(oc, ic))
            rec = {
                "name": name,
                "engine": "gemm_1x1",
                "mode_enum": "MODE_CONV1X1",
                "epi_enum": epi_enum,
                "in_h": in_h, "in_w": in_w, "out_h": out_h, "out_w": out_w,
                "ic": ic, "oc": oc, "deconv_phase": 0,
                "weight_offset_256": weight_offset_256,
                "param_offset": param_offset,
                "in_scale": s_x, "in_zp": z_x, "out_scale": s_out, "out_zp": z_out,
                "silu_lut_idx": silu_lut_idx,
                "use_res_add": False, "is_unsigned_act": False,
            }
            layer_records.append(rec)
            cpp_configs.append(rec)

            weights_1x1_chunks.append(packed)
            weight_offset_256 += len(packed) // 32
        else:
            raw_bytes = np.ascontiguousarray(w_q, dtype=np.int8).tobytes()
            layer_records.append({
                "name": name,
                "engine": "dwconv" if groups > 1 else "conv_3x3",
                "kernel": list(kernel), "stride": list(stride), "groups": groups,
                "epi_enum": epi_enum,
                "in_h": in_h, "in_w": in_w, "out_h": out_h, "out_w": out_w,
                "ic": ic, "oc": oc,
                "weight_offset_bytes": weight_3x3_offset_bytes,
                "weight_num_bytes": len(raw_bytes),
                "param_offset": param_offset,
                "in_scale": s_x, "in_zp": z_x, "out_scale": s_out, "out_zp": z_out,
                "silu_lut_idx": silu_lut_idx,
            })
            weights_3x3_chunks.append(raw_bytes)
            weight_3x3_offset_bytes += len(raw_bytes)

        bias_list.append(b_q)
        m_list.append(m_q16)
        shift_list.append(shifts)
        param_offset += oc

    # Write binary artifacts
    (out_dir / "weights_1x1_ddr.bin").write_bytes(b"".join(weights_1x1_chunks))
    (out_dir / "weights_3x3.bin").write_bytes(b"".join(weights_3x3_chunks))
    np.concatenate(bias_list).astype("<i4").tofile(out_dir / "bias_folded.bin")
    np.concatenate(m_list).astype("<u2").tofile(out_dir / "requant_m.bin")
    np.concatenate(shift_list).astype("u1").tofile(out_dir / "requant_shift.bin")
    if silu_luts:
        np.stack(silu_luts, axis=0).astype("i1").tofile(out_dir / "silu_luts.bin")

    write_cpp_layer_configs(out_dir / "layer_configs.h", cpp_configs)

    manifest = {
        "checkpoint": args.checkpoint.name,
        "checkpoint_sha256": ckpt_sha,
        "input_size": args.size,
        "calibration_images": [p.name for p in image_paths],
        "num_total_exported_layers": len(layer_records),
        "num_1x1_gemm_ops": len(cpp_configs),
        "weights_1x1_ddr_bytes": weight_offset_256 * 32,
        "weights_3x3_bytes": weight_3x3_offset_bytes,
        "total_param_channels": param_offset,
        "num_silu_luts": len(silu_luts),
        "layers": layer_records,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"Exported {len(layer_records)} layers ({len(cpp_configs)} 1x1/deconv GEMM ops) to {out_dir}")
    print(f"  weights_1x1_ddr.bin : {weight_offset_256 * 32:,} bytes ({weight_offset_256:,} x 256-bit words)")
    print(f"  weights_3x3.bin     : {weight_3x3_offset_bytes:,} bytes")
    print(f"  param channels      : {param_offset:,} | SiLU LUTs: {len(silu_luts)}")


if __name__ == "__main__":
    main()
