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
    parser.add_argument("--bundle-dir", type=Path, default=Path(__file__).resolve().parent / "yolo_top_bundle")
    parser.add_argument("--pack-only", action="store_true", help="Skip calibration and only pack yolo_top_bundle from --output")
    args = parser.parse_args()

    if args.pack_only:
        pack_yolo_top_bundle(args.output, args.bundle_dir)
        return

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

    pack_yolo_top_bundle(out_dir, args.bundle_dir)


# ============================================================================
# Unified yolo26n_seg_top DDR Bundle & Full L0-L23 Descriptor Schedule Packer
# ============================================================================

_OP_CONV3X3     = 0
_OP_CONV1X1     = 1
_OP_DECONV2X2   = 2
_OP_SPPF_POOL   = 3
_OP_DWCONV3X3   = 4
_OP_UPSAMPLE_2X = 5
_OP_UPSAMPLE_4X = 6
_OP_ELEM_ADD    = 7
_OP_PSABLOCK    = 8
_OP_CONCAT_COPY = 9

_EPI_MAP = {
    "EPI_LINEAR_INT8": 0,
    "EPI_SILU_INT8":   1,
    "EPI_HEAD_FX16":   2,
    "EPI_RAW_INT32":   3,
}

_YOLO_FLAG_RES_ADD = 0x01
_YOLO_OP_U32_WORDS = 18
_GEMM_BEATS_PER_BLK = 8
_ATTN_EXP_SIZE = 512


def _ceil_blks16(ch: int) -> int:
    return (ch + 15) // 16


def _quant_mul_shift(real_mult: float):
    if real_mult <= 0.0:
        return 0, 0
    shift = 0
    val = real_mult
    while val < 32768.0 and shift < 31:
        val *= 2.0
        shift += 1
    while val >= 65536.0 and shift > 0:
        val /= 2.0
        shift -= 1
    return max(1, min(65535, int(round(val)))), shift


def _pack_conv3x3_weights(raw_w: np.ndarray, oc: int, ic: int) -> bytes:
    w4 = raw_w.reshape(oc, ic, 9)
    ic_blks, oc_tiles = _ceil_blks16(ic), _ceil_blks16(oc)
    padded = np.zeros((oc_tiles * 16, ic_blks * 16, 9), dtype=np.int8)
    padded[:oc, :ic, :] = w4
    out = bytearray(oc_tiles * 9 * ic_blks * _GEMM_BEATS_PER_BLK * 32)
    pos = 0
    for ot in range(oc_tiles):
        for tap in range(9):
            for ib in range(ic_blks):
                for pair in range(_GEMM_BEATS_PER_BLK):
                    oc0 = ot * 16 + pair * 2
                    out[pos:pos + 16] = padded[oc0, ib * 16:(ib + 1) * 16, tap].tobytes()
                    out[pos + 16:pos + 32] = padded[oc0 + 1, ib * 16:(ib + 1) * 16, tap].tobytes()
                    pos += 32
    return bytes(out)


def _pack_dwconv_weights(raw_w: np.ndarray, ch: int) -> bytes:
    w = raw_w.reshape(ch, 9)
    c_blks = _ceil_blks16(ch)
    padded = np.zeros((c_blks * 16, 9), dtype=np.int8)
    padded[:ch, :] = w
    out = bytearray(c_blks * 9 * 16)
    pos = 0
    for cb in range(c_blks):
        for tap in range(9):
            out[pos:pos + 16] = padded[cb * 16:(cb + 1) * 16, tap].tobytes()
            pos += 16
    return bytes(out)


def _make_res_lut(src_scale: float, src_zp: int, dst_scale: float, dst_zp_add: int = 0) -> np.ndarray:
    q = np.arange(-128, 128, dtype=np.float64)
    vals = np.round((q - float(src_zp)) * (src_scale / max(dst_scale, 1e-12))) + float(dst_zp_add)
    return np.clip(vals, -32768, 32767).astype(np.int16)


def _pack_op_desc(
    op, epi_mode=1, stride=1, flags=0,
    in_h=0, in_w=0, out_h=0, out_w=0, ic=0, oc=0,
    in_zp=0, out_zp=0, src_pitch_w=0, dst_pitch_w=0, dst_ch_off_w=0,
    in_a_off=0, in_b_off=0, out_off=0,
    weight_off=0, param_off=0, silu_lut_off=0, res_lut_off=0,
    attn_nh=0, attn_kd=0, attn_hd=0,
    attn_sm_param=0, attn_exp_off=0, attn_av_param=0,
):
    w = [0] * _YOLO_OP_U32_WORDS
    w[0] = (op & 0xFF) | ((epi_mode & 0xFF) << 8) | ((stride & 0xFF) << 16) | ((flags & 0xFF) << 24)
    w[1] = (in_h & 0xFFFF) | ((in_w & 0xFFFF) << 16)
    w[2] = (out_h & 0xFFFF) | ((out_w & 0xFFFF) << 16)
    w[3] = (ic & 0xFFFF) | ((oc & 0xFFFF) << 16)
    w[4] = (in_zp & 0xFF) | ((out_zp & 0xFF) << 8) | ((dst_ch_off_w & 0xFFFF) << 16)
    w[5] = (src_pitch_w & 0xFFFF) | ((dst_pitch_w & 0xFFFF) << 16)
    w[6] = in_a_off & 0xFFFFFFFF
    w[7] = in_b_off & 0xFFFFFFFF
    w[8] = out_off & 0xFFFFFFFF
    w[9] = weight_off & 0xFFFFFFFF
    w[10] = param_off & 0xFFFFFFFF
    w[11] = silu_lut_off & 0xFFFFFFFF
    w[12] = res_lut_off & 0xFFFFFFFF
    w[13] = (attn_nh & 0xFFFF) | ((attn_kd & 0xFFFF) << 16)
    w[14] = attn_hd & 0xFFFF
    w[15] = attn_sm_param & 0xFFFFFFFF
    w[16] = attn_exp_off & 0xFFFFFFFF
    w[17] = attn_av_param & 0xFFFFFFFF
    return w


def pack_yolo_top_bundle(src_dir: Path, dst_dir: Path):
    """Packs exported_int8/ binaries into the unified yolo26n_seg_top DDR bundle + ops_u32.bin."""
    manifest = json.loads((src_dir / "manifest.json").read_text())
    by_name = {l["name"]: l for l in manifest["layers"]}

    w1_bytes = bytearray((src_dir / "weights_1x1_ddr.bin").read_bytes())
    w3_raw = np.fromfile(src_dir / "weights_3x3.bin", dtype=np.int8)
    bias = np.fromfile(src_dir / "bias_folded.bin", dtype=np.int32).tolist()
    req_m = np.fromfile(src_dir / "requant_m.bin", dtype=np.uint16).tolist()
    req_sh = np.fromfile(src_dir / "requant_shift.bin", dtype=np.uint8).tolist()
    silu_luts = (src_dir / "silu_luts.bin").read_bytes()
    res_luts = []

    w256_off_map, wdw_off_map = {}, {}
    wdw_bytes = bytearray()
    for l in manifest["layers"]:
        name = l["name"]
        if l["engine"] == "conv_3x3":
            off_b, n_b = l["weight_offset_bytes"], l["weight_num_bytes"]
            w256_off_map[name] = len(w1_bytes) // 32
            w1_bytes.extend(_pack_conv3x3_weights(w3_raw[off_b:off_b + n_b], l["oc"], l["ic"]))
        elif l["engine"] == "dwconv":
            off_b, n_b = l["weight_offset_bytes"], l["weight_num_bytes"]
            wdw_off_map[name] = len(wdw_bytes) // 16
            wdw_bytes.extend(_pack_dwconv_weights(w3_raw[off_b:off_b + n_b], l["ic"]))

    def add_res_lut(src_scale: float, src_zp: int, dst_scale: float, dst_zp_add: int = 0) -> int:
        off = len(res_luts)
        res_luts.extend(_make_res_lut(src_scale, src_zp, dst_scale, dst_zp_add).tolist())
        return off

    exp_off = len(req_m)
    for i in range(_ATTN_EXP_SIZE):
        req_m.append(int(round(65535.0 * math.exp(-i / 32.0))))
        req_sh.append(0)
        bias.append(0)

    def add_attn_params(qkv_name: str, proj_name: str, kd: int, hd: int):
        qkv_s = by_name[qkv_name]["out_scale"]
        proj_s = by_name[proj_name]["in_scale"]
        sm_m, sm_sh = _quant_mul_shift((qkv_s * qkv_s / math.sqrt(float(kd))) * 32.0)
        sm_idx = len(req_m)
        req_m.append(sm_m); req_sh.append(sm_sh); bias.append(0)
        av_m, av_sh = _quant_mul_shift(qkv_s / (255.0 * max(proj_s, 1e-12)))
        av_idx = len(req_m)
        for _ in range(hd):
            req_m.append(av_m); req_sh.append(av_sh); bias.append(0)
        return sm_idx, av_idx

    cursor = [0]

    def alloc(h: int, w: int, ch: int, fx16: bool = False) -> int:
        off = cursor[0]
        cursor[0] += h * w * _ceil_blks16(ch) * (2 if fx16 else 1)
        return off

    ops = []
    t_in = alloc(320, 320, 3)
    zero_off = alloc(80, 80, 16)

    def emit_layer(name: str, in_off: int, out_off: int,
                   src_pitch_w=0, dst_pitch_w=0, dst_ch_off_w=0,
                   res_off=0, res_lut_off=-1, out_zp_override=None):
        l = by_name[name]
        epi = _EPI_MAP[l["epi_enum"]]
        silu_off = (l["silu_lut_idx"] * 1024) if l["silu_lut_idx"] >= 0 else 0
        flags = _YOLO_FLAG_RES_ADD if res_lut_off >= 0 else 0
        ozp = l["out_zp"] if out_zp_override is None else out_zp_override
        if l["engine"] == "conv_3x3":
            ops.append(_pack_op_desc(
                _OP_CONV3X3, epi_mode=epi, stride=l["stride"][0], flags=0,
                in_h=l["in_h"], in_w=l["in_w"], out_h=l["out_h"], out_w=l["out_w"],
                ic=l["ic"], oc=l["oc"], in_zp=l["in_zp"], out_zp=ozp,
                src_pitch_w=src_pitch_w, dst_pitch_w=dst_pitch_w, dst_ch_off_w=dst_ch_off_w,
                in_a_off=in_off, out_off=out_off,
                weight_off=w256_off_map[name], param_off=l["param_offset"], silu_lut_off=silu_off,
            ))
        elif l["engine"] == "gemm_1x1":
            op_code = _OP_DECONV2X2 if l["mode_enum"] == "MODE_DECONV2X2" else _OP_CONV1X1
            ops.append(_pack_op_desc(
                op_code, epi_mode=epi, stride=1, flags=flags,
                in_h=l["in_h"], in_w=l["in_w"], out_h=l["out_h"], out_w=l["out_w"],
                ic=l["ic"], oc=l["oc"], in_zp=l["in_zp"], out_zp=ozp,
                src_pitch_w=src_pitch_w, dst_pitch_w=dst_pitch_w, dst_ch_off_w=dst_ch_off_w,
                in_a_off=in_off, in_b_off=res_off, out_off=out_off,
                weight_off=l["weight_offset_256"], param_off=l["param_offset"],
                silu_lut_off=silu_off, res_lut_off=max(0, res_lut_off),
            ))
        elif l["engine"] == "dwconv":
            ops.append(_pack_op_desc(
                _OP_DWCONV3X3, epi_mode=epi, stride=1, flags=0,
                in_h=l["in_h"], in_w=l["in_w"], out_h=l["out_h"], out_w=l["out_w"],
                ic=l["ic"], oc=l["oc"], in_zp=l["in_zp"], out_zp=ozp,
                src_pitch_w=src_pitch_w, dst_pitch_w=dst_pitch_w, dst_ch_off_w=dst_ch_off_w,
                in_a_off=in_off, out_off=out_off,
                weight_off=wdw_off_map[name], param_off=l["param_offset"], silu_lut_off=silu_off,
            ))

    def emit_elem_add(h, w, ch, a_off, b_off, out_off, b_scale, b_zp, a_scale, dst_pitch_w=0, dst_ch_off_w=0):
        rlut = add_res_lut(b_scale, b_zp, a_scale)
        ops.append(_pack_op_desc(
            _OP_ELEM_ADD, epi_mode=0, in_h=h, in_w=w, out_h=h, out_w=w, ic=ch, oc=ch,
            dst_pitch_w=dst_pitch_w, dst_ch_off_w=dst_ch_off_w,
            in_a_off=a_off, in_b_off=b_off, out_off=out_off, res_lut_off=rlut,
        ))

    def emit_concat(h, w, ch, src_off, dst_off, src_pitch_w, dst_pitch_w, dst_ch_off_w):
        ops.append(_pack_op_desc(
            _OP_CONCAT_COPY, in_h=h, in_w=w, out_h=h, out_w=w, ic=ch, oc=ch,
            src_pitch_w=src_pitch_w, dst_pitch_w=dst_pitch_w, dst_ch_off_w=dst_ch_off_w,
            in_a_off=src_off, out_off=dst_off,
        ))

    def emit_requant_copy(h, w, ch, src_off, dst_off, src_scale, src_zp, dst_scale, dst_zp,
                          src_pitch_w=0, dst_pitch_w=0, dst_ch_off_w=0):
        if abs(src_scale - dst_scale) <= 1e-7 * max(src_scale, 1.0) and src_zp == dst_zp:
            emit_concat(h, w, ch, src_off, dst_off, src_pitch_w, dst_pitch_w, dst_ch_off_w)
            return
        total_blks = _ceil_blks16(ch)
        max_chunk_blks = max(1, 6400 // (h * w))
        eff_src_pitch = src_pitch_w if src_pitch_w != 0 else total_blks
        rlut = add_res_lut(src_scale, src_zp, dst_scale, dst_zp_add=dst_zp)
        for blk_start in range(0, total_blks, max_chunk_blks):
            c_blks = min(max_chunk_blks, total_blks - blk_start)
            c_ch = c_blks * 16
            dense_src = src_off + blk_start
            if eff_src_pitch != c_blks:
                dense_src = alloc(h, w, c_ch)
                emit_concat(h, w, c_ch, src_off + blk_start, dense_src, eff_src_pitch, c_blks, 0)
            ops.append(_pack_op_desc(
                _OP_ELEM_ADD, epi_mode=0, in_h=h, in_w=w, out_h=h, out_w=w, ic=c_ch, oc=c_ch,
                dst_pitch_w=dst_pitch_w, dst_ch_off_w=dst_ch_off_w + blk_start,
                in_a_off=zero_off, in_b_off=dense_src, out_off=dst_off, res_lut_off=rlut,
            ))

    def emit_bottleneck(prefix, in_off, in_scale, in_zp, add=True):
        c1, c2 = by_name[f"{prefix}.cv1"], by_name[f"{prefix}.cv2"]
        h, w = c1["in_h"], c1["in_w"]
        c1_in = in_off
        if abs(in_scale - c1["in_scale"]) > 1e-7 or in_zp != c1["in_zp"]:
            c1_in = alloc(h, w, c1["ic"])
            emit_requant_copy(h, w, c1["ic"], in_off, c1_in, in_scale, in_zp, c1["in_scale"], c1["in_zp"])
        hid_off, out_off = alloc(h, w, c1["oc"]), alloc(h, w, c2["oc"])
        emit_layer(f"{prefix}.cv1", c1_in, hid_off)
        emit_layer(f"{prefix}.cv2", hid_off, out_off)
        if add:
            sum_off = alloc(h, w, c2["oc"])
            emit_elem_add(h, w, c2["oc"], out_off, in_off, sum_off, in_scale, in_zp, c2["out_scale"])
            return sum_off, c2["out_scale"], c2["out_zp"]
        return out_off, c2["out_scale"], c2["out_zp"]

    def emit_psablock(prefix, x_off, x_scale, x_zp):
        qkv_name, pe_name = f"{prefix}.attn.qkv", f"{prefix}.attn.pe"
        proj_name, ffn0_name, ffn1_name = f"{prefix}.attn.proj", f"{prefix}.ffn.0", f"{prefix}.ffn.1"
        qkv, pe, proj, ffn0, ffn1 = by_name[qkv_name], by_name[pe_name], by_name[proj_name], by_name[ffn0_name], by_name[ffn1_name]
        h, w, ch = qkv["in_h"], qkv["in_w"], qkv["ic"]
        nh = max(1, ch // 64); hd = ch // nh; kd = hd // 2

        qkv_in = x_off
        if abs(x_scale - qkv["in_scale"]) > 1e-7 or x_zp != qkv["in_zp"]:
            qkv_in = alloc(h, w, ch)
            emit_requant_copy(h, w, ch, x_off, qkv_in, x_scale, x_zp, qkv["in_scale"], qkv["in_zp"])
        qkv_off = alloc(h, w, qkv["oc"])
        emit_layer(qkv_name, qkv_in, qkv_off, out_zp_override=0)

        pe_p_base = pe["param_offset"]
        pe_w_sum = w3_raw[pe["weight_offset_bytes"]:pe["weight_offset_bytes"] + pe["weight_num_bytes"]].reshape(ch, 9).astype(np.int64).sum(axis=1)
        pe_scale_ratio = pe["out_scale"] / max(proj["in_scale"], 1e-12)
        pe_param_new = len(bias)
        for c in range(ch):
            real_m = (float(req_m[pe_p_base + c]) / (2.0 ** int(req_sh[pe_p_base + c]))) * pe_scale_ratio
            nm, nsh = _quant_mul_shift(real_m)
            bias.append(int(bias[pe_p_base + c]) + int(pe["in_zp"]) * int(pe_w_sum[c]))
            req_m.append(nm); req_sh.append(nsh)

        sm_idx, av_idx = add_attn_params(qkv_name, proj_name, kd, hd)
        attn_out_off = alloc(h, w, ch)
        ops.append(_pack_op_desc(
            _OP_PSABLOCK, epi_mode=0, in_h=h, in_w=w, out_h=h, out_w=w, ic=qkv["oc"], oc=ch,
            in_zp=0, out_zp=proj["in_zp"], in_a_off=qkv_off, out_off=attn_out_off,
            weight_off=wdw_off_map[pe_name], param_off=pe_param_new,
            attn_nh=nh, attn_kd=kd, attn_hd=hd,
            attn_sm_param=sm_idx, attn_exp_off=exp_off, attn_av_param=av_idx,
        ))
        x2_off = alloc(h, w, ch)
        emit_layer(proj_name, attn_out_off, x2_off, res_off=x_off, res_lut_off=add_res_lut(x_scale, x_zp, proj["out_scale"]))
        ffn_in = alloc(h, w, ch)
        emit_requant_copy(h, w, ch, x2_off, ffn_in, proj["out_scale"], proj["out_zp"], ffn0["in_scale"], ffn0["in_zp"])
        ffn_hid = alloc(h, w, ffn0["oc"])
        emit_layer(ffn0_name, ffn_in, ffn_hid)
        x3_off = alloc(h, w, ch)
        emit_layer(ffn1_name, ffn_hid, x3_off, res_off=x2_off, res_lut_off=add_res_lut(proj["out_scale"], proj["out_zp"], ffn1["out_scale"]))
        return x3_off, ffn1["out_scale"], ffn1["out_zp"]

    def emit_c3k2(layer_idx: int, in_off: int, kind: str):
        cv1, cv2 = by_name[f"model.{layer_idx}.cv1"], by_name[f"model.{layer_idx}.cv2"]
        h, w, ch = cv1["in_h"], cv1["in_w"], cv1["oc"] // 2
        w_ch, w_cat = _ceil_blks16(ch), _ceil_blks16(cv2["ic"])
        cv1_tmp, cat_off, b_off = alloc(h, w, 2 * ch), alloc(h, w, cv2["ic"]), alloc(h, w, ch)
        emit_layer(f"model.{layer_idx}.cv1", in_off, cv1_tmp)
        emit_requant_copy(h, w, ch, cv1_tmp,        cat_off, cv1["out_scale"], cv1["out_zp"], cv2["in_scale"], cv2["in_zp"], src_pitch_w=2 * w_ch, dst_pitch_w=w_cat, dst_ch_off_w=0)
        emit_requant_copy(h, w, ch, cv1_tmp + w_ch, cat_off, cv1["out_scale"], cv1["out_zp"], cv2["in_scale"], cv2["in_zp"], src_pitch_w=2 * w_ch, dst_pitch_w=w_cat, dst_ch_off_w=w_ch)
        emit_concat(h, w, ch, cv1_tmp + w_ch, b_off, src_pitch_w=2 * w_ch, dst_pitch_w=w_ch, dst_ch_off_w=0)

        if kind == "bottleneck":
            y_off, y_s, y_zp = emit_bottleneck(f"model.{layer_idx}.m.0", b_off, cv1["out_scale"], cv1["out_zp"], add=True)
        elif kind == "c3k":
            k1, k2, k3 = by_name[f"model.{layer_idx}.m.0.cv1"], by_name[f"model.{layer_idx}.m.0.cv2"], by_name[f"model.{layer_idx}.m.0.cv3"]
            hc, w_hc = k1["oc"], _ceil_blks16(k1["oc"])
            c3k_cat, k1_off, k2_off = alloc(h, w, ch), alloc(h, w, hc), alloc(h, w, hc)
            emit_layer(f"model.{layer_idx}.m.0.cv1", b_off, k1_off)
            emit_layer(f"model.{layer_idx}.m.0.cv2", b_off, k2_off)
            m0_off, m0_s, m0_zp = emit_bottleneck(f"model.{layer_idx}.m.0.m.0", k1_off, k1["out_scale"], k1["out_zp"], add=True)
            m1_off, m1_s, m1_zp = emit_bottleneck(f"model.{layer_idx}.m.0.m.1", m0_off, m0_s, m0_zp, add=True)
            emit_requant_copy(h, w, hc, m1_off, c3k_cat, m1_s, m1_zp, k3["in_scale"], k3["in_zp"], dst_pitch_w=w_ch, dst_ch_off_w=0)
            emit_requant_copy(h, w, hc, k2_off, c3k_cat, k2["out_scale"], k2["out_zp"], k3["in_scale"], k3["in_zp"], dst_pitch_w=w_ch, dst_ch_off_w=w_hc)
            y_off = alloc(h, w, ch)
            emit_layer(f"model.{layer_idx}.m.0.cv3", c3k_cat, y_off)
            y_s, y_zp = k3["out_scale"], k3["out_zp"]
        else:
            bn_off, bn_s, bn_zp = emit_bottleneck(f"model.{layer_idx}.m.0.0", b_off, cv1["out_scale"], cv1["out_zp"], add=True)
            y_off, y_s, y_zp = emit_psablock(f"model.{layer_idx}.m.0.1", bn_off, bn_s, bn_zp)

        emit_requant_copy(h, w, ch, y_off, cat_off, y_s, y_zp, cv2["in_scale"], cv2["in_zp"], dst_pitch_w=w_cat, dst_ch_off_w=2 * w_ch)
        out_off = alloc(h, w, cv2["oc"])
        emit_layer(f"model.{layer_idx}.cv2", cat_off, out_off)
        return out_off, cv2["out_scale"], cv2["out_zp"]

    # Backbone L0-L8
    t0 = alloc(160, 160, 16); emit_layer("model.0", t_in, t0)
    t1 = alloc(80, 80, 32);   emit_layer("model.1", t0, t1)
    t2, _, _ = emit_c3k2(2, t1, "bottleneck")
    t3 = alloc(40, 40, 64);   emit_layer("model.3", t2, t3)
    t4, s4, zp4 = emit_c3k2(4, t3, "bottleneck")
    t5 = alloc(20, 20, 128);  emit_layer("model.5", t4, t5)
    t6, s6, zp6 = emit_c3k2(6, t5, "c3k")
    t7 = alloc(10, 10, 256);  emit_layer("model.7", t6, t7)
    t8, s8, zp8 = emit_c3k2(8, t7, "c3k")

    # L9 SPPF & L10 C2PSA
    t9_cv1 = alloc(10, 10, 128); emit_layer("model.9.cv1", t8, t9_cv1)
    t9_cat = alloc(10, 10, 512)
    ops.append(_pack_op_desc(_OP_SPPF_POOL, in_h=10, in_w=10, out_h=10, out_w=10, ic=128, oc=512, in_a_off=t9_cv1, out_off=t9_cat))
    t9 = alloc(10, 10, 256); l9_cv2 = by_name["model.9.cv2"]
    emit_layer("model.9.cv2", t9_cat, t9, res_off=t8, res_lut_off=add_res_lut(s8, zp8, l9_cv2["out_scale"]))

    l10_cv1, l10_cv2 = by_name["model.10.cv1"], by_name["model.10.cv2"]
    t10_in = alloc(10, 10, 256)
    emit_requant_copy(10, 10, 256, t9, t10_in, l9_cv2["out_scale"], l9_cv2["out_zp"], l10_cv1["in_scale"], l10_cv1["in_zp"])
    t10_cv1, t10_b = alloc(10, 10, 256), alloc(10, 10, 128)
    emit_layer("model.10.cv1", t10_in, t10_cv1)
    emit_concat(10, 10, 128, t10_cv1 + 8, t10_b, src_pitch_w=16, dst_pitch_w=8, dst_ch_off_w=0)
    t10_psa, psa_s, psa_zp = emit_psablock("model.10.m.0", t10_b, l10_cv1["out_scale"], l10_cv1["out_zp"])
    t10_cat = alloc(10, 10, 256)
    emit_requant_copy(10, 10, 128, t10_cv1, t10_cat, l10_cv1["out_scale"], l10_cv1["out_zp"], l10_cv2["in_scale"], l10_cv2["in_zp"], src_pitch_w=16, dst_pitch_w=16, dst_ch_off_w=0)
    emit_requant_copy(10, 10, 128, t10_psa, t10_cat, psa_s, psa_zp, l10_cv2["in_scale"], l10_cv2["in_zp"], dst_pitch_w=16, dst_ch_off_w=8)
    t10 = alloc(10, 10, 256); emit_layer("model.10.cv2", t10_cat, t10)
    s10, zp10 = l10_cv2["out_scale"], l10_cv2["out_zp"]

    # FPN/PAN Neck L11-L22
    t11 = alloc(20, 20, 256); ops.append(_pack_op_desc(_OP_UPSAMPLE_2X, in_h=10, in_w=10, out_h=20, out_w=20, ic=256, oc=256, in_a_off=t10, out_off=t11))
    l13_cv1 = by_name["model.13.cv1"]; t12 = alloc(20, 20, 384)
    emit_requant_copy(20, 20, 256, t11, t12, s10, zp10, l13_cv1["in_scale"], l13_cv1["in_zp"], dst_pitch_w=24, dst_ch_off_w=0)
    emit_requant_copy(20, 20, 128, t6,  t12, s6,  zp6,  l13_cv1["in_scale"], l13_cv1["in_zp"], dst_pitch_w=24, dst_ch_off_w=16)
    t13, s13, zp13 = emit_c3k2(13, t12, "c3k")

    t14 = alloc(40, 40, 128); ops.append(_pack_op_desc(_OP_UPSAMPLE_2X, in_h=20, in_w=20, out_h=40, out_w=40, ic=128, oc=128, in_a_off=t13, out_off=t14))
    l16_cv1 = by_name["model.16.cv1"]; t15 = alloc(40, 40, 256)
    emit_requant_copy(40, 40, 128, t14, t15, s13, zp13, l16_cv1["in_scale"], l16_cv1["in_zp"], dst_pitch_w=16, dst_ch_off_w=0)
    emit_requant_copy(40, 40, 128, t4,  t15, s4,  zp4,  l16_cv1["in_scale"], l16_cv1["in_zp"], dst_pitch_w=16, dst_ch_off_w=8)
    p3_off, p3_s, p3_zp = emit_c3k2(16, t15, "c3k")

    t17 = alloc(20, 20, 64); emit_layer("model.17", p3_off, t17); l17 = by_name["model.17"]
    l19_cv1 = by_name["model.19.cv1"]; t18 = alloc(20, 20, 192)
    emit_requant_copy(20, 20, 64,  t17, t18, l17["out_scale"], l17["out_zp"], l19_cv1["in_scale"], l19_cv1["in_zp"], dst_pitch_w=12, dst_ch_off_w=0)
    emit_requant_copy(20, 20, 128, t13, t18, s13, zp13,                        l19_cv1["in_scale"], l19_cv1["in_zp"], dst_pitch_w=12, dst_ch_off_w=4)
    p4_off, p4_s, p4_zp = emit_c3k2(19, t18, "c3k")

    t20 = alloc(10, 10, 128); emit_layer("model.20", p4_off, t20); l20 = by_name["model.20"]
    l22_cv1 = by_name["model.22.cv1"]; t21 = alloc(10, 10, 384)
    emit_requant_copy(10, 10, 128, t20, t21, l20["out_scale"], l20["out_zp"], l22_cv1["in_scale"], l22_cv1["in_zp"], dst_pitch_w=24, dst_ch_off_w=0)
    emit_requant_copy(10, 10, 256, t10, t21, s10, zp10,                        l22_cv1["in_scale"], l22_cv1["in_zp"], dst_pitch_w=24, dst_ch_off_w=8)
    p5_off, p5_s, p5_zp = emit_c3k2(22, t21, "attn")

    # L23 Segment26 Heads & Proto26
    outputs = {}
    for idx, f_off, dim, ch in [(0, p3_off, 40, 64), (1, p4_off, 20, 128), (2, p5_off, 10, 256)]:
        b0 = alloc(dim, dim, 16); emit_layer(f"model.23.one2one_cv2.{idx}.0", f_off, b0)
        b1 = alloc(dim, dim, 16); emit_layer(f"model.23.one2one_cv2.{idx}.1", b0, b1)
        b2 = alloc(dim, dim, 4, fx16=True); emit_layer(f"model.23.one2one_cv2.{idx}.2", b1, b2)
        outputs[f"box_p{idx + 3}"] = {"off": b2, "h": dim, "w": dim, "ch": 4, "fx16": True}

        c0 = alloc(dim, dim, ch); emit_layer(f"model.23.one2one_cv3.{idx}.0.0", f_off, c0)
        c1 = alloc(dim, dim, 80); emit_layer(f"model.23.one2one_cv3.{idx}.0.1", c0, c1)
        c2 = alloc(dim, dim, 80); emit_layer(f"model.23.one2one_cv3.{idx}.1.0", c1, c2)
        c3 = alloc(dim, dim, 80); emit_layer(f"model.23.one2one_cv3.{idx}.1.1", c2, c3)
        c4 = alloc(dim, dim, 80, fx16=True); emit_layer(f"model.23.one2one_cv3.{idx}.2", c3, c4)
        outputs[f"cls_p{idx + 3}"] = {"off": c4, "h": dim, "w": dim, "ch": 80, "fx16": True}

        m0 = alloc(dim, dim, 32); emit_layer(f"model.23.one2one_cv4.{idx}.0", f_off, m0)
        m1 = alloc(dim, dim, 32); emit_layer(f"model.23.one2one_cv4.{idx}.1", m0, m1)
        m2 = alloc(dim, dim, 32, fx16=True); emit_layer(f"model.23.one2one_cv4.{idx}.2", m1, m2)
        outputs[f"coeff_p{idx + 3}"] = {"off": m2, "h": dim, "w": dim, "ch": 32, "fx16": True}

    pr4_ref = alloc(20, 20, 64); emit_layer("model.23.proto.feat_refine.0", p4_off, pr4_ref)
    pr4_up  = alloc(40, 40, 64); ops.append(_pack_op_desc(_OP_UPSAMPLE_2X, in_h=20, in_w=20, out_h=40, out_w=40, ic=64, oc=64, in_a_off=pr4_ref, out_off=pr4_up))
    pr5_ref = alloc(10, 10, 64); emit_layer("model.23.proto.feat_refine.1", p5_off, pr5_ref)
    pr5_up  = alloc(40, 40, 64); ops.append(_pack_op_desc(_OP_UPSAMPLE_4X, in_h=10, in_w=10, out_h=40, out_w=40, ic=64, oc=64, in_a_off=pr5_ref, out_off=pr5_up))
    pr_sum1 = alloc(40, 40, 64); l_r0 = by_name["model.23.proto.feat_refine.0"]
    emit_elem_add(40, 40, 64, p3_off, pr4_up, pr_sum1, l_r0["out_scale"], l_r0["out_zp"], p3_s)
    pr_sum2 = alloc(40, 40, 64); l_r1 = by_name["model.23.proto.feat_refine.1"]
    emit_elem_add(40, 40, 64, pr_sum1, pr5_up, pr_sum2, l_r1["out_scale"], l_r1["out_zp"], p3_s)
    l_pfuse = by_name["model.23.proto.feat_fuse"]; pr_fuse_in = alloc(40, 40, 64)
    emit_requant_copy(40, 40, 64, pr_sum2, pr_fuse_in, p3_s, p3_zp, l_pfuse["in_scale"], l_pfuse["in_zp"])
    pr_fuse = alloc(40, 40, 64); emit_layer("model.23.proto.feat_fuse", pr_fuse_in, pr_fuse)
    pr_cv1  = alloc(40, 40, 64); emit_layer("model.23.proto.cv1", pr_fuse, pr_cv1)
    pr_dec  = alloc(80, 80, 64); emit_layer("model.23.proto.upsample.phase0", pr_cv1, pr_dec)
    pr_cv2  = alloc(80, 80, 64); emit_layer("model.23.proto.cv2", pr_dec, pr_cv2)
    pr_cv3  = alloc(80, 80, 32); emit_layer("model.23.proto.cv3", pr_cv2, pr_cv3)
    l_pcv3 = by_name["model.23.proto.cv3"]
    outputs["proto"] = {"off": pr_cv3, "h": 80, "w": 80, "ch": 32, "fx16": False,
                        "scale": l_pcv3["out_scale"], "zp": l_pcv3["out_zp"]}

    # v2 URAM ping-pong pass: skip redundant DDR4 load/store between consecutive ops
    _FLAG_SKIP_LOAD  = 0x04
    _FLAG_SKIP_STORE = 0x08
    _FLAG_SWAP_PQ    = 0x10
    prod_ops = {_OP_CONV3X3, _OP_CONV1X1, _OP_DECONV2X2, _OP_DWCONV3X3, _OP_UPSAMPLE_2X, _OP_UPSAMPLE_4X, _OP_ELEM_ADD}
    cons_ops = {_OP_CONV3X3, _OP_CONV1X1, _OP_DECONV2X2, _OP_DWCONV3X3, _OP_UPSAMPLE_2X, _OP_UPSAMPLE_4X, _OP_ELEM_ADD}
    final_offs = {v["off"] for v in outputs.values()}
    skipped_loads, skipped_stores = 0, 0
    for i in range(len(ops) - 1):
        p, c = ops[i], ops[i + 1]
        p_op, p_epi, p_flags = p[0] & 0xFF, (p[0] >> 8) & 0xFF, (p[0] >> 24) & 0xFF
        c_op, c_flags = c[0] & 0xFF, (c[0] >> 24) & 0xFF
        p_dst_ch_off = (p[4] >> 16) & 0xFFFF
        p_dst_pitch  = (p[5] >> 16) & 0xFFFF
        c_src_pitch  = c[5] & 0xFFFF
        c_in_h, c_in_w = c[1] & 0xFFFF, (c[1] >> 16) & 0xFFFF
        c_ic = c[3] & 0xFFFF
        c_in_words = c_in_h * c_in_w * _ceil_blks16(c_ic)
        p_out_off, c_in_a_off = p[8], c[6]
        if (p_op in prod_ops and c_op in cons_ops and p_out_off == c_in_a_off
                and p_dst_pitch == 0 and p_dst_ch_off == 0 and c_src_pitch == 0
                and c_in_words <= 25600 and p_epi != _EPI_MAP["EPI_HEAD_FX16"]):
            p_swap = 1 if (p_flags & _FLAG_SWAP_PQ) else 0
            c_swap = 1 - p_swap
            c_flags |= _FLAG_SKIP_LOAD
            if c_swap:
                c_flags |= _FLAG_SWAP_PQ
            else:
                c_flags &= ~_FLAG_SWAP_PQ
            c[0] = (c[0] & 0x00FFFFFF) | (c_flags << 24)
            skipped_loads += 1

            # Check if producer output is dead after consumer c
            used_elsewhere = (p_out_off in final_offs) or (c[7] == p_out_off)
            if not used_elsewhere:
                for j in range(i + 2, len(ops)):
                    q = ops[j]
                    if q[6] == p_out_off or q[7] == p_out_off or (q[8] == p_out_off and ((q[0] >> 24) & _YOLO_FLAG_RES_ADD)):
                        used_elsewhere = True
                        break
            if not used_elsewhere:
                p_flags |= _FLAG_SKIP_STORE
                p[0] = (p[0] & 0x00FFFFFF) | (p_flags << 24)
                skipped_stores += 1

    dst_dir.mkdir(parents=True, exist_ok=True)
    (dst_dir / "weights_256.bin").write_bytes(bytes(w1_bytes))
    (dst_dir / "weights_dw.bin").write_bytes(bytes(wdw_bytes))
    np.asarray(bias, dtype=np.int32).tofile(dst_dir / "bias_folded.bin")
    np.asarray(req_m, dtype=np.uint16).tofile(dst_dir / "requant_m.bin")
    np.asarray(req_sh, dtype=np.uint8).tofile(dst_dir / "requant_shift.bin")
    (dst_dir / "silu_luts.bin").write_bytes(silu_luts)
    np.asarray(res_luts, dtype=np.int16).tofile(dst_dir / "res_luts.bin")
    np.asarray(ops, dtype=np.uint32).reshape(-1).tofile(dst_dir / "ops_u32.bin")
    bundle_info = {
        "num_ops": len(ops), "arena_words": cursor[0],
        "arena_mb": round(cursor[0] * 16 / (1024 * 1024), 2),
        "skipped_loads": skipped_loads, "skipped_stores": skipped_stores,
        "input": {"off": t_in, "h": 320, "w": 320, "ch": 3,
                  "scale": by_name["model.0"]["in_scale"], "zp": by_name["model.0"]["in_zp"]},
        "outputs": outputs,
        "weights_256_bytes": len(w1_bytes), "weights_dw_bytes": len(wdw_bytes),
        "num_res_luts": len(res_luts) // 256,
    }
    (dst_dir / "bundle_manifest.json").write_text(json.dumps(bundle_info, indent=2) + "\n")
    print(f"Packed yolo_top_bundle ({len(ops)} ops, {bundle_info['arena_mb']} MB arena, "
          f"URAM ping-pong: {skipped_loads} loads / {skipped_stores} stores skipped) -> {dst_dir}")


if __name__ == "__main__":
    main()
