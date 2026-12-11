"""Reproduce the saved FP32-versus-INT8 C++ simulation agreement check."""

import argparse
import json
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import numpy as np
import torch

from export_int8_model import load_model, prepare_image

REPO = Path(__file__).resolve().parent.parent


def decode_head(tensors, conf_thresh=0.25):
    boxes, scores, clss, coeffs = [], [], [], []
    for idx, stride in enumerate((8, 16, 32)):
        b = tensors[f"box_p{idx + 3}"]
        c = tensors[f"cls_p{idx + 3}"]
        m = tensors[f"coeff_p{idx + 3}"]
        probs = 1.0 / (1.0 + np.exp(-np.clip(c, -30.0, 30.0)))
        best_cls = np.argmax(probs, axis=0)
        best_sc = np.max(probs, axis=0)
        ys, xs = np.where(best_sc >= conf_thresh)
        for y, x in zip(ys, xs):
            gx, gy = x + 0.5, y + 0.5
            x1 = float(np.clip((gx - b[0, y, x]) * stride, 0.0, 320.0))
            y1 = float(np.clip((gy - b[1, y, x]) * stride, 0.0, 320.0))
            x2 = float(np.clip((gx + b[2, y, x]) * stride, 0.0, 320.0))
            y2 = float(np.clip((gy + b[3, y, x]) * stride, 0.0, 320.0))
            boxes.append([x1, y1, x2, y2])
            scores.append(float(best_sc[y, x]))
            clss.append(int(best_cls[y, x]))
            coeffs.append(m[:, y, x])
    if not boxes:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int), np.zeros((0, 320, 320), dtype=bool)
    order = np.argsort(scores)[::-1][:300]
    boxes = np.array([boxes[i] for i in order], dtype=np.float32)
    scores = np.array([scores[i] for i in order], dtype=np.float32)
    clss = np.array([clss[i] for i in order], dtype=np.int32)
    coeffs = np.array([coeffs[i] for i in order], dtype=np.float32)
    proto = tensors["proto"]  # [32, 80, 80]
    raw_masks = np.einsum("nc,chw->nhw", coeffs, proto)
    masks = np.zeros((len(order), 320, 320), dtype=bool)
    for i in range(len(order)):
        up = cv2.resize(raw_masks[i], (320, 320), interpolation=cv2.INTER_LINEAR)
        x1, y1, x2, y2 = [int(round(v)) for v in boxes[i]]
        m_bin = up > 0.0
        crop = np.zeros_like(m_bin)
        crop[max(0, y1):min(320, y2), max(0, x1):min(320, x2)] = m_bin[max(0, y1):min(320, y2), max(0, x1):min(320, x2)]
        masks[i] = crop
    return boxes, scores, clss, masks


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def cos_sim(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csim", type=Path, required=True, help="Compiled run_yolo_top_csim executable")
    parser.add_argument("--bundle", type=Path, default=REPO / "model_export" / "yolo_top_bundle")
    parser.add_argument("--checkpoint", type=Path, default=REPO / "reference" / "outputs" / "yolo26n-seg.pt")
    parser.add_argument("--calib-images", type=Path, default=REPO / "model_export" / "calib_images")
    parser.add_argument("--output", type=Path, help="Optional path for the agreement JSON")
    args = parser.parse_args()

    calibration = sorted(args.calib_images.glob("*.jpg"))
    if len(calibration) < 24:
        parser.error("--calib-images must contain at least 24 JPG files")
    if not args.csim.is_file():
        parser.error("--csim must point to the compiled C++ runner")
    with TemporaryDirectory(prefix="yolo26-agreement-") as work_dir:
        result = evaluate(args, calibration[:24], Path(work_dir))
    output = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(output)
    print(output, end="")


def evaluate(args, calibration, work_dir):
    meta = json.loads((args.bundle / "bundle_manifest.json").read_text())
    model, _ = load_model(args.checkpoint, threads=4)

    # Hook exact 10 head output tensors from FP32 model.23
    head = model.get_submodule("model.23")
    captured = {}
    hooks = []
    for idx in range(3):
        def mk(name):
            def fn(_m, _in, out):
                captured[name] = out[0].detach().cpu().numpy()
            return fn
        hooks.append(head.one2one_cv2[idx].register_forward_hook(mk(f"box_p{idx+3}")))
        hooks.append(head.one2one_cv3[idx].register_forward_hook(mk(f"cls_p{idx+3}")))
        hooks.append(head.one2one_cv4[idx].register_forward_hook(mk(f"coeff_p{idx+3}")))
    hooks.append(head.proto.register_forward_hook(lambda _m, _in, out: captured.__setitem__("proto", out[0].detach().cpu().numpy())))

    imgs = [REPO / "reference" / "examples" / "bus.jpg"] + calibration
    tensor_names = list(meta["outputs"].keys())
    cos_by_tensor = {n: [] for n in tensor_names}
    box_ious, mask_ious = [], []
    fp32_dets, matched_dets, int8_dets = 0, 0, 0

    in_bin = work_dir / "input.bin"
    out_bin = work_dir / "arena.bin"
    in_scale = meta["input"]["scale"]
    in_zp = meta["input"]["zp"]
    arena_words = int(meta["arena_words"])

    for p in imgs:
        captured.clear()
        x = prepare_image(p, 320)
        model(x)
        fp32_tensors = {k: v.copy() for k, v in captured.items()}

        # Quantize identical input image -> [320, 320, 16] int8
        arr_hwc = x[0].numpy().transpose(1, 2, 0)  # RGB [0..1]
        q_in = np.zeros((320, 320, 16), dtype=np.int8)
        q_in[:, :, :3] = np.clip(np.round(arr_hwc / in_scale) + in_zp, -128, 127).astype(np.int8)
        in_bin.write_bytes(q_in.tobytes())

        subprocess.run([str(args.csim.resolve()), str(args.bundle.resolve()), str(in_bin), str(arena_words), str(out_bin)],
                       check=True, stdout=subprocess.DEVNULL)
        arena = np.fromfile(out_bin, dtype=np.uint8)

        int8_tensors = {}
        for name in tensor_names:
            m = meta["outputs"][name]
            off_b = int(m["off"]) * 16
            h, w, ch = m["h"], m["w"], m["ch"]
            if m["fx16"]:
                blks = ((ch + 15) // 16) * 2
                raw = arena[off_b:off_b + h * w * blks * 16].view(np.int16).reshape(h, w, blks * 8)[:, :, :ch]
                arr = raw.astype(np.float32) / 1024.0
            else:
                blks = (ch + 15) // 16
                raw = arena[off_b:off_b + h * w * blks * 16].view(np.int8).reshape(h, w, blks * 16)[:, :, :ch]
                arr = (raw.astype(np.float32) - m["zp"]) * m["scale"]
            int8_tensors[name] = arr.transpose(2, 0, 1)
            cos_by_tensor[name].append(cos_sim(int8_tensors[name], fp32_tensors[name]))

        fb, _, fc, fm = decode_head(fp32_tensors, 0.25)
        ib, _, ic, im = decode_head(int8_tensors, 0.25)
        fp32_dets += len(fb)
        int8_dets += len(ib)
        used = set()
        for i in range(len(fb)):
            best_j, best_iou = -1, 0.0
            for j in range(len(ib)):
                if j in used or fc[i] != ic[j]:
                    continue
                iou = box_iou(fb[i], ib[j])
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_j >= 0 and best_iou >= 0.5:
                used.add(best_j)
                matched_dets += 1
                box_ious.append(best_iou)
                inter = np.logical_and(fm[i], im[best_j]).sum()
                union = np.logical_or(fm[i], im[best_j]).sum()
                mask_ious.append(float(inter / union) if union > 0 else 1.0)

    for h in hooks:
        h.remove()

    return {
        "num_images": len(imgs),
        "conf_thresh": 0.25,
        "fp32_detections": fp32_dets,
        "int8_detections": int8_dets,
        "matched_detections_iou50": matched_dets,
        "detection_recall_vs_fp32": round(matched_dets / max(1, fp32_dets), 4),
        "detection_precision_vs_fp32": round(matched_dets / max(1, int8_dets), 4),
        "mean_box_iou": round(float(np.mean(box_ious)), 4),
        "mean_mask_iou": round(float(np.mean(mask_ious)), 4),
        "mean_output_cosine_similarity": {n: round(float(np.mean(v)), 5) for n, v in cos_by_tensor.items()},
        "overall_mean_cosine_similarity": round(float(np.mean([np.mean(v) for v in cos_by_tensor.values()])), 5),
    }


if __name__ == "__main__":
    main()
