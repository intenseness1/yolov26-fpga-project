#!/usr/bin/env python3
"""Build a real-time 16:9 wide-angle side-by-side ARM CPU vs KR260 FPGA (3-stage
pipelined) comparison video on 100 continuous frames of classroom.mp4.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_kr260_demo import Kr260Yolo26, draw_overlay, letterbox_320


def put_banner(img: np.ndarray, title: str, subtitle: str, bg_bgr: tuple) -> np.ndarray:
    h, w = img.shape[:2]
    bar_h = 58
    out = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    out[:bar_h] = bg_bgr
    out[bar_h:] = img
    cv2.putText(out, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, subtitle, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
    return out


def unletterbox(vis_320: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    """Remove top/bottom or left/right letterbox bars so the 16:9 frame fills cleanly."""
    r = min(320.0 / orig_h, 320.0 / orig_w)
    nh, nw = int(round(orig_h * r)), int(round(orig_w * r))
    py = (320 - nh) // 2
    px = (320 - nw) // 2
    return vis_320[py:py + nh, px:px + nw]


def main():
    root = Path("/home/ubuntu/yolo26_fpga")
    vid_path = Path("/tmp/sample_vids/one_by_one.mp4")
    out_dir = Path("/home/ubuntu/demo_one_by_one")
    fpga_dir = out_dir / "fpga_frames"
    cpu_dir = out_dir / "cpu_frames"
    fpga_dir.mkdir(parents=True, exist_ok=True)
    cpu_dir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / "side_by_side_cpu_vs_fpga.mp4"

    # Extract 100 continuous wide-angle frames (240..339: 100/100 frames hit, 1.00 person/frame)
    cap = cv2.VideoCapture(str(vid_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 240)
    raw_frames = []
    for _ in range(100):
        ok, im = cap.read()
        if not ok:
            break
        raw_frames.append(im)
    cap.release()
    n_frames = len(raw_frames)
    orig_h, orig_w = raw_frames[0].shape[:2]
    assert n_frames == 100, f"Expected 100 frames, got {n_frames}"

    # 1. Run live KR260 FPGA segmentation on all 100 frames + measure live 3-stage pipelined FPS
    runner = Kr260Yolo26(root / "bundle_v2", use_fpga_preproc=True)
    fpga_dets = []
    try:
        for _ in range(3):
            runner.infer_frame(raw_frames[0], conf_thresh=0.25)

        for i, im in enumerate(raw_frames):
            canvas, boxes, scores, clss, masks, _ = runner.infer_frame(im, conf_thresh=0.25)
            vis = draw_overlay(canvas, boxes, scores, clss, masks)
            vis_16_9 = unletterbox(vis, orig_h, orig_w)
            cv2.imwrite(str(fpga_dir / f"fpga_{i:04d}.jpg"), vis_16_9)
            fpga_dets.append(len(boxes))

        pipe_stats = runner.benchmark_pipelined(raw_frames[0], n_frames, conf_thresh=0.25)
    finally:
        runner.close()

    fpga_ms = float(pipe_stats["avg_ms_per_frame"])
    fpga_fps = float(pipe_stats["throughput_fps"])
    fpga_nn_ms = float(pipe_stats["median_fpga_nn_hw_ms"])
    fpga_pp_ms = float(pipe_stats["median_fpga_postproc_hw_ms"])

    # 2. Run real KR260 ARM CPU baseline (yolo26n-seg.pt) on the first 10 frames
    from ultralytics import YOLO
    model = YOLO("/home/ubuntu/yolo26n-seg.pt")
    n_cpu = 10
    cpu_times = []
    for i in range(n_cpu):
        tc0 = time.perf_counter()
        res = model.predict(raw_frames[i], imgsz=320, conf=0.25, verbose=False)[0]
        dt_ms = (time.perf_counter() - tc0) * 1000.0
        if i > 0:
            cpu_times.append(dt_ms)
        cv2.imwrite(str(cpu_dir / f"cpu_{i:04d}.jpg"), res.plot())

    cpu_med_ms = float(np.median(cpu_times)) if cpu_times else 1015.73
    cpu_fps = 1000.0 / cpu_med_ms
    speedup = cpu_med_ms / fpga_ms

    stats = {
        "video": "one-by-one-person-detection.mp4 (frames 240..339, wide-angle 16:9)",
        "frames": n_frames,
        "fpga_pipelined_ms_per_frame": round(fpga_ms, 2),
        "fpga_pipelined_fps": round(fpga_fps, 2),
        "fpga_nn_hw_ms": round(fpga_nn_ms, 2),
        "fpga_postproc_hw_ms": round(fpga_pp_ms, 2),
        "fpga_frames_with_detections": sum(1 for d in fpga_dets if d > 0),
        "mean_detections_per_frame": round(float(np.mean(fpga_dets)), 2),
        "arm_cpu_median_ms": round(cpu_med_ms, 2),
        "arm_cpu_fps": round(cpu_fps, 2),
        "speedup_vs_arm_cpu": round(speedup, 2),
    }
    (out_dir / "classroom_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))

    # 3. Render real-time-paced 16:9 side-by-side video (30 FPS output)
    out_fps = 30.0
    fpga_total_sec = n_frames / fpga_fps
    total_sec = fpga_total_sec + 2.5
    total_out_frames = int(round(total_sec * out_fps))

    pane_w, pane_h = 640, 360
    sample_b = put_banner(np.zeros((pane_h, pane_w, 3), dtype=np.uint8), "", "", (0, 0, 0))
    vid_h, vid_w = sample_b.shape[0], pane_w * 2 + 8

    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (vid_w, vid_h))
    cpu_cache, fpga_cache = {}, {}

    def load_pane(cache, path):
        if path not in cache:
            im = cv2.imread(str(path))
            cache[path] = cv2.resize(im, (pane_w, pane_h), interpolation=cv2.INTER_LINEAR)
        return cache[path]

    for f_out in range(total_out_frames):
        t_now = f_out / out_fps

        cpu_idx = min(n_cpu - 1, int(t_now * cpu_fps))
        cpu_pane = put_banner(
            load_pane(cpu_cache, cpu_dir / f"cpu_{cpu_idx:04d}.jpg"),
            f"KR260 ARM CPU (FP32)  |  Frame {cpu_idx+1:2d}/{n_frames}",
            f"{cpu_fps:.2f} FPS  ({cpu_med_ms:.0f} ms/frame)   t={t_now:4.1f}s",
            (40, 40, 140),
        )

        fpga_idx = int(t_now * fpga_fps)
        done = fpga_idx >= n_frames
        fpga_idx = min(n_frames - 1, fpga_idx)
        status = f"DONE ({fpga_total_sec:.2f}s)!" if done else f"Frame {fpga_idx+1:3d}/{n_frames}"
        fpga_pane = put_banner(
            load_pane(fpga_cache, fpga_dir / f"fpga_{fpga_idx:04d}.jpg"),
            f"KR260 FPGA INT8 (Pipelined) | {status}",
            f"{fpga_fps:.2f} FPS ({fpga_ms:.1f} ms/frame, {speedup:.1f}x faster vs ARM CPU)",
            (30, 115, 30),
        )

        canvas = np.zeros((vid_h, vid_w, 3), dtype=np.uint8)
        canvas[:, :pane_w] = cpu_pane
        canvas[:, pane_w + 8:] = fpga_pane
        writer.write(canvas)

    writer.release()
    print(f"Saved wide-angle 16:9 side-by-side video -> {out_video} ({total_out_frames} frames, {total_sec:.1f}s)")


if __name__ == "__main__":
    main()
