#!/usr/bin/env python3
"""Run live KR260 FPGA v2 inference on 100 video frames and build a real-time
side-by-side ARM CPU vs KR260 FPGA v2 comparison video.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_kr260_demo import Kr260Yolo26, draw_overlay


def put_banner(img: np.ndarray, title: str, subtitle: str, bg_bgr: tuple) -> np.ndarray:
    h, w = img.shape[:2]
    bar_h = 56
    out = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    out[:bar_h] = bg_bgr
    out[bar_h:] = img
    cv2.putText(out, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, subtitle, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--demo-dir", type=Path, required=True)
    ap.add_argument("--conf", type=float, default=0.18)
    ap.add_argument("--crop-right-sq", action="store_true",
                    help="Crop wide 16:9 frames to right HxH square ROI (avoids tiny-object letterbox loss)")
    ap.add_argument("--out-video", type=Path, default=None)
    args = ap.parse_args()

    frames_dir = args.demo_dir / "frames_100"
    cpu_dir = args.demo_dir / "seg_frames"
    fpga_dir = args.demo_dir / "fpga_v2_frames"
    fpga_dir.mkdir(parents=True, exist_ok=True)
    out_video = args.out_video or (args.demo_dir / "side_by_side_cpu_vs_fpga.mp4")

    cpu_stats = json.loads((args.demo_dir / "cpu_baseline_stats.json").read_text())
    cpu_fps = float(cpu_stats["achieved_fps"])
    cpu_med_ms = float(cpu_stats["median_ms"]["total"])

    frame_paths = sorted(frames_dir.glob("frame_*.jpg"))
    n_frames = len(frame_paths)
    assert n_frames > 0, f"No frames found in {frames_dir}"

    runner = Kr260Yolo26(args.bundle, use_fpga_preproc=True)
    per_frame_ms = []
    per_frame_nn_ms = []
    per_frame_pp_ms = []
    per_frame_dets = []
    try:
        # Warmup on frame 0
        img0 = cv2.imread(str(frame_paths[0]))
        if args.crop_right_sq and img0.shape[1] > img0.shape[0]:
            img0 = img0[:, img0.shape[1] - img0.shape[0]:]
        for _ in range(3):
            runner.infer_frame(img0, conf_thresh=args.conf)

        t_wall0 = time.perf_counter()
        for idx, fp in enumerate(frame_paths):
            img = cv2.imread(str(fp))
            if args.crop_right_sq and img.shape[1] > img.shape[0]:
                img = img[:, img.shape[1] - img.shape[0]:]
            canvas, boxes, scores, clss, masks, t = runner.infer_frame(img, conf_thresh=args.conf)
            vis = draw_overlay(canvas, boxes, scores, clss, masks)
            cv2.imwrite(str(fpga_dir / f"fpga_{idx:04d}.jpg"), vis)
            per_frame_ms.append(t["total_ms"])
            per_frame_nn_ms.append(t["fpga_nn_hw_ms"])
            per_frame_pp_ms.append(t["fpga_postproc_hw_ms"])
            per_frame_dets.append(len(boxes))
        wall_sec = time.perf_counter() - t_wall0
    finally:
        runner.close()

    med_ms = float(np.median(per_frame_ms))
    med_nn = float(np.median(per_frame_nn_ms))
    med_pp = float(np.median(per_frame_pp_ms))
    fpga_fps = n_frames / wall_sec
    speedup = cpu_med_ms / med_ms

    stats = {
        "frames": n_frames,
        "wall_clock_sec": round(wall_sec, 3),
        "achieved_fps": round(fpga_fps, 2),
        "median_total_ms": round(med_ms, 3),
        "median_fpga_nn_hw_ms": round(med_nn, 3),
        "median_fpga_postproc_hw_ms": round(med_pp, 3),
        "mean_detections_per_frame": round(float(np.mean(per_frame_dets)), 2),
        "arm_cpu_median_ms": cpu_med_ms,
        "speedup_vs_arm_cpu": round(speedup, 2),
    }
    stats_path = args.demo_dir / "fpga_v2_100frames_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))

    # Build real-time-paced side-by-side comparison video (15 FPS output)
    # Duration = time for FPGA to finish all 100 frames + 2s hold at the end
    out_fps = 15.0
    fpga_cum_t = np.cumsum(np.array(per_frame_ms) / 1000.0)
    total_sim_sec = float(fpga_cum_t[-1]) + 2.0
    total_out_frames = int(round(total_sim_sec * out_fps))

    pane_w, pane_h = 480, 480
    sample_banner = put_banner(np.zeros((pane_h, pane_w, 3), dtype=np.uint8), "", "", (0, 0, 0))
    vid_h, vid_w = sample_banner.shape[0], pane_w * 2 + 8

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video), fourcc, out_fps, (vid_w, vid_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out_video}")

    cpu_cache = {}
    fpga_cache = {}

    def load_pane(cache, path, crop_right_sq=False):
        if path not in cache:
            im = cv2.imread(str(path))
            if crop_right_sq and im.shape[1] > im.shape[0]:
                im = im[:, im.shape[1] - im.shape[0]:]
            cache[path] = cv2.resize(im, (pane_w, pane_h), interpolation=cv2.INTER_LINEAR)
        return cache[path]

    for f_out in range(total_out_frames):
        t_now = f_out / out_fps

        # CPU frame index at real-time t_now
        cpu_idx = min(n_frames - 1, int(t_now * cpu_fps))
        cpu_img = load_pane(cpu_cache, cpu_dir / f"seg_{cpu_idx:04d}.jpg", crop_right_sq=args.crop_right_sq)
        cpu_pane = put_banner(
            cpu_img,
            f"KR260 ARM CPU (FP32)  |  Frame {cpu_idx+1:3d}/{n_frames}",
            f"{cpu_fps:.2f} FPS  ({cpu_med_ms:.1f} ms/frame)   t={t_now:4.1f}s",
            (40, 40, 140),
        )

        # FPGA frame index at real-time t_now
        fpga_idx = int(np.searchsorted(fpga_cum_t, t_now, side="right"))
        done = fpga_idx >= n_frames
        fpga_idx = min(n_frames - 1, fpga_idx)
        fpga_img = load_pane(fpga_cache, fpga_dir / f"fpga_{fpga_idx:04d}.jpg")
        status = "DONE!" if done else f"Frame {fpga_idx+1:3d}/{n_frames}"
        fpga_pane = put_banner(
            fpga_img,
            f"KR260 FPGA v2 (INT8)  |  {status}",
            f"{fpga_fps:.2f} FPS ({med_ms:.1f} ms/f, {speedup:.2f}x faster)  NN:{med_nn:.0f}ms PP:{med_pp:.0f}ms",
            (30, 115, 30),
        )

        frame_canvas = np.zeros((vid_h, vid_w, 3), dtype=np.uint8)
        frame_canvas[:, :pane_w] = cpu_pane
        frame_canvas[:, pane_w + 8:] = fpga_pane
        writer.write(frame_canvas)

    writer.release()
    print(f"Saved side-by-side demo video -> {out_video} ({total_out_frames} frames, {total_sim_sec:.1f}s)")


if __name__ == "__main__":
    main()
