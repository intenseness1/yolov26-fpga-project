#!/usr/bin/env python3
"""
100-Frame YOLO26n-seg KR260 CPU Baseline & Real-Time FPS Simulation Tool.

Works directly on the AMD Kria KR260 (Ubuntu ARM64) or Mac/Linux with only
`ultralytics` (which includes OpenCV `cv2`) — no `ffmpeg` required.

Usage on KR260 (CPU baseline):
    python3 benchmark_100_frames.py --model yolo26n-seg.pt --imgsz 320

Usage after you also have FPGA FPS (builds FPGA sim + side-by-side comparison):
    python3 benchmark_100_frames.py --side-by-side --cpu-fps 6.5 --fpga-fps 55.0
"""

import argparse
import json
import math
import statistics
import time
import urllib.request
from pathlib import Path

import cv2

DEFAULT_VIDEOS = {
    "intel": "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/person-bicycle-car-detection.mp4",
    "ultralytics": "https://github.com/ultralytics/assets/releases/download/v0.0.0/solutions_ci_demo.mp4",
}


def download_video(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 10_000:
        print(f"[INFO] Using cached video: {dest}")
        return dest
    print(f"[INFO] Downloading {url} -> {dest} ...")
    urllib.request.urlretrieve(url, dest)
    print(f"[INFO] Downloaded {dest.stat().st_size / 1e6:.2f} MB")
    return dest


def extract_frames(video_path: Path, out_dir: Path, num_frames: int, start_sec: float) -> tuple[list[Path], float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Source video: {width}x{height} @ {src_fps:.2f} FPS ({total_frames} frames)")

    start_frame = min(int(start_sec * src_fps), max(0, total_frames - num_frames))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frame_paths: list[Path] = []
    for i in range(num_frames):
        ok, frame = cap.read()
        if not ok:
            break
        p = out_dir / f"frame_{i:04d}.jpg"
        cv2.imwrite(str(p), frame)
        frame_paths.append(p)
    cap.release()

    if len(frame_paths) < num_frames:
        print(f"[WARN] Extracted {len(frame_paths)}/{num_frames} frames (video ended early).")
    else:
        print(f"[INFO] Extracted {len(frame_paths)} frames starting at frame {start_frame} ({start_sec:.1f}s) -> {out_dir}")
    return frame_paths, src_fps


def draw_banner(img, text: str, color=(0, 255, 0)):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 36), (20, 20, 20), -1)
    cv2.putText(out, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return out


def write_realtime_sim(seg_dir: Path, num_frames: int, src_fps: float, achieved_fps: float, label: str, out_mp4: Path, color=(0, 255, 0)):
    first = cv2.imread(str(seg_dir / "seg_0000.jpg"))
    if first is None:
        raise RuntimeError(f"Missing segmented frames in {seg_dir}")
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))

    # Sample-and-hold: if achieved_fps < src_fps, hold each completed frame until the next finishes
    step = max(1.0, src_fps / max(achieved_fps, 0.01))
    cache = {}
    for t in range(num_frames):
        idx = min(num_frames - 1, int(math.floor(t / step) * step))
        if idx not in cache:
            cache[idx] = cv2.imread(str(seg_dir / f"seg_{idx:04d}.jpg"))
        frame = draw_banner(cache[idx], f"{label} | {achieved_fps:.1f} FPS (t={t/src_fps:.2f}s)", color=color)
        writer.write(frame)
    writer.release()
    print(f"[INFO] Wrote real-time simulation: {out_mp4} ({num_frames/src_fps:.2f}s @ {src_fps:.1f} FPS)")


def write_side_by_side(seg_dir: Path, num_frames: int, src_fps: float, cpu_fps: float, fpga_fps: float, out_mp4: Path):
    first = cv2.imread(str(seg_dir / "seg_0000.jpg"))
    if first is None:
        raise RuntimeError(f"Missing segmented frames in {seg_dir}")
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w * 2, h))

    step_cpu = max(1.0, src_fps / max(cpu_fps, 0.01))
    step_fpga = max(1.0, src_fps / max(fpga_fps, 0.01))
    cache = {}

    def get_frame(idx):
        if idx not in cache:
            cache[idx] = cv2.imread(str(seg_dir / f"seg_{idx:04d}.jpg"))
        return cache[idx]

    for t in range(num_frames):
        i_cpu = min(num_frames - 1, int(math.floor(t / step_cpu) * step_cpu))
        i_fpga = min(num_frames - 1, int(math.floor(t / step_fpga) * step_fpga))
        left = draw_banner(get_frame(i_cpu), f"KR260 ARM CPU: {cpu_fps:.1f} FPS", color=(60, 80, 255))
        right = draw_banner(get_frame(i_fpga), f"KR260 FPGA: {fpga_fps:.1f} FPS ({fpga_fps/max(cpu_fps,0.01):.1f}x)", color=(60, 255, 80))
        writer.write(cv2.hconcat([left, right]))
    writer.release()
    print(f"[INFO] Wrote side-by-side video: {out_mp4}")


def run_cpu_benchmark(model_path: str, frame_paths: list[Path], seg_dir: Path, imgsz: int, warmup: int):
    from ultralytics import YOLO

    seg_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(model_path)

    print(f"[INFO] Warming up ({warmup} runs) on CPU @ {imgsz}x{imgsz} ...")
    for i in range(warmup):
        model.predict(str(frame_paths[i % len(frame_paths)]), device="cpu", imgsz=imgsz, rect=False, verbose=False)

    # Preload images into RAM so disk I/O doesn't pollute inference timing
    images = [cv2.imread(str(p)) for p in frame_paths]

    pre_ms, inf_ms, post_ms = [], [], []
    print(f"[INFO] Running timed benchmark on {len(images)} frames ...")
    t0 = time.perf_counter()
    results = []
    for img in images:
        res = model.predict(img, device="cpu", imgsz=imgsz, rect=False, verbose=False)[0]
        results.append(res)
        s = res.speed
        pre_ms.append(s["preprocess"])
        inf_ms.append(s["inference"])
        post_ms.append(s["postprocess"])
    total_sec = time.perf_counter() - t0

    # Save rendered masks after timing so disk writes don't affect FPS
    for i, res in enumerate(results):
        cv2.imwrite(str(seg_dir / f"seg_{i:04d}.jpg"), res.plot())

    achieved_fps = len(images) / total_sec
    totals_ms = [a + b + c for a, b, c in zip(pre_ms, inf_ms, post_ms)]
    stats = {
        "model": model_path,
        "imgsz": imgsz,
        "num_frames": len(images),
        "wall_clock_sec": round(total_sec, 4),
        "achieved_fps": round(achieved_fps, 2),
        "median_ms": {
            "preprocess": round(statistics.median(pre_ms), 2),
            "inference": round(statistics.median(inf_ms), 2),
            "postprocess": round(statistics.median(post_ms), 2),
            "total": round(statistics.median(totals_ms), 2),
        },
        "mean_ms_total": round(statistics.mean(totals_ms), 2),
    }
    print("\n=== KR260 CPU BENCHMARK RESULTS ===")
    print(json.dumps(stats, indent=2))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path("demo_100"))
    ap.add_argument("--video", type=str, default="intel", help="'intel', 'ultralytics', or path/URL to an .mp4")
    ap.add_argument("--num-frames", type=int, default=100)
    ap.add_argument("--start-sec", type=float, default=2.0, help="Skip initial seconds to start on active motion")
    ap.add_argument("--model", type=str, default="yolo26n-seg.pt")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--side-by-side", action="store_true", help="Skip inference and render CPU vs FPGA comparison")
    ap.add_argument("--cpu-fps", type=float, default=None)
    ap.add_argument("--fpga-fps", type=float, default=None)
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = args.work_dir / "frames_100"
    seg_dir = args.work_dir / "seg_frames"
    meta_file = args.work_dir / "cpu_baseline_stats.json"

    if args.side_by_side:
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        src_fps = meta.get("source_fps", 30.0)
        n_frames = meta.get("num_frames", args.num_frames)
        cpu_fps = args.cpu_fps or meta.get("achieved_fps")
        if cpu_fps is None or args.fpga_fps is None:
            raise SystemExit("Provide --fpga-fps (and --cpu-fps if cpu_baseline_stats.json doesn't exist).")
        write_realtime_sim(seg_dir, n_frames, src_fps, args.fpga_fps, "KR260 FPGA", args.work_dir / "sim_fpga_realtime.mp4", color=(60, 255, 80))
        write_side_by_side(seg_dir, n_frames, src_fps, cpu_fps, args.fpga_fps, args.work_dir / "side_by_side_cpu_vs_fpga.mp4")
        return

    if args.video in DEFAULT_VIDEOS:
        video_path = download_video(DEFAULT_VIDEOS[args.video], args.work_dir / f"{args.video}.mp4")
    elif args.video.startswith("http"):
        video_path = download_video(args.video, args.work_dir / "custom.mp4")
    else:
        video_path = Path(args.video)

    frame_paths, src_fps = extract_frames(video_path, frames_dir, args.num_frames, args.start_sec)
    stats = run_cpu_benchmark(args.model, frame_paths, seg_dir, args.imgsz, args.warmup)
    stats["source_fps"] = round(src_fps, 2)
    meta_file.write_text(json.dumps(stats, indent=2))
    print(f"[INFO] Saved stats -> {meta_file}")

    write_realtime_sim(
        seg_dir,
        len(frame_paths),
        src_fps,
        stats["achieved_fps"],
        "KR260 ARM CPU",
        args.work_dir / "sim_cpu_realtime.mp4",
        color=(60, 80, 255),
    )


if __name__ == "__main__":
    main()
