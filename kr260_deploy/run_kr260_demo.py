#!/usr/bin/env python3
"""End-to-end YOLO26n-seg (320x320 INT8) KR260 FPGA runner & benchmark.

Pipeline per frame:
  1. CPU  (OpenCV)       : Letterbox resize to 320x320
  2. FPGA (Preproc)      : norm_quant_stream_optimized (fallback to CPU if disabled)
  3. FPGA (Core NN)      : yolo26n_seg_top (224 ops, L0-L23 INT8)
  4. CPU  (NumPy)        : One-to-one head decode (boxes, scores, class IDs, mask coeffs)
  5. FPGA (Postproc)     : mask_proto_gemm + mask_upsample_bin_optimized -> binary masks
  6. CPU  (OpenCV)       : Draw boxes + masks for demo output / video
"""
import argparse
import ctypes
import fcntl
import json
import mmap
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

# Standard 80 COCO class names
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

KR260_MAX_OUTPUT_SLICES = 16


def _IOWR(type_char: str, nr: int, size: int) -> int:
    return (3 << 30) | (size << 16) | (ord(type_char) << 8) | nr


class Kr260YoloLoad(ctypes.Structure):
    _fields_ = [
        ("ops_u32", ctypes.c_uint64),
        ("weights_256", ctypes.c_uint64),
        ("weights_dw", ctypes.c_uint64),
        ("bias_folded", ctypes.c_uint64),
        ("requant_m", ctypes.c_uint64),
        ("requant_shift", ctypes.c_uint64),
        ("silu_luts", ctypes.c_uint64),
        ("res_luts", ctypes.c_uint64),
        ("arena_bytes", ctypes.c_uint32),
        ("ops_bytes", ctypes.c_uint32),
        ("weights_256_bytes", ctypes.c_uint32),
        ("weights_dw_bytes", ctypes.c_uint32),
        ("bias_bytes", ctypes.c_uint32),
        ("requant_m_bytes", ctypes.c_uint32),
        ("requant_shift_bytes", ctypes.c_uint32),
        ("silu_luts_bytes", ctypes.c_uint32),
        ("res_luts_bytes", ctypes.c_uint32),
        ("num_ops", ctypes.c_uint32),
        ("result", ctypes.c_int32),
    ]


class Kr260TensorSlice(ctypes.Structure):
    _fields_ = [
        ("arena_byte_off", ctypes.c_uint32),
        ("num_bytes", ctypes.c_uint32),
        ("user_ptr", ctypes.c_uint64),
    ]


class Kr260YoloInfer(ctypes.Structure):
    _fields_ = [
        ("input_ptr", ctypes.c_uint64),
        ("input_byte_off", ctypes.c_uint32),
        ("input_bytes", ctypes.c_uint32),
        ("num_outputs", ctypes.c_uint32),
        ("hw_time_us", ctypes.c_uint32),
        ("outputs", Kr260TensorSlice * KR260_MAX_OUTPUT_SLICES),
        ("result", ctypes.c_int32),
    ]


class Kr260YoloPreproc(ctypes.Structure):
    _fields_ = [
        ("bgr_u32", ctypes.c_uint64),
        ("out_r", ctypes.c_uint64),
        ("out_g", ctypes.c_uint64),
        ("out_b", ctypes.c_uint64),
        ("gain_q24", ctypes.c_uint32),
        ("zero_point", ctypes.c_int32),
        ("hw_time_us", ctypes.c_uint32),
        ("hw_status", ctypes.c_int32),
        ("result", ctypes.c_int32),
    ]


class Kr260YoloPostproc(ctypes.Structure):
    _fields_ = [
        ("prototypes", ctypes.c_uint64),
        ("coefficients", ctypes.c_uint64),
        ("boxes", ctypes.c_uint64),
        ("masks", ctypes.c_uint64),
        ("count", ctypes.c_uint32),
        ("hw_time_us", ctypes.c_uint32),
        ("hw_status", ctypes.c_int32),
        ("result", ctypes.c_int32),
    ]


IOCTL_LOAD_MODEL   = _IOWR("Z", 0, ctypes.sizeof(Kr260YoloLoad))
IOCTL_RUN_INFER    = _IOWR("Z", 1, ctypes.sizeof(Kr260YoloInfer))
IOCTL_RUN_PREPROC  = _IOWR("Z", 2, ctypes.sizeof(Kr260YoloPreproc))
IOCTL_RUN_POSTPROC = _IOWR("Z", 3, ctypes.sizeof(Kr260YoloPostproc))


def letterbox_320(img_bgr: np.ndarray):
    """Resize BGR image to 320x320 with Ultralytics letterbox padding (114)."""
    h0, w0 = img_bgr.shape[:2]
    r = min(320.0 / h0, 320.0 / w0)
    nw, nh = int(round(w0 * r)), int(round(h0 * r))
    dw, dh = (320 - nw) / 2.0, (320 - nh) / 2.0
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    canvas = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return canvas, r, (left, top)


class Kr260Yolo26:
    def __init__(self, bundle_dir: Path, dev_path: str = "/dev/kr260_yolo26", use_fpga_preproc: bool = True):
        self.bundle_dir = Path(bundle_dir)
        self.meta = json.loads((self.bundle_dir / "bundle_manifest.json").read_text())
        self.fd = open(dev_path, "r+b", buffering=0)
        self.use_fpga_preproc = use_fpga_preproc

        # Load binaries once into persistent DDR4 DMA buffers
        names = [
            "ops_u32.bin", "weights_256.bin", "weights_dw.bin",
            "bias_folded.bin", "requant_m.bin", "requant_shift.bin",
            "silu_luts.bin", "res_luts.bin",
        ]
        blobs = [np.fromfile(self.bundle_dir / n, dtype=np.uint8) for n in names]
        req = Kr260YoloLoad(
            ops_u32=blobs[0].ctypes.data,
            weights_256=blobs[1].ctypes.data,
            weights_dw=blobs[2].ctypes.data,
            bias_folded=blobs[3].ctypes.data,
            requant_m=blobs[4].ctypes.data,
            requant_shift=blobs[5].ctypes.data,
            silu_luts=blobs[6].ctypes.data,
            res_luts=blobs[7].ctypes.data,
            arena_bytes=self.meta["arena_words"] * 16,
            ops_bytes=blobs[0].nbytes,
            weights_256_bytes=blobs[1].nbytes,
            weights_dw_bytes=blobs[2].nbytes,
            bias_bytes=blobs[3].nbytes,
            requant_m_bytes=blobs[4].nbytes,
            requant_shift_bytes=blobs[5].nbytes,
            silu_luts_bytes=blobs[6].nbytes,
            res_luts_bytes=blobs[7].nbytes,
            num_ops=self.meta["num_ops"],
        )
        fcntl.ioctl(self.fd, IOCTL_LOAD_MODEL, req)
        if req.result != 0:
            raise RuntimeError(f"KR260_YOLO_LOAD_MODEL failed: {req.result}")

        # Zero-copy mmap of the kernel DMA-coherent activation arena (falls back cleanly if unsupported)
        self.arena_bytes = self.meta["arena_words"] * 16
        try:
            self.arena_mm = mmap.mmap(
                self.fd.fileno(), self.arena_bytes,
                flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
            self.arena_np = np.frombuffer(self.arena_mm, dtype=np.uint8)
        except OSError:
            self.arena_mm = None
            self.arena_np = None

        inp = self.meta["input"]
        self.in_scale = float(inp["scale"])
        self.in_zp = int(inp["zp"])
        self.in_byte_off = int(inp["off"]) * 16
        # gain_q24 = round((1 / (255 * scale)) * 2^24)
        self.gain_q24 = int(round((1.0 / (255.0 * self.in_scale)) * (1 << 24)))

        # Pre-allocate reusable host buffers (zero-copy views into mmap'd DMA arena when available)
        if self.arena_np is not None:
            in_end = self.in_byte_off + 320 * 320 * 16
            self.in_hwc16 = self.arena_np[self.in_byte_off:in_end].view(np.int8).reshape(320, 320, 16)
            self.in_hwc16.fill(0)
        else:
            self.in_hwc16 = np.zeros((320, 320, 16), dtype=np.int8)
        self.r_buf = np.empty((320, 320), dtype=np.int8)
        self.g_buf = np.empty((320, 320), dtype=np.int8)
        self.b_buf = np.empty((320, 320), dtype=np.int8)

        self.out_names = list(self.meta["outputs"].keys())
        self.out_bufs = {}
        self.out_slices = (Kr260TensorSlice * KR260_MAX_OUTPUT_SLICES)()
        for i, name in enumerate(self.out_names):
            m = self.meta["outputs"][name]
            blks = (((m["ch"] + 15) // 16) * 2) if m["fx16"] else ((m["ch"] + 15) // 16)
            nbytes = m["h"] * m["w"] * blks * 16
            off = m["off"] * 16
            if self.arena_np is not None:
                buf = self.arena_np[off:off + nbytes]
            else:
                buf = np.empty(nbytes, dtype=np.uint8)
            self.out_bufs[name] = buf
            self.out_slices[i] = Kr260TensorSlice(
                arena_byte_off=off,
                num_bytes=nbytes,
                user_ptr=buf.ctypes.data,
            )

    def close(self):
        if self.arena_mm is not None:
            self.arena_np = None
            self.in_hwc16 = None
            self.out_bufs = {}
            self.arena_mm.close()
            self.arena_mm = None
        self.fd.close()

    def quantize_input(self, canvas_bgr: np.ndarray):
        """Quantize 320x320 BGR canvas into self.in_hwc16 (via FPGA norm_quant or CPU)."""
        if self.use_fpga_preproc:
            # Pack BGR into uint32: (R<<16)|(G<<8)|B matching norm_quant_stream.cpp
            bgr_u32 = (
                (canvas_bgr[:, :, 2].astype(np.uint32) << 16)
                | (canvas_bgr[:, :, 1].astype(np.uint32) << 8)
                | canvas_bgr[:, :, 0].astype(np.uint32)
            )
            bgr_u32 = np.ascontiguousarray(bgr_u32)
            req = Kr260YoloPreproc(
                bgr_u32=bgr_u32.ctypes.data,
                out_r=self.r_buf.ctypes.data,
                out_g=self.g_buf.ctypes.data,
                out_b=self.b_buf.ctypes.data,
                gain_q24=self.gain_q24,
                zero_point=self.in_zp,
            )
            fcntl.ioctl(self.fd, IOCTL_RUN_PREPROC, req)
            if req.result == 0:
                self.in_hwc16[:, :, 0] = self.r_buf
                self.in_hwc16[:, :, 1] = self.g_buf
                self.in_hwc16[:, :, 2] = self.b_buf
                return req.hw_time_us / 1000.0
            # Fallback if norm_quant IP not present in bitstream
            self.use_fpga_preproc = False

        rgb = canvas_bgr[:, :, ::-1].astype(np.float32) * (1.0 / (255.0 * self.in_scale))
        self.in_hwc16[:, :, :3] = np.clip(np.round(rgb) + self.in_zp, -128, 127).astype(np.int8)
        return 0.0

    def infer_frame(self, img_bgr: np.ndarray, conf_thresh: float = 0.25):
        timings = {}
        t0 = time.perf_counter()
        canvas, ratio, (pad_x, pad_y) = letterbox_320(img_bgr)
        t1 = time.perf_counter()
        timings["cpu_letterbox_ms"] = (t1 - t0) * 1000.0

        fpga_pre_ms = self.quantize_input(canvas)
        t2 = time.perf_counter()
        timings["preproc_quant_ms"] = (t2 - t1) * 1000.0
        timings["fpga_preproc_hw_ms"] = fpga_pre_ms

        # Run full L0-L23 INT8 neural network on FPGA (zero-copy via mmap when available)
        if self.arena_mm is not None:
            inf = Kr260YoloInfer(
                input_ptr=0,
                input_byte_off=self.in_byte_off,
                input_bytes=0,
                num_outputs=0,
            )
        else:
            inf = Kr260YoloInfer(
                input_ptr=self.in_hwc16.ctypes.data,
                input_byte_off=self.in_byte_off,
                input_bytes=self.in_hwc16.nbytes,
                num_outputs=len(self.out_names),
                outputs=self.out_slices,
            )
        fcntl.ioctl(self.fd, IOCTL_RUN_INFER, inf)
        if inf.result != 0:
            raise RuntimeError(f"KR260_YOLO_RUN_INFER failed: {inf.result}")
        t3 = time.perf_counter()
        timings["fpga_nn_total_ms"] = (t3 - t2) * 1000.0
        timings["fpga_nn_hw_ms"] = inf.hw_time_us / 1000.0

        # Decode 10 head outputs on ARM CPU
        tensors = {}
        for name in self.out_names:
            m = self.meta["outputs"][name]
            h, w, ch = m["h"], m["w"], m["ch"]
            raw = self.out_bufs[name]
            if m["fx16"]:
                blks = ((ch + 15) // 16) * 2
                arr = raw.view(np.int16).reshape(h, w, blks * 8)[:, :, :ch].astype(np.float32) / 1024.0
            else:
                blks = (ch + 15) // 16
                arr = (raw.view(np.int8).reshape(h, w, blks * 16)[:, :, :ch].astype(np.float32) - m["zp"]) * m["scale"]
            tensors[name] = arr.transpose(2, 0, 1)  # CHW

        boxes_list, scores_list, cls_list, coeffs_list = [], [], [], []
        for idx, stride in enumerate((8, 16, 32)):
            b = tensors[f"box_p{idx + 3}"]
            c = tensors[f"cls_p{idx + 3}"]
            m = tensors[f"coeff_p{idx + 3}"]
            _, h, w = b.shape
            probs = 1.0 / (1.0 + np.exp(-np.clip(c, -30.0, 30.0)))
            best_cls = np.argmax(probs, axis=0)
            best_sc = np.max(probs, axis=0)
            ys, xs = np.where(best_sc >= conf_thresh)
            for y, x in zip(ys, xs):
                gx, gy = x + 0.5, y + 0.5
                x1 = np.clip((gx - b[0, y, x]) * stride, 0.0, 320.0)
                y1 = np.clip((gy - b[1, y, x]) * stride, 0.0, 320.0)
                x2 = np.clip((gx + b[2, y, x]) * stride, 0.0, 320.0)
                y2 = np.clip((gy + b[3, y, x]) * stride, 0.0, 320.0)
                boxes_list.append([x1, y1, x2, y2])
                scores_list.append(float(best_sc[y, x]))
                cls_list.append(int(best_cls[y, x]))
                coeffs_list.append(m[:, y, x])
        t4 = time.perf_counter()
        timings["cpu_decode_ms"] = (t4 - t3) * 1000.0

        # Run FPGA postprocessing (mask_proto_gemm + mask_upsample_bin_optimized)
        k = len(boxes_list)
        if k > 0:
            order = np.argsort(scores_list)[::-1][:300]
            boxes = np.ascontiguousarray(np.array([boxes_list[i] for i in order], dtype=np.float32))
            scores = np.array([scores_list[i] for i in order], dtype=np.float32)
            clss = np.array([cls_list[i] for i in order], dtype=np.int32)
            coeffs = np.ascontiguousarray(np.array([coeffs_list[i] for i in order], dtype=np.float32))
            proto = np.ascontiguousarray(tensors["proto"], dtype=np.float32)
            masks = np.empty((len(order), 320, 320), dtype=np.uint8)

            pp = Kr260YoloPostproc(
                prototypes=proto.ctypes.data,
                coefficients=coeffs.ctypes.data,
                boxes=boxes.ctypes.data,
                masks=masks.ctypes.data,
                count=len(order),
            )
            fcntl.ioctl(self.fd, IOCTL_RUN_POSTPROC, pp)
            if pp.result != 0:
                raise RuntimeError(f"KR260_YOLO_RUN_POSTPROC failed: {pp.result} (hw={pp.hw_status})")
            timings["fpga_postproc_hw_ms"] = pp.hw_time_us / 1000.0
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            scores = np.zeros((0,), dtype=np.float32)
            clss = np.zeros((0,), dtype=np.int32)
            masks = np.zeros((0, 320, 320), dtype=np.uint8)
            timings["fpga_postproc_hw_ms"] = 0.0

        t5 = time.perf_counter()
        timings["fpga_postproc_total_ms"] = (t5 - t4) * 1000.0
        timings["total_ms"] = (t5 - t0) * 1000.0
        return canvas, boxes, scores, clss, masks, timings

    def benchmark_pipelined(self, img_bgr: np.ndarray, n_frames: int, conf_thresh: float = 0.25):
        """3-stage overlapped pipeline: Stage 1 (preproc) | Stage 2 (NN+decode) | Stage 3 (postproc)."""
        q_pre_to_nn = queue.Queue(maxsize=2)
        q_nn_to_pp = queue.Queue(maxsize=2)
        errors = []
        nn_hw_ms, pp_hw_ms = [], []

        def stage_preproc():
            try:
                r_b = np.empty((320, 320), dtype=np.int8)
                g_b = np.empty((320, 320), dtype=np.int8)
                b_b = np.empty((320, 320), dtype=np.int8)
                for _ in range(n_frames):
                    canvas, _, _ = letterbox_320(img_bgr)
                    hwc16 = np.zeros((320, 320, 16), dtype=np.int8)
                    if self.use_fpga_preproc:
                        bgr_u32 = np.ascontiguousarray(
                            (canvas[:, :, 2].astype(np.uint32) << 16)
                            | (canvas[:, :, 1].astype(np.uint32) << 8)
                            | canvas[:, :, 0].astype(np.uint32)
                        )
                        req = Kr260YoloPreproc(
                            bgr_u32=bgr_u32.ctypes.data, out_r=r_b.ctypes.data,
                            out_g=g_b.ctypes.data, out_b=b_b.ctypes.data,
                            gain_q24=self.gain_q24, zero_point=self.in_zp,
                        )
                        fcntl.ioctl(self.fd, IOCTL_RUN_PREPROC, req)
                        if req.result == 0:
                            hwc16[:, :, 0] = r_b
                            hwc16[:, :, 1] = g_b
                            hwc16[:, :, 2] = b_b
                        else:
                            rgb = canvas[:, :, ::-1].astype(np.float32) * (1.0 / (255.0 * self.in_scale))
                            hwc16[:, :, :3] = np.clip(np.round(rgb) + self.in_zp, -128, 127).astype(np.int8)
                    else:
                        rgb = canvas[:, :, ::-1].astype(np.float32) * (1.0 / (255.0 * self.in_scale))
                        hwc16[:, :, :3] = np.clip(np.round(rgb) + self.in_zp, -128, 127).astype(np.int8)
                    q_pre_to_nn.put(hwc16)
            except Exception as e:
                errors.append(e)
            finally:
                q_pre_to_nn.put(None)

        # Double-buffer raw output arrays so stage_nn immediately kicks off the next FPGA frame
        # while stage_postproc runs NumPy decode + FPGA mask postproc in parallel.
        out_slots = []
        for _ in range(2):
            bufs = {name: np.empty_like(self.out_bufs[name]) for name in self.out_names}
            slices = (Kr260TensorSlice * KR260_MAX_OUTPUT_SLICES)()
            for i, name in enumerate(self.out_names):
                slices[i].arena_byte_off = self.out_slices[i].arena_byte_off
                slices[i].num_bytes = self.out_slices[i].num_bytes
                slices[i].user_ptr = bufs[name].ctypes.data
            out_slots.append((bufs, slices))
        q_free_slots = queue.Queue(maxsize=2)
        q_free_slots.put(0)
        q_free_slots.put(1)

        def stage_nn():
            try:
                while True:
                    hwc16 = q_pre_to_nn.get()
                    if hwc16 is None:
                        break
                    slot = q_free_slots.get()
                    bufs, slices = out_slots[slot]
                    if self.arena_np is not None:
                        inf = Kr260YoloInfer(
                            input_ptr=hwc16.ctypes.data, input_byte_off=self.in_byte_off,
                            input_bytes=hwc16.nbytes, num_outputs=0,
                        )
                        fcntl.ioctl(self.fd, IOCTL_RUN_INFER, inf)
                        if inf.result != 0:
                            raise RuntimeError(f"KR260_YOLO_RUN_INFER failed: {inf.result}")
                        for name in self.out_names:
                            np.copyto(bufs[name], self.out_bufs[name])
                    else:
                        inf = Kr260YoloInfer(
                            input_ptr=hwc16.ctypes.data, input_byte_off=self.in_byte_off,
                            input_bytes=hwc16.nbytes, num_outputs=len(self.out_names),
                            outputs=slices,
                        )
                        fcntl.ioctl(self.fd, IOCTL_RUN_INFER, inf)
                        if inf.result != 0:
                            raise RuntimeError(f"KR260_YOLO_RUN_INFER failed: {inf.result}")
                    nn_hw_ms.append(inf.hw_time_us / 1000.0)
                    q_nn_to_pp.put(slot)
            except Exception as e:
                errors.append(e)
            finally:
                q_nn_to_pp.put(None)

        def stage_postproc():
            try:
                while True:
                    slot = q_nn_to_pp.get()
                    if slot is None:
                        break
                    raw_bufs, _ = out_slots[slot]
                    tensors = {}
                    for name in self.out_names:
                        m = self.meta["outputs"][name]
                        h, w, ch = m["h"], m["w"], m["ch"]
                        raw = raw_bufs[name]
                        if m["fx16"]:
                            blks = ((ch + 15) // 16) * 2
                            arr = raw.view(np.int16).reshape(h, w, blks * 8)[:, :, :ch].astype(np.float32) / 1024.0
                        else:
                            blks = (ch + 15) // 16
                            arr = (raw.view(np.int8).reshape(h, w, blks * 16)[:, :, :ch].astype(np.float32) - m["zp"]) * m["scale"]
                        tensors[name] = arr.transpose(2, 0, 1)
                    q_free_slots.put(slot)

                    boxes_l, scores_l, coeffs_l = [], [], []
                    for idx, stride in enumerate((8, 16, 32)):
                        b, c, m = tensors[f"box_p{idx+3}"], tensors[f"cls_p{idx+3}"], tensors[f"coeff_p{idx+3}"]
                        probs = 1.0 / (1.0 + np.exp(-np.clip(c, -30.0, 30.0)))
                        best_sc = np.max(probs, axis=0)
                        ys, xs = np.where(best_sc >= conf_thresh)
                        for y, x in zip(ys, xs):
                            gx, gy = x + 0.5, y + 0.5
                            boxes_l.append([
                                np.clip((gx - b[0, y, x]) * stride, 0.0, 320.0),
                                np.clip((gy - b[1, y, x]) * stride, 0.0, 320.0),
                                np.clip((gx + b[2, y, x]) * stride, 0.0, 320.0),
                                np.clip((gy + b[3, y, x]) * stride, 0.0, 320.0),
                            ])
                            scores_l.append(float(best_sc[y, x]))
                            coeffs_l.append(m[:, y, x])
                    if not boxes_l:
                        pp_hw_ms.append(0.0)
                        continue
                    order = np.argsort(scores_l)[::-1][:300]
                    boxes = np.ascontiguousarray(np.array([boxes_l[i] for i in order], dtype=np.float32))
                    coeffs = np.ascontiguousarray(np.array([coeffs_l[i] for i in order], dtype=np.float32))
                    proto = np.ascontiguousarray(tensors["proto"], dtype=np.float32)
                    masks = np.empty((len(boxes), 320, 320), dtype=np.uint8)
                    pp = Kr260YoloPostproc(
                        prototypes=proto.ctypes.data, coefficients=coeffs.ctypes.data,
                        boxes=boxes.ctypes.data, masks=masks.ctypes.data, count=len(boxes),
                    )
                    fcntl.ioctl(self.fd, IOCTL_RUN_POSTPROC, pp)
                    if pp.result != 0:
                        raise RuntimeError(f"KR260_YOLO_RUN_POSTPROC failed: {pp.result}")
                    pp_hw_ms.append(pp.hw_time_us / 1000.0)
            except Exception as e:
                errors.append(e)

        t0 = time.perf_counter()
        threads = [
            threading.Thread(target=stage_preproc),
            threading.Thread(target=stage_nn),
            threading.Thread(target=stage_postproc),
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if errors:
            raise errors[0]
        avg_ms = wall_ms / n_frames
        return {
            "frames": n_frames,
            "pipelined": True,
            "avg_ms_per_frame": round(avg_ms, 3),
            "throughput_fps": round(1000.0 / avg_ms, 2),
            "median_fpga_nn_hw_ms": round(float(np.median(nn_hw_ms)), 3),
            "median_fpga_postproc_hw_ms": round(float(np.median(pp_hw_ms)), 3),
            "speedup_vs_arm_cpu_baseline": round(1015.73 / avg_ms, 2),
        }


def draw_overlay(canvas: np.ndarray, boxes, scores, clss, masks) -> np.ndarray:
    vis = canvas.copy()
    palette = [(0, 255, 0), (255, 128, 0), (0, 128, 255), (255, 0, 255), (0, 255, 255)]
    for i in range(len(boxes)):
        color = palette[i % len(palette)]
        m = masks[i] > 0
        vis[m] = (vis[m] * 0.55 + np.array(color, dtype=np.float32) * 0.45).astype(np.uint8)
        x1, y1, x2, y2 = [int(round(v)) for v in boxes[i]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        name = COCO_NAMES[clss[i]] if 0 <= clss[i] < len(COCO_NAMES) else str(clss[i])
        label = f"{name} {scores[i]:.2f}"
        cv2.putText(vis, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return vis


def _dist_stats(vals) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "min": round(float(np.min(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
        "median": round(float(np.median(arr)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(np.max(arr)), 3),
        "std": round(float(np.std(arr)), 3),
    }


def _summarize_timings(all_t: list, det_counts: list, runner: Kr260Yolo26, conf: float) -> dict:
    totals = [x["total_ms"] for x in all_t]
    med_ms = float(np.median(totals))
    mean_ms = float(np.mean(totals))
    stage_keys = [
        "cpu_letterbox_ms",
        "preproc_quant_ms",
        "fpga_preproc_hw_ms",
        "fpga_nn_total_ms",
        "fpga_nn_hw_ms",
        "cpu_decode_ms",
        "fpga_postproc_total_ms",
        "fpga_postproc_hw_ms",
    ]
    stage_breakdown = {}
    for k in stage_keys:
        vals = [x[k] for x in all_t if k in x]
        if vals:
            stage_breakdown[k] = _dist_stats(vals)

    # Non-overlapping end-to-end stage shares (sum ~= 100%)
    e2e_keys = ["cpu_letterbox_ms", "preproc_quant_ms", "fpga_nn_total_ms", "cpu_decode_ms", "fpga_postproc_total_ms"]
    stage_share_pct = {
        k: round(100.0 * float(np.median([x.get(k, 0.0) for x in all_t])) / med_ms, 2)
        for k in e2e_keys
    }

    return {
        "frames": len(all_t),
        "pipelined": False,
        "mmap_zero_copy": runner.arena_mm is not None,
        "preproc_mode": "fpga" if runner.use_fpga_preproc else "cpu",
        "conf_thresh": conf,
        "median_total_ms": round(med_ms, 3),
        "mean_total_ms": round(mean_ms, 3),
        "median_fps": round(1000.0 / med_ms, 2),
        "mean_fps": round(1000.0 / mean_ms, 2),
        "median_fpga_nn_hw_ms": round(float(np.median([x["fpga_nn_hw_ms"] for x in all_t])), 3),
        "median_fpga_postproc_hw_ms": round(float(np.median([x["fpga_postproc_hw_ms"] for x in all_t])), 3),
        "speedup_vs_arm_cpu_baseline": round(1015.73 / med_ms, 2),
        "total_ms_dist": _dist_stats(totals),
        "stage_breakdown_ms": stage_breakdown,
        "stage_share_pct": stage_share_pct,
        "detections": {
            "mean": round(float(np.mean(det_counts)), 2),
            "min": int(np.min(det_counts)),
            "max": int(np.max(det_counts)),
            "frames_with_detections": int(sum(1 for c in det_counts if c > 0)),
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True, help="Path to yolo_top_bundle directory")
    ap.add_argument("--image", type=Path, default=None, help="Input image (e.g. bus.jpg)")
    ap.add_argument("--image-dir", type=Path, default=None, help="Directory of test images for dataset benchmark")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--benchmark", type=int, default=0, help="Run N frames and report FPS/latency")
    ap.add_argument("--save-vis", type=Path, default=None, help="Save annotated 320x320 PNG/JPG")
    ap.add_argument("--save-stats", type=Path, default=None, help="Save JSON timing stats")
    ap.add_argument("--cpu-preproc", action="store_true", help="Force CPU input quantization")
    ap.add_argument("--pipeline", action="store_true", help="Use 3-stage overlapped FPGA frame pipelining for --benchmark")
    args = ap.parse_args()

    if args.image is None and args.image_dir is None:
        raise SystemExit("Provide either --image or --image-dir")

    runner = Kr260Yolo26(args.bundle, use_fpga_preproc=not args.cpu_preproc)
    try:
        if args.image_dir is not None:
            paths = sorted(
                p for p in args.image_dir.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            )
            if not paths:
                raise SystemExit(f"No images found in {args.image_dir}")
            # Warmup on first image
            img0 = cv2.imread(str(paths[0]))
            for _ in range(3):
                runner.infer_frame(img0, conf_thresh=args.conf)
            all_t, det_counts = [], []
            for p in paths:
                im = cv2.imread(str(p))
                if im is None:
                    continue
                _, boxes, _, _, _, t = runner.infer_frame(im, conf_thresh=args.conf)
                all_t.append(t)
                det_counts.append(len(boxes))
            stats = _summarize_timings(all_t, det_counts, runner, args.conf)
            stats["dataset_dir"] = str(args.image_dir)
            print(json.dumps(stats, indent=2))
            if args.save_stats:
                args.save_stats.write_text(json.dumps(stats, indent=2) + "\n")
            return

        img = cv2.imread(str(args.image))
        if img is None:
            raise SystemExit(f"Cannot read image: {args.image}")

        canvas, boxes, scores, clss, masks, t = runner.infer_frame(img, conf_thresh=args.conf)
        print(f"Detected {len(boxes)} objects in {t['total_ms']:.2f} ms "
              f"(FPGA NN: {t['fpga_nn_hw_ms']:.2f} ms, FPGA postproc: {t['fpga_postproc_hw_ms']:.2f} ms)")
        for i in range(len(boxes)):
            name = COCO_NAMES[clss[i]] if 0 <= clss[i] < len(COCO_NAMES) else str(clss[i])
            print(f"  [{i}] {name:12s} conf={scores[i]:.3f} box={np.round(boxes[i], 1).tolist()} mask_px={int((masks[i] > 0).sum())}")

        if args.save_vis:
            vis = draw_overlay(canvas, boxes, scores, clss, masks)
            cv2.imwrite(str(args.save_vis), vis)
            print(f"Saved visualization -> {args.save_vis}")

        if args.benchmark > 0:
            # Warmup
            for _ in range(3):
                runner.infer_frame(img, conf_thresh=args.conf)
            if args.pipeline:
                stats = runner.benchmark_pipelined(img, args.benchmark, conf_thresh=args.conf)
                stats["mmap_zero_copy"] = runner.arena_mm is not None
                stats["preproc_mode"] = "fpga" if runner.use_fpga_preproc else "cpu"
                stats["conf_thresh"] = args.conf
            else:
                all_t, det_counts = [], []
                for _ in range(args.benchmark):
                    _, b, _, _, _, ft = runner.infer_frame(img, conf_thresh=args.conf)
                    all_t.append(ft)
                    det_counts.append(len(b))
                stats = _summarize_timings(all_t, det_counts, runner, args.conf)
            print(json.dumps(stats, indent=2))
            if args.save_stats:
                args.save_stats.write_text(json.dumps(stats, indent=2) + "\n")
    finally:
        runner.close()


if __name__ == "__main__":
    main()
