#!/usr/bin/env python3
"""Dump one C3k2 layer of yolo26n-seg (fused weights + real activations at 320x320).
 
    python export_layers.py --weights yolo26n-seg.pt --layers 2,4,6,8,13,16,19,22 --images imgs/ --out dump
    (a single layer also works: --layers 4)
 
Each layer goes to <out>/l<layer>/ (the layout multi/c3k2_model_tb.cpp reads).
 
Writes little-endian float32 .bin files (no headers) into --out:
    cv1_w [2*CH][C1]            cv1_b [2*CH]
    bn{n}_c1_w [CH/2][CH][3][3] bn{n}_c1_b [CH/2]
    bn{n}_c2_w [CH][CH/2][3][3] bn{n}_c2_b [CH]      (Bottleneck; also the first half of attention blocks)
    attention blocks add a{n}_{qkv,proj,ffn1,ffn2}_{w,b} and a{n}_pe_{w,b} ([CH][9], depthwise 3x3)
    cv2_w [C2][(2+N)*CH]        cv2_b [C2]
    in_{k}.bin  [H][W][C1]      out_{k}.bin [H][W][C2]     (NHWC, one pair per image)
and meta.txt, which also prints the -D macros to use for the C++ build.
 
Supported inner blocks: plain Bottleneck (c3k=False) and C3k (c3k=True). Attention layers are rejected.
C3k files, per block n and Bottleneck j:  k{n}_cv1/cv2/cv3_{w,b},  k{n}_m{j}_c{1,2}_{w,b}.
"""
import argparse
import glob
import os
 
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.nn.modules.block import Bottleneck, C3k, PSABlock
 
IMGSZ = 320
 
 
def preprocess(path):
    """BGR image -> fixed 320x320 letterbox (gray 114), RGB, /255, NCHW float32."""
    bgr = cv2.imread(path)
    if bgr is None:
        raise RuntimeError(f"cannot read {path}")
    lb = LetterBox((IMGSZ, IMGSZ), auto=False)(image=bgr)  # auto=False -> always square
    rgb = lb[..., ::-1]
    x = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return torch.from_numpy(x)[None]
 
 
def save(out, name, t):
    a = t.detach().cpu().numpy().astype("<f4")
    a.tofile(os.path.join(out, name + ".bin"))
    return a.shape
 
 
def check_and_save_weights(layer, out):
    """Validate that the layer is a variant the hardware implements, dump its weights.
    Returns (inner, C1, CH, C2, N)."""
    if type(layer).__name__ != "C3k2":
        raise SystemExit("not a C3k2 layer")
    kinds = {type(m).__name__ for m in layer.m}
    if kinds == {"Bottleneck"}:
        inner = 0
    elif kinds == {"C3k"}:
        inner = 1
    elif kinds == {"Sequential"} and all(len(m) == 2 and isinstance(m[0], Bottleneck) and
                                         isinstance(m[1], PSABlock) for m in layer.m):
        inner = 2     # attn=True: Sequential(Bottleneck, PSABlock)
    else:
        raise SystemExit(f"inner blocks are {kinds}: supported are Bottleneck, C3k and "
                         "Sequential(Bottleneck, PSABlock)")
    for i, m in enumerate(layer.m):
        if inner == 2:
            bt, psa = m[0], m[1]
            at = psa.attn
            c = layer.c
            nh = max(c // 64, 1)
            assert at.num_heads == nh and at.head_dim == c // nh and at.key_dim == (c // nh) // 2, \
                "attention geometry differs from what the hardware code assumes"
            assert bt.cv1.conv.kernel_size == (3, 3) and bt.cv2.conv.kernel_size == (3, 3) and bt.add
            assert type(bt.cv1.act).__name__ == "SiLU" and type(bt.cv2.act).__name__ == "SiLU"
            assert at.qkv.conv.kernel_size == (1, 1) and at.qkv.conv.out_channels == c + 2 * nh * at.key_dim
            assert at.pe.conv.kernel_size == (3, 3) and at.pe.conv.groups == c, "pe is not depthwise 3x3"
            assert at.proj.conv.kernel_size == (1, 1)
            for cv in (at.qkv, at.pe, at.proj, psa.ffn[1]):
                assert type(cv.act).__name__ == "Identity", "expected a linear conv (act=False)"
            assert type(psa.ffn[0].act).__name__ == "SiLU"
            assert psa.ffn[0].conv.out_channels == 2 * c and psa.ffn[1].conv.in_channels == 2 * c
            assert psa.add, "PSABlock shortcut is off; hardware code assumes residual adds"
        elif inner == 0:
            if m.cv1.conv.kernel_size != (3, 3) or m.cv2.conv.kernel_size != (3, 3):
                raise SystemExit("bottleneck is not 3x3/3x3")
            if not m.add:
                raise SystemExit("bottleneck has no residual add; float model assumes shortcut=True")
            assert type(m.cv1.act).__name__ == "SiLU" and type(m.cv2.act).__name__ == "SiLU"
        else:
            hc = layer.c // 2
            assert len(m.m) == 2, f"C3k has {len(m.m)} bottlenecks, hardware code assumes 2"
            for cv, (ci, co) in ((m.cv1, (layer.c, hc)), (m.cv2, (layer.c, hc)),
                                 (m.cv3, (layer.c, layer.c))):
                assert cv.conv.kernel_size == (1, 1) and (cv.conv.in_channels, cv.conv.out_channels) == (ci, co), \
                    "unexpected C3k 1x1 conv shape"
                assert type(cv.act).__name__ == "SiLU"
            for bn in m.m:
                assert isinstance(bn, Bottleneck) and bn.add
                for cv in (bn.cv1, bn.cv2):
                    assert cv.conv.kernel_size == (3, 3) and cv.conv.in_channels == hc \
                        and cv.conv.out_channels == hc, "C3k bottleneck is not HC->HC 3x3"
                    assert type(cv.act).__name__ == "SiLU"
    assert layer.cv1.conv.kernel_size == (1, 1) and layer.cv2.conv.kernel_size == (1, 1)
    assert layer.cv1.conv.bias is not None, "model is not fused"
 
    N = len(layer.m)
    C1 = layer.cv1.conv.in_channels
    CH = layer.c
    C2 = layer.cv2.conv.out_channels
    assert layer.cv1.conv.out_channels == 2 * CH
    assert layer.cv2.conv.in_channels == (2 + N) * CH
 
    save(out, "cv1_w", layer.cv1.conv.weight[:, :, 0, 0])
    save(out, "cv1_b", layer.cv1.conv.bias)
    for n, m in enumerate(layer.m):
        if inner == 2:
            bt, psa = m[0], m[1]
            save(out, f"bn{n}_c1_w", bt.cv1.conv.weight)
            save(out, f"bn{n}_c1_b", bt.cv1.conv.bias)
            save(out, f"bn{n}_c2_w", bt.cv2.conv.weight)
            save(out, f"bn{n}_c2_b", bt.cv2.conv.bias)
            for nm, cv in (("qkv", psa.attn.qkv), ("proj", psa.attn.proj),
                           ("ffn1", psa.ffn[0]), ("ffn2", psa.ffn[1])):
                save(out, f"a{n}_{nm}_w", cv.conv.weight[:, :, 0, 0])
                save(out, f"a{n}_{nm}_b", cv.conv.bias)
            save(out, f"a{n}_pe_w", psa.attn.pe.conv.weight.reshape(layer.c, 9))   # [c][ky*3+kx]
            save(out, f"a{n}_pe_b", psa.attn.pe.conv.bias)
        elif inner == 0:
            save(out, f"bn{n}_c1_w", m.cv1.conv.weight)
            save(out, f"bn{n}_c1_b", m.cv1.conv.bias)
            save(out, f"bn{n}_c2_w", m.cv2.conv.weight)
            save(out, f"bn{n}_c2_b", m.cv2.conv.bias)
        else:
            for nm, cv in (("cv1", m.cv1), ("cv2", m.cv2), ("cv3", m.cv3)):
                save(out, f"k{n}_{nm}_w", cv.conv.weight[:, :, 0, 0])
                save(out, f"k{n}_{nm}_b", cv.conv.bias)
            for j, bn in enumerate(m.m):
                save(out, f"k{n}_m{j}_c1_w", bn.cv1.conv.weight)
                save(out, f"k{n}_m{j}_c1_b", bn.cv1.conv.bias)
                save(out, f"k{n}_m{j}_c2_w", bn.cv2.conv.weight)
                save(out, f"k{n}_m{j}_c2_b", bn.cv2.conv.bias)
    save(out, "cv2_w", layer.cv2.conv.weight[:, :, 0, 0])
    save(out, "cv2_b", layer.cv2.conv.bias)
    return inner, C1, CH, C2, N
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo26n-seg.pt")
    ap.add_argument("--layers", "--layer", dest="layers", required=True,
                    help="comma-separated indices in model.model, e.g. 2,4,6,8,13,16,19")
    ap.add_argument("--images", required=True, help="image file or folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num", type=int, default=9, help="images to dump (the last one is held out; one image is used twice)")
    a = ap.parse_args()
 
    layer_ids = [int(t) for t in a.layers.split(",")]
    yolo = YOLO(a.weights)
    net = yolo.model.eval().fuse()          # folds BN into the convs
 
    # ---- weights + checks for every requested layer ------------------------------------
    info = {}
    for L in layer_ids:
        out = os.path.join(a.out, f"l{L}")
        os.makedirs(out, exist_ok=True)
        print(f"layer {L}: {type(net.model[L]).__name__}")
        info[L] = check_and_save_weights(net.model[L], out)
 
    # ---- activations: one pass per image, hooks on all layers --------------------------
    cap = {}
    hooks = [net.model[L].register_forward_hook(
                 lambda mod, inp, out, L=L: cap.__setitem__(L, (inp[0], out)))
             for L in layer_ids]
    if os.path.isdir(a.images):
        files = sorted(sum((glob.glob(os.path.join(a.images, e))
                            for e in ("*.jpg", "*.jpeg", "*.png", "*.bmp")), []))
    else:
        files = [a.images]
    files = files[: a.num]
    if not files:
        raise SystemExit("no images found")
    if len(files) == 1:
        # Bring-up mode: calibrate on the one image and test on the same image. The SQNR numbers are
        # then optimistic (no held-out data), but the hardware-vs-model comparison is still valid.
        print("WARNING: only one image; it is used for both calibration and the held-out test")
        files = files * 2
 
    hw = {}
    with torch.no_grad():
        for k, f in enumerate(files):
            net(preprocess(f))
            for L in layer_ids:
                xi = cap[L][0][0].permute(1, 2, 0).contiguous()   # CHW -> HWC
                xo = cap[L][1][0].permute(1, 2, 0).contiguous()
                _, C1, _, C2, _ = info[L]
                assert xi.shape[2] == C1 and xo.shape[2] == C2 and xo.shape[:2] == xi.shape[:2]
                hw[L] = (xi.shape[0], xi.shape[1])
                out = os.path.join(a.out, f"l{L}")
                save(out, f"in_{k}", xi)
                save(out, f"out_{k}", xo)
            print(f"  image {k}: {os.path.basename(f)}")
    for h in hooks:
        h.remove()
 
    print("\nC3k2Layer<H, W, C1, CH, C2, N, INNER> for each layer (check against the table in "
          "multi/c3k2_model_tb.cpp):")
    for L in layer_ids:
        inner, C1, CH, C2, N = info[L]
        H, W = hw[L]
        print(f"  L{L}: C3k2Layer<{H}, {W}, {C1}, {CH}, {C2}, {N}, {inner}>")
        with open(os.path.join(a.out, f"l{L}", "meta.txt"), "w") as fh:
            fh.write(f"{H} {W} {C1} {CH} {C2} {N} {inner} {len(files)}\n")
    print(f"images dumped: {len(files)}   dump root: {a.out}")
 
 
if __name__ == "__main__":
    main()
 