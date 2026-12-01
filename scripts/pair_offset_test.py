#!/usr/bin/env python3
"""Check _00_/_10_ frame pairing: compare lens-overlap difference for _10_ frame offsets.
Usage: pair_offset_test.py F00 F10 FRAME OUTDIR"""
import os
import subprocess
import sys

import cv2
import numpy as np

cv2.setNumThreads(4)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from toyo.lens import load_rig  # noqa: E402

f00, f10, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
os.makedirs(out, exist_ok=True)


def grab(f, idx, path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-i", f, "-vf", f"select=eq(n\\,{idx})",
                    "-fps_mode", "passthrough", "-frames:v", "1", "-q:v", "2", path], check=True)
    return cv2.imread(path)


lenses = load_rig()
W, H = 1024, 512
lon = (np.arange(W) + 0.5) / W * 2 * np.pi - np.pi
lat = (np.arange(H) + 0.5) / H * np.pi - np.pi / 2
lon, lat = np.meshgrid(lon, lat)
rays = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1)
maps, valids = [], []
for lens in lenses:
    uv, valid, _ = lens.project(rays @ lens.R)  # v_cam = R^T v_rig  (row-vector form: v @ R)
    maps.append(uv.astype(np.float32))
    valids.append(valid)
both = valids[0] & valids[1]
im0 = grab(f00, n, f"{out}/l0_{n}.jpg")
e0 = cv2.remap(im0, maps[0][..., 0], maps[0][..., 1], cv2.INTER_LINEAR).astype(np.float32)
for off in (-2, -1, 0, 1, 2):
    im1 = grab(f10, n + off, f"{out}/l1_{n + off}.jpg")
    e1 = cv2.remap(im1, maps[1][..., 0], maps[1][..., 1], cv2.INTER_LINEAR).astype(np.float32)
    g0 = cv2.GaussianBlur(e0, (0, 0), 1.5)
    g1 = cv2.GaussianBlur(e1, (0, 0), 1.5)
    d = np.abs(g0 - g1).mean(-1)[both]
    print(f"frame {n} offset {off:+d}: mean abs diff {d.mean():.2f}  median {np.median(d):.2f}", flush=True)
