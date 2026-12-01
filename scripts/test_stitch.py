#!/usr/bin/env python3
"""Calibrated equirect stitch test for the rotation convention.
Usage: test_stitch.py IMG00 IMG10 OUT_PREFIX [W]
Writes OUT_PREFIX_{A,B}.jpg: A = v_cam = R v_rig, B = v_cam = R^T v_rig.
Hard seam (nearest optical axis), plus a seam-zone diff image to judge alignment."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from toyo.lens import load_rig  # noqa: E402

im0 = cv2.imread(sys.argv[1])
im1 = cv2.imread(sys.argv[2])
prefix = sys.argv[3]
W = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
H = W // 2
lenses = load_rig()
lon = (np.arange(W) + 0.5) / W * 2 * np.pi - np.pi
lat = (np.arange(H) + 0.5) / H * np.pi - np.pi / 2
lon, lat = np.meshgrid(lon, lat)
# rig frame: x right, y down, z forward (lon=0, lat=0 -> +z; lat>0 -> down)
rays = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1)
for name, use_T in (("A", False), ("B", True)):
    outs, angs, valids = [], [], []
    for lens, im in zip(lenses, (im0, im1)):
        R = lens.R.T if use_T else lens.R
        rc = rays @ R.T
        uv, valid, ang = lens.project(rc)
        m = cv2.remap(im, uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT)
        outs.append(m)
        angs.append(np.where(valid, ang, 9))
        valids.append(valid)
    pick1 = angs[1] < angs[0]
    pano = np.where(pick1[..., None], outs[1], outs[0])
    both = valids[0] & valids[1]
    diff = np.zeros_like(pano)
    diff[both] = np.abs(outs[0][both].astype(int) - outs[1][both].astype(int)).astype(np.uint8)
    cv2.imwrite(f"{prefix}_{name}.jpg", pano, [cv2.IMWRITE_JPEG_QUALITY, 85])
    cv2.imwrite(f"{prefix}_{name}_overlapdiff.jpg", diff)
    print(name, "overlap px:", int(both.sum()), "mean abs diff in overlap:", float(diff[both].mean()) if both.any() else None)
