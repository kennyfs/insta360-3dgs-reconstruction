#!/usr/bin/env python3
"""Pinhole views from stitched equirect panoramas (e.g. ONE X2 photos exported by the Insta360 app).
Usage: pano_views.py OUT_ROOT PANO.jpg [PANO.jpg ...] [--size 1440] [--yaws 0,45,...] [--pitches 0] [--updown]
Writes OUT_ROOT/images/P<k>/<stem>.jpg, one folder per view direction (same intrinsics as the video rig: f = size/2),
and OUT_ROOT/pano_views.json with each view's rotation (camera from pano frame; pano frame: x right, y down, z = yaw 0).
The panorama is a single central projection (the 2 cm lens baseline is ignored), so the views form an exact rig.
"""
import argparse
import json
import os

import cv2
import numpy as np

cv2.setNumThreads(2)
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("panos", nargs="+")
ap.add_argument("--size", type=int, default=1440)
ap.add_argument("--yaws", default="0,45,90,135,180,225,270,315")
ap.add_argument("--pitches", default="0")
ap.add_argument("--updown", action="store_true", help="also straight up and straight down")
a = ap.parse_args()
S, f = a.size, a.size / 2.0
c = (S - 1) / 2.0
uu, vv = np.meshgrid(np.arange(S), np.arange(S))
rays_cam = np.stack([(uu - c) / f, (vv - c) / f, np.ones_like(uu, dtype=float)], -1)


def rot(yaw, pitch):  # pano_from_cam: yaw about -y (up), then pitch about x (positive = look up)
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])
    return Ry @ Rx


dirs = [(float(y), float(p)) for p in a.pitches.split(",") for y in a.yaws.split(",")]
if a.updown:
    dirs += [(0.0, 90.0), (0.0, -90.0)]
meta = {"size": S, "f": f, "views": {}}
maps = []
for k, (yd, pd) in enumerate(dirs):
    R = rot(np.radians(yd), np.radians(pd))
    d = rays_cam @ R.T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    lon = np.arctan2(d[..., 0], d[..., 2])
    lat = np.arcsin(np.clip(d[..., 1], -1, 1))  # +y down
    maps.append((f"P{k}", lon, lat))
    meta["views"][f"P{k}"] = {"yaw_deg": yd, "pitch_deg": pd, "pano_from_cam": R.tolist()}
for pth in a.panos:
    im = cv2.imread(pth)
    H, W = im.shape[:2]
    stem = os.path.splitext(os.path.basename(pth))[0]
    for name, lon, lat in maps:
        mx = ((lon / (2 * np.pi) + 0.5) * W - 0.5).astype(np.float32)
        my = ((lat / np.pi + 0.5) * H - 0.5).astype(np.float32)
        out = cv2.remap(im, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        od = os.path.join(a.out, "images", name)
        os.makedirs(od, exist_ok=True)
        cv2.imwrite(os.path.join(od, f"{stem}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(pth, "->", len(maps), "views", flush=True)
json.dump(meta, open(os.path.join(a.out, "pano_views.json"), "w"), indent=1)
