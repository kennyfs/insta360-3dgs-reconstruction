#!/usr/bin/env python3
"""Fail-closed masks for a small box (e.g. a person who must not be modelled): project the box's 8 corners into every
image of the given frame range and mask the convex hull (dilated), ignoring occlusion. Merges into existing masks.
Usage: box_masks.py SCENE.json BOX.json OUT_DIR --frames F0-F1 [--dilate 40]
  BOX.json: origin, u, v, z axes and u_range/v_range/z_range (same format as room_exclude.py), scene coordinates.
  OUT_DIR/<view>/<image>.png: 255 = exclude (same layout as room_exclude.py masks; person_masks2.py --extra).
"""
import argparse, json, os
import cv2, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("scene"); ap.add_argument("box"); ap.add_argument("out")
ap.add_argument("--frames", required=True); ap.add_argument("--dilate", type=int, default=40)
a = ap.parse_args()
f0, f1 = map(int, a.frames.split("-"))
S = json.load(open(a.scene)); B = json.load(open(a.box))
o = np.array(B["origin"]); ax = [np.array(B[k]) for k in "uvz"]
corners = np.array([o + ax[0] * u + ax[1] * v + ax[2] * z for u in B["u_range"] for v in B["v_range"] for z in B["z_range"]])
n = 0
for f in S["frames"]:
    fr = int(f["frame_key"].split("_")[1])
    if not f0 <= fr <= f1: continue
    W = np.array(f["w2c"]); pc = corners @ W[:3, :3].T + W[:3, 3]
    if (pc[:, 2] <= 0.05).any(): continue  # box (partly) behind the camera: not in this pinhole view
    fx, fy, cx, cy = f["K"]; uv = np.c_[fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy]
    w, h = f["w"], f["h"]
    if uv[:, 0].max() < 0 or uv[:, 1].max() < 0 or uv[:, 0].min() >= w or uv[:, 1].min() >= h: continue
    m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv).astype(np.int32)), 255)
    if a.dilate: m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.dilate + 1,) * 2))
    if not m.any(): continue
    p = os.path.join(a.out, f["image"] + ".png"); os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p): m = np.maximum(m, cv2.imread(p, cv2.IMREAD_GRAYSCALE))
    cv2.imwrite(p, m); n += 1
print(f"box masks written/merged: {n}")
