#!/usr/bin/env python3
"""Camera height above the floor, from the sparse points straight below each camera (gravity-aligned model).
Used to put separately reconstructed parts on a common metric scale: the photographer holds the rig at about the same
height throughout, so scale_part = h_ref_metres / h_part.
Usage: floor_height.py MODEL_DIR GRAVITY_T.json [--ref L1C] [--cone_deg 12]
Per frame: points within cone_deg of straight down; the floor is the far end of their distance distribution
(90th percentile: furniture is closer). Prints the median over frames and per-segment medians.
"""
import argparse
import json

import numpy as np
import pycolmap

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("transform")
ap.add_argument("--ref", default="L1C")
ap.add_argument("--cone_deg", type=float, default=12.0)
ap.add_argument("--min_pts", type=int, default=8)
a = ap.parse_args()
T = np.array(json.load(open(a.transform))["T"])
r = pycolmap.Reconstruction(a.model)
P = np.array([p.xyz for p in r.points3D.values()]) @ T[:3, :3].T + T[:3, 3]
cos = np.cos(np.deg2rad(a.cone_deg))
hs = {}
for im in r.images.values():
    v, n = im.name.split("/")
    if v != a.ref:
        continue
    c = T[:3, :3] @ im.projection_center() + T[:3, 3]
    d = P - c
    dist = np.linalg.norm(d, axis=1)
    below = (-d[:, 2] / np.maximum(dist, 1e-9)) > cos
    if below.sum() < a.min_pts:
        continue
    hs.setdefault(n.split("_")[0], []).append(np.percentile(-d[below, 2], 90))
allh = np.concatenate([np.array(v) for v in hs.values()])
print(json.dumps({"median": float(np.median(allh)), "n": int(len(allh)),
                  "per_seg": {s: [round(float(np.median(v)), 3), len(v)] for s, v in sorted(hs.items())}}))
