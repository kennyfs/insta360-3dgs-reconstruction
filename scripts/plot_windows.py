#!/usr/bin/env python3
"""Top-down plot of sparse points coloured by time window (aliasing check from the Kaigake run): only points whose whole track lies in
one window of consecutive frames. Rooms or corridors that wrongly overlap show up as different colours on top of each other.
Usage: plot_windows.py MODEL GRAVITY_JSON OUT_PNG [--win_s 10] [--fps 29.97]
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pycolmap  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("transform")
ap.add_argument("out")
ap.add_argument("--win_s", type=float, default=10.0)
ap.add_argument("--fps", type=float, default=29.97)
ap.add_argument("--keep", default="", help="only frames SEG:FROM-TO,... (points must have their whole track there)")
a = ap.parse_args()
KEEP = [(k.split(":")[0], *map(int, k.split(":")[1].split("-"))) for k in a.keep.split(",") if k]
def kept(n):
    s0, f0 = n.split("/")[1][:3], int(n.split("/")[1][4:10])
    return not KEEP or any(s0 == s and lo <= f0 <= hi for s, lo, hi in KEEP)
T = np.array(json.load(open(a.transform))["T"])
r = pycolmap.Reconstruction(a.model)
ims = {i: im for i, im in r.images.items() if kept(im.name)}
segs = sorted({im.name.split("/")[1][:3] for im in ims.values()})
t_of = {}
off = 0.0
for s in segs:
    fr = sorted({int(im.name.split("/")[1][4:10]) for im in ims.values() if im.name.split("/")[1][:3] == s})
    for f in fr:
        t_of[(s, f)] = off + (f - fr[0]) / a.fps
    off += (fr[-1] - fr[0]) / a.fps + 30
img_t = {im.image_id: t_of[(im.name.split("/")[1][:3], int(im.name.split("/")[1][4:10]))] for im in ims.values()}
xyz, w = [], []
for p in r.points3D.values():
    if any(e.image_id not in img_t for e in p.track.elements):
        continue
    ts = [img_t[e.image_id] for e in p.track.elements]
    wi = np.floor(np.array(ts) / a.win_s)
    if wi.min() == wi.max():
        xyz.append(p.xyz); w.append(wi[0])
xyz = np.array(xyz) @ T[:3, :3].T + T[:3, 3]; w = np.array(w)
cam = np.array([T[:3, :3] @ im.projection_center() + T[:3, 3] for im in ims.values() if im.name.startswith("L1C/")])
lo, hi = np.percentile(xyz[:, :2], [1, 99], axis=0)
sel = np.all((xyz[:, :2] > lo - 2) & (xyz[:, :2] < hi + 2), axis=1)
fig, ax = plt.subplots(figsize=(12, 12))
sc = ax.scatter(xyz[sel, 0], xyz[sel, 1], c=w[sel], s=0.3, cmap="turbo", linewidths=0)
ax.plot(cam[:, 0], cam[:, 1], ".", color="k", ms=1)
ax.set_aspect("equal"); fig.colorbar(sc, label=f"window ({a.win_s:.0f} s)"); ax.set_title(f"points by time window ({sel.sum()} pts)")
fig.tight_layout(); fig.savefig(a.out, dpi=70)
