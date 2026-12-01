#!/usr/bin/env python3
"""Sanity checks for a rig SfM model before export: walking speed (scale drift), heights (floors merged or split),
and a top-down / height plot per segment.
Usage: sfm_check.py MODEL_DIR GRAVITY_T.json OUT_PNG [--ref L1C] [--fps 29.97] [--vmax 1.5]
Image names are <VIEW>/<SEG>_<FRAME>.jpg. Speed between consecutive kept frames should be about 0.3-1.5 m/s indoors
(the rig baseline makes SfM units roughly metres). Prints per-segment speed and height quantiles and the fast stretches.
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pycolmap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("transform")
ap.add_argument("out")
ap.add_argument("--ref", default="L1C")
ap.add_argument("--fps", type=float, default=29.97)
ap.add_argument("--vmax", type=float, default=1.5)
a = ap.parse_args()
T = np.array(json.load(open(a.transform))["T"])
r = pycolmap.Reconstruction(a.model)
segs = {}
for im in r.images.values():
    v, n = im.name.split("/")
    if v != a.ref:
        continue
    s, f = n.split(".")[0].split("_")
    c = T[:3, :3] @ im.projection_center() + T[:3, 3]
    segs.setdefault(s, []).append((int(f), c))
pts = np.array([p.xyz for p in r.points3D.values()]) @ T[:3, :3].T + T[:3, 3]
fig, ax = plt.subplots(1, 3, figsize=(21, 7))
lo, hi = np.percentile(pts, [0.5, 99.5], axis=0)
sel = pts[np.all((pts > lo) & (pts < hi), axis=1)][::20]
ax[0].scatter(sel[:, 0], sel[:, 1], s=0.2, c="#bbbbbb", linewidths=0)
ax[1].scatter(sel[:, 0], sel[:, 2], s=0.2, c="#bbbbbb", linewidths=0)
off = 0
for k, s in enumerate(sorted(segs)):
    fr = np.array([f for f, _ in sorted(segs[s], key=lambda x: x[0])])
    c = np.array([c for _, c in sorted(segs[s], key=lambda x: x[0])])
    dt = np.diff(fr) / a.fps
    sp = np.linalg.norm(np.diff(c, axis=0), axis=1) / dt
    q = np.percentile(sp, [5, 50, 95, 100])
    z = np.percentile(c[:, 2], [0, 5, 50, 95, 100])
    print(f"{s}: frames {len(fr)}, path {np.linalg.norm(np.diff(c, axis=0), axis=1).sum():.0f} m, "
          f"speed p5/50/95/max {q[0]:.2f}/{q[1]:.2f}/{q[2]:.2f}/{q[3]:.2f} m/s, "
          f"height min/p5/50/p95/max {z[0]:.2f}/{z[1]:.2f}/{z[2]:.2f}/{z[3]:.2f}/{z[4]:.2f}")
    fast = np.where(sp > a.vmax)[0]
    if len(fast):
        runs = np.split(fast, np.where(np.diff(fast) > 1)[0] + 1)
        print("   fast:", ", ".join(f"{fr[x[0]]}-{fr[x[-1] + 1]} ({sp[x].max():.1f} m/s)" for x in runs[:12]),
              "..." if len(runs) > 12 else "")
    col = SERIES[k % len(SERIES)]
    ax[0].plot(c[:, 0], c[:, 1], color=col, lw=1.5, label=s)
    ax[0].plot(*c[0, :2], "o", color=col, ms=6)
    ax[1].plot(c[:, 0], c[:, 2], color=col, lw=1.5)
    ax[2].plot(off + np.arange(len(fr)), c[:, 2], color=col, lw=1.5, label=s)
    off += len(fr)
ax[0].set_aspect("equal"); ax[0].set_title("top-down (dot = segment start)"); ax[0].legend()
ax[1].set_aspect("equal"); ax[1].set_title("side: x vs height")
ax[2].set_title("camera height by kept-frame index"); ax[2].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(a.out, dpi=70)
