#!/usr/bin/env python3
"""Top-down + side views of an SfM model: rig-frame trajectories per segment over a gray point cloud.
Usage: plot_sfm.py MODEL_DIR OUT_PNG [--ref L1C] [--title T]
Up = -mean(rig +y in world) (camera held upright -> rig +y ~ gravity). Horizontal axes = PCA of frame centres.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pycolmap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT2 = "#6b6b6b"
ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--ref", default="L1C")
ap.add_argument("--title", default="")
a = ap.parse_args()
r = pycolmap.Reconstruction(a.model)
cent, down, seg, frame = [], [], [], []
for img in r.images.values():
    if not img.has_pose or not img.name.startswith(a.ref + "/"):
        continue
    cw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
    R = cw.rotation.matrix()
    t = cw.translation
    cent.append(-R.T @ t)
    down.append(R.T @ np.array([0, 1.0, 0]))  # camera +y in world
    base = os.path.basename(img.name)[:-4]
    seg.append(base.split("_")[0])
    frame.append(int(base.split("_")[1]))
cent, down = np.array(cent), np.array(down)
up = -down.mean(0)
up /= np.linalg.norm(up)
ctr = cent.mean(0)
P = cent - ctr
Ph = P - np.outer(P @ up, up)
_, _, Vt = np.linalg.svd(Ph, full_matrices=False)
e1 = Vt[0] - (Vt[0] @ up) * up
e1 /= np.linalg.norm(e1)
e2 = np.cross(up, e1)
pts = np.array([p.xyz for p in r.points3D.values()])
if len(pts) > 60000:
    pts = pts[np.random.default_rng(0).choice(len(pts), 60000, replace=False)]
Q = pts - ctr
C = P
fig, axs = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={"width_ratios": [1.3, 1]})
lim = np.percentile(np.abs(np.c_[C @ e1, C @ e2]), 100) * 1.3 + 1e-6
for ax, (ax1, ax2, name) in zip(axs, [((e1, e2), None, "top-down (along PCA axes)"), ((e1, up), None, "side (horizontal axis 1 vs up)")]):
    u, v = ax1
    q = (np.abs(Q @ e1) < lim) & (np.abs(Q @ e2) < lim)
    ax.scatter(Q[q] @ u, Q[q] @ v, s=0.3, c="#b4b4b4", alpha=0.5, linewidths=0)
    for k, s in enumerate(sorted(set(seg))):
        m = np.array([x == s for x in seg])
        o = np.argsort(np.array(frame)[m])
        cc = C[m][o]
        ax.plot(cc @ u, cc @ v, "-", color=SERIES[k % 8], lw=2, label=f"{s} ({m.sum()} frames)")
        ax.plot((cc @ u)[:1], (cc @ v)[:1], "o", color=SERIES[k % 8], ms=8)
    ax.set_aspect("equal")
    ax.set_title(name, color=TEXT2, fontsize=11)
    ax.grid(color="#eeeeee", lw=0.8)
    for sp in ax.spines.values():
        sp.set_color("#dddddd")
    ax.tick_params(colors=TEXT2, labelsize=8)
axs[0].legend(loc="best", frameon=False, fontsize=10)
fig.suptitle(a.title or os.path.basename(a.model.rstrip("/")), fontsize=13)
fig.text(0.01, 0.01, f"units: SfM (rig baseline fixed at 2.05 cm -> ~metres). dots = segment start. points: {len(r.points3D)}", color=TEXT2, fontsize=9)
fig.tight_layout()
fig.savefig(a.out, dpi=110, facecolor="white")
span = np.ptp(C @ e1), np.ptp(C @ e2), np.ptp(C @ up)
print(json.dumps({"frames": len(C), "span_e1_e2_up": [round(float(x), 2) for x in span],
                  "up_consistency": float(np.linalg.norm(down.mean(0)))}))
