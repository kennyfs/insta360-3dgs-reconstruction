#!/usr/bin/env python3
"""Top view and two elevations of some parts' surfaces in a box (building axes), for one or more configs side by side.
Usage: m2_region.py OUT.png --angle 24 --box u0,u1,v0,v1,z0,z1 --parts f1d,g2d --configs before=A.json after=B.json
"""
import argparse, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, transform_gaussians, transform_w2c  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--angle", type=float, default=24.0)
ap.add_argument("--box", required=True); ap.add_argument("--parts", default="f1d,g2d"); ap.add_argument("--configs", nargs="+", required=True)
a = ap.parse_args(); b = list(map(float, a.box.split(","))); lo, hi = np.array(b[0::2]), np.array(b[1::2])
th = np.radians(a.angle); R2 = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
rot = lambda X: np.c_[X[:, :2] @ R2.T, X[:, 2]]
cfgs = [c.split("=", 1) for c in a.configs]; parts = a.parts.split(","); cmap = plt.get_cmap("tab10")
fig, ax = plt.subplots(len(cfgs), 3, figsize=(30, 9 * len(cfgs)), squeeze=False)
for r, (tag, path) in enumerate(cfgs):
    P = {p["name"]: p for p in json.load(open(path))["parts"]}
    for i, n in enumerate(parts):
        A = transform_gaussians(read_ply(P[n]["ply"])[2], P[n]["sim3"])
        A = A[(1 / (1 + np.exp(-A[:, 51])) > 0.3) & (np.exp(A[:, 52:55]).max(1) < 0.15)]
        U = rot(A[:, :3]); U = U[np.all((U >= lo) & (U <= hi), 1)][::2]
        C = rot(np.array([(lambda W: -W[:3, :3].T @ W[:3, 3])(transform_w2c(f["w2c"], P[n]["sim3"]))
                          for f in json.load(open(os.path.join(P[n]["data"], "scene.json")))["frames"]]))
        C = C[np.all((C >= lo) & (C <= hi), 1)]
        for k, (x, y) in enumerate(((0, 1), (0, 2), (1, 2))):
            ax[r, k].scatter(U[:, x], U[:, y], s=0.15, color=cmap(i), alpha=0.35, label=n if k == 0 else None)
            ax[r, k].scatter(C[::4, x], C[::4, y], s=2, color=cmap(i), edgecolors="k", linewidths=0.2)
    for k, (x, y) in enumerate(((0, 1), (0, 2), (1, 2))):
        ax[r, k].set_aspect("equal"); ax[r, k].grid(True, lw=0.3); ax[r, k].set_xlabel("uvz"[x]); ax[r, k].set_ylabel("uvz"[y])
        ax[r, k].set_title(f"{tag}: " + ("top view", "elevation u-z (along the corridor)", "elevation v-z (across)")[k])
    ax[r, 0].legend(markerscale=20)
fig.tight_layout(); fig.savefig(a.out, dpi=55)
