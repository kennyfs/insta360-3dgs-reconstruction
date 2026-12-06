#!/usr/bin/env python3
"""Estimate gravity (up) for a SfM model from architecture, and write a similarity transform for export_scene.py.
Usage: gravity_align.py MODEL OUT_T_JSON [--view L1C] [--plot OUT.png]
1. Initial up = -mean(+y axis of VIEW cameras) (camera roughly upright; ~20 deg per-frame scatter on Toyosato).
2. Local PCA normals (k=16) of well-observed points; keep planar patches.
3. Iteratively: up = principal direction of normals within 25 deg of +-up (floors/ceilings), checked against
   walls (normals within 25 deg of horizontal should have mean |n.up| -> 0).
Output T: world -> gravity-aligned world (up = +Z, origin = camera centroid, scale 1).
"""
import argparse
import json

import numpy as np
import pycolmap
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--view", default="L1C")
ap.add_argument("--k", type=int, default=16)
ap.add_argument("--plot", default="")
ap.add_argument("--init", default="camy", choices=["camy", "pca"],
                help="initial up: camy = -mean(camera +y) (camera held upright, Toyosato); pca = smallest principal axis of "
                     "the camera path (walking on floors; for tilted mounts such as Kaigake's backpack pole), sign from camy")
ap.add_argument("--fwd_view", default="", help="view whose forward axis defines +x (default --view)")
a = ap.parse_args()
r = pycolmap.Reconstruction(a.model)
P = np.array([p.xyz for p in r.points3D.values()])
err = np.array([p.error for p in r.points3D.values()])
tl = np.array([p.track.length() for p in r.points3D.values()])
C, Y = [], []
for img in r.images.values():
    if img.name.startswith(a.view + "/"):
        cw = img.cam_from_world()
        R, t = cw.rotation.matrix(), np.asarray(cw.translation)
        C.append(-R.T @ t)
        Y.append(R[1])
C, Y = np.array(C), np.array(Y)
up0 = -Y.mean(0)
up0 /= np.linalg.norm(up0)
if a.init == "pca":
    ev_, EV_ = np.linalg.eigh(np.cov((C - C.mean(0)).T))
    pc = EV_[:, 0] * np.sign(EV_[:, 0] @ up0)
    print(f"init pca: path std {np.sqrt(ev_).round(2)}, angle to camy init {np.degrees(np.arccos(np.clip(pc @ up0, -1, 1))):.1f} deg")
    up0 = pc
# keep points near the cameras (outdoor far points are noisy)
cen = C.mean(0)
dmax = np.percentile(np.linalg.norm(C - cen, axis=1), 100) + 15
good = (tl >= 4) & (err < 1.5) & (np.linalg.norm(P - cen, axis=1) < dmax)
Q = P[good]
tree = cKDTree(Q)
_, nn = tree.query(Q, k=a.k)
X = Q[nn] - Q[nn].mean(1, keepdims=True)
cov = np.einsum("nki,nkj->nij", X, X) / a.k
w, V = np.linalg.eigh(cov)  # ascending
N = V[:, :, 0]
planar = (w[:, 0] / (w[:, 1] + 1e-12) < 0.05) & (w[:, 1] / (w[:, 2] + 1e-12) > 0.2)
N = N[planar]
print(f"points {len(P)} used {len(Q)} planar {len(N)}")
up = up0.copy()
for it in range(6):
    c = N @ up
    hz = np.abs(c) > np.cos(np.radians(25))
    Nh = N[hz] * np.sign(c[hz])[:, None]
    # principal axis of horizontal-surface normals
    M = Nh.T @ Nh
    ev, EV = np.linalg.eigh(M)
    new = EV[:, -1] * np.sign(EV[:, -1] @ up)
    walls = np.abs(N @ new) < np.sin(np.radians(25))
    print(f"iter {it}: horiz-surface normals {hz.sum()}, change {np.degrees(np.arccos(np.clip(new @ up, -1, 1))):.2f} deg, "
          f"wall mean|n.up| {np.abs(N[walls] @ new).mean():.4f} (n={walls.sum()})")
    up = new
print(f"up0 -> up: {np.degrees(np.arccos(np.clip(up0 @ up, -1, 1))):.2f} deg")
# rotation world -> aligned with up -> +Z ; x axis = horizontal component of mean camera forward
f = Y.mean(0) * 0
fv = a.fwd_view or a.view
F = np.array([img.cam_from_world().rotation.matrix()[2] for img in r.images.values() if img.name.startswith(fv + "/")]).mean(0)
xh = F - (F @ up) * up
xh /= np.linalg.norm(xh)
yh = np.cross(up, xh)
Rw = np.stack([xh, yh, up])
T = np.eye(4)
T[:3, :3] = Rw
T[:3, 3] = -Rw @ cen
h = (C - cen) @ up
print(f"camera height (along up) range {h.min():.2f}..{h.max():.2f}")
json.dump({"T": T.tolist(), "up_world_old": up.tolist(), "up0_world_old": up0.tolist()}, open(a.out, "w"), indent=1)
if a.plot:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Ca = (C - cen) @ Rw.T
    Qa = (Q - cen) @ Rw.T
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    s = np.random.default_rng(0).choice(len(Qa), min(80000, len(Qa)), replace=False)
    ax[0].scatter(Qa[s, 0], Qa[s, 1], s=0.2, c="#9a9a9a")
    ax[0].plot(Ca[:, 0], Ca[:, 1], c="#257de0", lw=1.5)
    ax[0].set_aspect("equal"); ax[0].set_title("top-down (gravity-aligned)")
    ax[1].scatter(Qa[s, 0], Qa[s, 2], s=0.2, c="#9a9a9a")
    ax[1].plot(Ca[:, 0], Ca[:, 2], c="#257de0", lw=1.5)
    ax[1].set_aspect("equal"); ax[1].set_title("side: x vs up (m)")
    for x in ax:
        x.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(a.plot, dpi=110)
