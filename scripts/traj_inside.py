#!/usr/bin/env python3
"""Cheap sanity check that the camera path stays inside the reconstructed rooms (gravity-aligned scene, z up).
Top-down occupancy grid of the sparse points in a height band around each camera:
  enclosure: share of 16 horizontal rays from the camera that hit an occupied cell within --ray_m (indoors ~1.0; a camera
             placed outside the walls, or in a misplaced copy of a room, sees walls on one side only);
  crossings: consecutive camera positions whose straight segment passes through a densely occupied cell (a wall).
Units: metres if the scene is metric (export transform), else model units scaled via --cell.
Usage: traj_inside.py SCENE_DIR (scene.json + points.npy from export_scene) [--cell 0.15] [--ray_m 25] [--band 1.0]
"""
import argparse
import collections
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("scene")
ap.add_argument("--view", default="L1C")
ap.add_argument("--cell", type=float, default=0.15)
ap.add_argument("--ray_m", type=float, default=25.0)
ap.add_argument("--below", type=float, default=0.3, help="points from this far below the camera height ...")
ap.add_argument("--above", type=float, default=0.8, help="... to this far above it (skips desks and benches, keeps walls)")
ap.add_argument("--min_pts", type=int, default=2, help="points per cell to count as occupied")
ap.add_argument("--wall_pts", type=int, default=6, help="points per cell to count as a wall for crossings")
ap.add_argument("--plot", default="", help="PNG: wall cells, path, crossings in red")
a = ap.parse_args()
sc = json.load(open(os.path.join(a.scene, "scene.json")))
P = np.load(os.path.join(a.scene, "points.npy"))[:, :3]
fr = sorted([f for f in sc["frames"] if f["view"] == a.view], key=lambda f: f["frame_key"])
W = np.array([f["w2c"] for f in fr])
C = -np.einsum("nji,nj->ni", W[:, :3, :3], W[:, :3, 3])
keys = [f["frame_key"] for f in fr]
lo = np.minimum(P[:, :2].min(0), C[:, :2].min(0)) - 1
ij = lambda xy: np.floor((xy - lo) / a.cell).astype(int)  # noqa: E731
shape = tuple(ij(np.maximum(P[:, :2].max(0), C[:, :2].max(0)) + 1) + 1)
if shape[0] * shape[1] > 4e8:
    raise SystemExit(f"grid too large {shape}: use a larger --cell")
ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
dirs = np.c_[np.cos(ang), np.sin(ang)]
steps = np.arange(a.cell, a.ray_m, a.cell)
zs = np.round(C[:, 2] / 0.5) * 0.5  # cache grids per 0.5 m camera-height bucket
grids = {}
def grid(z):
    if z not in grids:
        sel = (P[:, 2] > z - a.below) & (P[:, 2] < z + a.above)
        g = np.zeros(shape, np.int32)
        np.add.at(g, tuple(ij(P[sel, :2]).T), 1)
        grids[z] = g
    return grids[z]
enc = []
for c, z in zip(C, zs):
    g = grid(z)
    pts = c[None, None, :2] + dirs[:, None, :] * steps[None, :, None]
    q = ij(pts.reshape(-1, 2))
    ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < shape[0]) & (q[:, 1] < shape[1])
    occ = np.zeros(len(q), bool)
    occ[ok] = g[q[ok, 0], q[ok, 1]] >= a.min_pts
    enc.append(occ.reshape(16, -1).any(1).mean())
enc = np.array(enc)
cross = []
for k in range(len(C) - 1):
    if keys[k][:3] != keys[k + 1][:3]:
        continue
    g = grid(zs[k]); d = C[k + 1, :2] - C[k, :2]; n = int(np.linalg.norm(d) / (a.cell / 2)) + 1
    q = ij(C[k, :2] + np.outer(np.linspace(0.15, 0.85, n), d))
    if (g[q[:, 0], q[:, 1]] >= a.wall_pts).any():
        cross.append((keys[k], keys[k + 1]))
byseg = collections.defaultdict(list)
for k, e in zip(keys, enc):
    byseg[k[:3]].append(e)
for s, v in sorted(byseg.items()):
    v = np.array(v)
    print(f"{s}: frames {len(v)}, enclosure median {np.median(v):.2f}, frames with enclosure < 0.6: {(v < 0.6).sum()}")
low = [k for k, e in zip(keys, enc) if e < 0.6]
if low:
    print("  low enclosure:", low[:20], "..." if len(low) > 20 else "")
print(f"wall crossings: {len(cross)} of {len(C) - 1} steps", cross[:15], "..." if len(cross) > 15 else "")
if a.plot:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = grid(float(np.median(zs)))
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow((g.T >= a.wall_pts), origin="lower", cmap="Greys", extent=(lo[0], lo[0] + shape[0] * a.cell, lo[1], lo[1] + shape[1] * a.cell))
    ax.plot(C[:, 0], C[:, 1], "-", color="#257de0", lw=0.8)
    kk = {k: i for i, k in enumerate(keys)}
    for k1, k2 in cross:
        i, j = kk[k1], kk[k2]
        ax.plot(C[[i, j], 0], C[[i, j], 1], "-", color="#ec4647", lw=2.5)
        ax.annotate(k1, C[i, :2], fontsize=7, color="#ec4647")
    ax.set_xlim(C[:, 0].min() - 4, C[:, 0].max() + 4); ax.set_ylim(C[:, 1].min() - 4, C[:, 1].max() + 4)
    ax.set_title(f"wall cells (>= {a.wall_pts} pts), path, crossings ({len(cross)})")
    fig.tight_layout(); fig.savefig(a.plot, dpi=70)
