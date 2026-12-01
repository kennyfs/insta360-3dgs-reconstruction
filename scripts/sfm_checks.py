#!/usr/bin/env python3
"""Sanity checks for a single-take rig SfM model (scale jumps, floors, wrong merges of look-alike rooms).
Usage: sfm_checks.py MODEL_DIR VIEWS_ROOT OUT_DIR --T gravity.json [--ref L1C] [--thumb_view L0D] [--fps 24]
Writes OUT_DIR/:
  path.png        top-down path coloured by time + height (along up) over time
  speed.png       speed between consecutive registered frames (SfM units / s) over time
  longgap.jpg     side-by-side thumbnails of frame pairs far apart in time that share many 3D points
                  (true revisits should show the same place; look-alike rooms on different floors would be wrong merges)
  checks.json     numbers: registered frames, speed quantiles, jumps, height range, long-gap pairs
"""
import argparse
import json
import os
from collections import Counter

import cv2
import matplotlib
import numpy as np
import pycolmap

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("root")
ap.add_argument("out")
ap.add_argument("--T", default="")
ap.add_argument("--ref", default="L1C")
ap.add_argument("--thumb_view", default="L0D")
ap.add_argument("--fps", type=float, default=24.0)
ap.add_argument("--min_gap_s", type=float, default=30.0)
ap.add_argument("--n_pairs", type=int, default=16)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
r = pycolmap.Reconstruction(a.model)
T = np.array(json.load(open(a.T))["T"]) if a.T else np.eye(4)
fnum = lambda name: int(name.split("/")[1].split("_")[1].split(".")[0])  # noqa: E731

# frame centres from the reference view
C = {}
for img in r.images.values():
    if img.has_pose and img.name.startswith(a.ref + "/"):
        cw = img.cam_from_world()
        R, t = cw.rotation.matrix(), np.asarray(cw.translation)
        c = -R.T @ t
        C[fnum(img.name)] = T[:3, :3] @ c + T[:3, 3]
ks = np.array(sorted(C))
P = np.array([C[k] for k in ks])
ts = ks / a.fps
res = {"registered_frames": int(len(ks)), "images_reg": int(sum(1 for i in r.images.values() if i.has_pose)),
       "images_total": int(len(r.images)), "points": int(r.num_points3D())}

# speed
d = np.linalg.norm(np.diff(P, axis=0), axis=1)
dt = np.diff(ts)
v = d / np.maximum(dt, 1e-6)
med = float(np.median(v))
jumps = [(float(ts[i]), float(ts[i + 1]), round(float(v[i]), 3)) for i in np.where(v > 4 * med)[0]]
res.update({"speed_median": round(med, 3), "speed_q": np.quantile(v, [0.05, 0.5, 0.95, 0.99]).round(3).tolist(),
            "jumps_gt_4x_median": jumps[:50], "n_jumps": len(jumps)})
fig, ax = plt.subplots(figsize=(14, 3.5))
ax.plot(ts[1:], v, lw=0.8)
ax.axhline(med, c="k", lw=0.5)
ax.set_xlabel("t (s)"); ax.set_ylabel("speed (SfM units/s)"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(a.out, "speed.png"), dpi=100); plt.close(fig)

# path + height
fig, ax = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.2, 1]})
sc = ax[0].scatter(P[:, 0], P[:, 1], c=ts, s=3, cmap="viridis")
ax[0].set_aspect("equal"); ax[0].set_title("top-down path (colour = time s)"); plt.colorbar(sc, ax=ax[0])
ax[1].plot(ts, P[:, 2], lw=0.8)
ax[1].set_xlabel("t (s)"); ax[1].set_ylabel("height along up"); ax[1].grid(alpha=0.3); ax[1].set_title("height over time")
fig.tight_layout(); fig.savefig(os.path.join(a.out, "path.png"), dpi=100); plt.close(fig)
res["height_range"] = [round(float(P[:, 2].min()), 3), round(float(P[:, 2].max()), 3)]

# long-gap co-visibility between frames (all views): count shared 3D points per frame pair
img_frame = {i.image_id: fnum(i.name) for i in r.images.values() if i.has_pose}
pair_n = Counter()
for p in r.points3D.values():
    fr = sorted({img_frame[e.image_id] for e in p.track.elements if e.image_id in img_frame})
    if len(fr) < 2 or (fr[-1] - fr[0]) / a.fps < a.min_gap_s:
        continue
    for i in range(len(fr)):
        for j in range(i + 1, len(fr)):
            if (fr[j] - fr[i]) / a.fps >= a.min_gap_s:
                pair_n[(fr[i], fr[j])] += 1
# keep distinct revisit events: greedily pick top pairs at least 10 s apart from already picked ones
picked = []
for (f1, f2), n in pair_n.most_common():
    if all(abs(f1 - p1) / a.fps > 10 or abs(f2 - p2) / a.fps > 10 for p1, p2, _ in picked):
        picked.append((f1, f2, n))
    if len(picked) >= a.n_pairs:
        break
res["long_gap_pairs"] = [{"t1": round(f1 / a.fps, 1), "t2": round(f2 / a.fps, 1), "shared_points": n,
                          "dist": round(float(np.linalg.norm(C[f1] - C[f2])), 3) if f1 in C and f2 in C else None}
                         for f1, f2, n in picked]
res["n_long_gap_pairs_total"] = len(pair_n)
tiles = []
for f1, f2, n in picked:
    row = []
    for f in (f1, f2):
        im = cv2.imread(os.path.join(a.root, "images", a.thumb_view, f"371_{f:06d}.jpg"))
        im = cv2.resize(im, (400, 400), interpolation=cv2.INTER_AREA) if im is not None else np.zeros((400, 400, 3), np.uint8)
        cv2.putText(im, f"t={f / a.fps:.1f}s", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        row.append(im)
    pair = np.hstack(row)
    cv2.putText(pair, f"{n} pts", (300, 390), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    tiles.append(cv2.copyMakeBorder(pair, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
if tiles:
    while len(tiles) % 2:
        tiles.append(np.full_like(tiles[0], 255))
    sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    cv2.imwrite(os.path.join(a.out, "longgap.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
json.dump(res, open(os.path.join(a.out, "checks.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("long_gap_pairs", "jumps_gt_4x_median")}, indent=1))
print("long-gap pairs:", res["long_gap_pairs"][:8])
print("jumps:", res["jumps_gt_4x_median"][:10])
