#!/usr/bin/env python3
"""Floor / ceiling heights around the camera path in time windows, for metric scale from known building dimensions.
Usage: scale_probe.py MODEL_DIR GRAVITY_T_JSON OUT_JSON --win 0-30,417-435 [--ref L1C] [--fps 24] [--radius 0.25]
For each window: frames' camera centres (aligned frame, +Z up); 3D points within --radius x (path extent) horizontally of
any of those centres; histogram of point heights -> floor = strongest peak below the cameras, ceiling = strongest above.
Prints camera height above floor and floor-to-ceiling in SfM units. Compare with known values to get the scale:
  e.g. 1930s Japanese school classrooms: ceiling about 3.0-3.3 m.
"""
import argparse
import json

import numpy as np
import pycolmap
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("T")
ap.add_argument("out")
ap.add_argument("--win", required=True)
ap.add_argument("--ref", default="L1C")
ap.add_argument("--fps", type=float, default=24.0)
ap.add_argument("--radius", type=float, default=0.25, help="horizontal radius as a fraction of the window's path length (min 1 unit)")
a = ap.parse_args()
r = pycolmap.Reconstruction(a.model)
T = np.array(json.load(open(a.T))["T"])
P = np.array([p.xyz for p in r.points3D.values()])
P = P @ T[:3, :3].T + T[:3, 3]
fn = lambda n: int(n.split("/")[1].split("_")[1].split(".")[0])  # noqa: E731
cams = []
for img in r.images.values():
    if img.has_pose and img.name.startswith(a.ref + "/"):
        cw = img.cam_from_world()
        c = -cw.rotation.matrix().T @ np.asarray(cw.translation)
        cams.append((fn(img.name) / a.fps, T[:3, :3] @ c + T[:3, 3]))
cams.sort(key=lambda x: x[0])
ts = np.array([c[0] for c in cams]); C = np.array([c[1] for c in cams])
tree = cKDTree(P[:, :2])
res = {}
for w in a.win.split(","):
    t0, t1 = map(float, w.split("-"))
    sel = (ts >= t0) & (ts <= t1)
    Cw = C[sel]
    if len(Cw) < 3:
        res[w] = None; continue
    L = np.linalg.norm(np.diff(Cw[:, :2], axis=0), axis=1).sum()
    rad = max(a.radius * L, 1e-3)
    idx = sorted(set(i for lst in tree.query_ball_point(Cw[:, :2], rad) for i in lst))
    z = P[idx, 2]; zc = float(np.median(Cw[:, 2]))
    span = max(np.percentile(np.abs(z - zc), 95), 1e-3)
    bins = np.linspace(zc - 1.5 * span, zc + 1.5 * span, 121)
    h, e = np.histogram(z, bins); mid = (e[:-1] + e[1:]) / 2
    below, above = mid < zc, mid > zc
    floor = float(mid[below][np.argmax(h[below])]) if below.any() else None
    ceil = float(mid[above][np.argmax(h[above])]) if above.any() else None
    res[w] = {"frames": int(sel.sum()), "path_len": round(float(L), 3), "n_points": len(idx), "cam_z": round(zc, 3),
              "floor_z": round(floor, 3) if floor is not None else None, "ceil_z": round(ceil, 3) if ceil is not None else None,
              "cam_above_floor": round(zc - floor, 3) if floor is not None else None,
              "floor_to_ceiling": round(ceil - floor, 3) if floor is not None and ceil is not None else None}
    print(w, res[w], flush=True)
json.dump(res, open(a.out, "w"), indent=1)
