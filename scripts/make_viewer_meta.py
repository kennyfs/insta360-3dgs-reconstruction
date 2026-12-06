#!/usr/bin/env python3
"""Viewer metadata for one splat scene: gravity-levelling rotation, start pose and capture-path waypoints.
Usage: make_viewer_meta.py SCENE_JSON OUT_JSON --id m0 --name "..." --url scenes/m0.spz [--view L1C] [--every 8]
The splat stays in SfM world coords; the viewer applies `quat`/`pos` to the SplatMesh so +Y is up (three.js)
and the capture centroid is at the origin. Waypoints/start are given in viewer coords.
Up = -mean(camera +y) of VIEW (Insta360 held upright; rig +y ~ gravity).
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("scene")
ap.add_argument("out")
ap.add_argument("--id", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--url", required=True)
ap.add_argument("--view", default="L1C")
ap.add_argument("--every", type=int, default=8)
ap.add_argument("--eye_drop", type=float, default=0.0, help="lower the eye by this many metres (stick height)")
ap.add_argument("--scale", type=float, default=1.0, help="uniform output scale about the origin (must match the PLY, "
                "e.g. a metric correction applied in kai_post.sh)")
ap.add_argument("--up", default="", help="world up vector 'x,y,z' if the scene is gravity-aligned (e.g. 0,0,1)")
a = ap.parse_args()

fr = sorted([f for f in json.load(open(a.scene))["frames"] if f["view"] == a.view], key=lambda f: f["frame_key"])
W = np.array([f["w2c"] for f in fr])
R, t = W[:, :3, :3], W[:, :3, 3]
C = -np.einsum("nji,nj->ni", R, t)
C = C * a.scale
fwd, down = R[:, 2, :], R[:, 1, :]
up = np.array([float(v) for v in a.up.split(",")]) if a.up else -down.mean(0)
up /= np.linalg.norm(up)
f0 = fwd[: max(1, len(fwd) // 20)].mean(0)
f0 -= (f0 @ up) * up
f0 /= np.linalg.norm(f0)
# viewer axes: y = up, z = -forward (three.js camera looks along -z), x = y cross z
y = up
z = -f0
x = np.cross(y, z)
Rv = np.stack([x, y, z])  # world -> viewer
cen = C.mean(0)
T = lambda p: (Rv @ (p - cen)).tolist()  # noqa: E731
Tdir = lambda d: (Rv @ d).tolist()  # noqa: E731


def quat_xyzw(M):
    w = np.sqrt(max(0.0, 1 + M[0, 0] + M[1, 1] + M[2, 2])) / 2
    xq = np.copysign(np.sqrt(max(0.0, 1 + M[0, 0] - M[1, 1] - M[2, 2])) / 2, M[2, 1] - M[1, 2])
    yq = np.copysign(np.sqrt(max(0.0, 1 - M[0, 0] + M[1, 1] - M[2, 2])) / 2, M[0, 2] - M[2, 0])
    zq = np.copysign(np.sqrt(max(0.0, 1 - M[0, 0] - M[1, 1] + M[2, 2])) / 2, M[1, 0] - M[0, 1])
    return [float(xq), float(yq), float(zq), float(w)]


drop = np.array([0, a.eye_drop, 0])
wps = []
for i in range(0, len(fr), a.every):
    d = fwd[i] - (fwd[i] @ up) * up
    wps.append({"key": fr[i]["frame_key"], "pos": (np.array(T(C[i])) - drop).round(3).tolist(),
                "dir": np.round(Tdir(d / (np.linalg.norm(d) + 1e-9)), 4).tolist()})
pts = np.array([T(c) for c in C])
meta = {"id": a.id, "name": a.name, "url": a.url, "quat": quat_xyzw(Rv), "pos": (-Rv @ cen).tolist(),
        "start": wps[0], "waypoints": wps,
        "bounds": {"min": pts.min(0).round(2).tolist(), "max": pts.max(0).round(2).tolist()},
        "path_len_m": float(np.linalg.norm(np.diff(C, axis=0), axis=1).sum())}
json.dump(meta, open(a.out, "w"), indent=1)
print(f"{a.id}: {len(wps)} waypoints, path {meta['path_len_m']:.1f} m, bounds {meta['bounds']}")
