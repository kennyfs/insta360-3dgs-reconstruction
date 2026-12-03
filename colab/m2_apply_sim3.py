#!/usr/bin/env python3
"""Move a whole part by a similarity in the merged frame (CPU): Gaussians and cameras, written in the merged frame.
S is new <- old in the merged frame, e.g. a scale about the point that links the part to its neighbours.
--ply: the part's Gaussians, already in the merged frame (e.g. a trimmed copy); default: the config's ply with its sim3.
Writes OUT/<part>.ply, OUT/d_<part>/scene.json (+ links to the other entries), OUT/config.json (part at sim3 = I).
Usage: m2_apply_sim3.py CONFIG OUT --part x1sky2 (--S S.json | --scale 1.02 --centre x,y,z) [--ply MERGED.ply]
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, write_ply, transform_gaussians, transform_w2c  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("out"); ap.add_argument("--part", required=True)
ap.add_argument("--S", default=""); ap.add_argument("--scale", type=float, default=1.0); ap.add_argument("--centre", default="0,0,0")
ap.add_argument("--ply", default="")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
cfg = json.load(open(a.config)); P = {p["name"]: p for p in cfg["parts"]}; p = P[a.part]; S0 = np.array(p["sim3"], float)
if a.S: S = np.array(json.load(open(a.S))["S"], float)
else:
    c = np.array(list(map(float, a.centre.split(",")))); S = np.eye(4); S[:3, :3] *= a.scale; S[:3, 3] = c - a.scale * c
hd, _, A = read_ply(a.ply or p["ply"])
if not a.ply: A = transform_gaussians(A, S0)
A = transform_gaussians(A, S); write_ply(os.path.join(a.out, a.part + ".ply"), hd, A)
src = p["data"]; dst = os.path.join(a.out, "d_" + a.part); os.makedirs(dst, exist_ok=True)
for sub in os.listdir(src):
    if sub not in ("scene.json", "points.npy") and not os.path.lexists(os.path.join(dst, sub)): os.symlink(os.path.join(src, sub), os.path.join(dst, sub))
sj = json.load(open(os.path.join(src, "scene.json")))
for f in sj["frames"]: f["w2c"] = np.asarray(transform_w2c(transform_w2c(f["w2c"], S0), S)).tolist()
json.dump(sj, open(os.path.join(dst, "scene.json"), "w"))
pts = os.path.join(src, "points.npy")
if os.path.exists(pts):
    Q = np.load(pts); SS = S @ S0; X = Q[:, :3] @ SS[:3, :3].T + SS[:3, 3]; np.save(os.path.join(dst, "points.npy"), np.c_[X, Q[:, 3:]].astype(Q.dtype))
new = dict(p); new.update(ply=os.path.join(a.out, a.part + ".ply"), data=dst, sim3=np.eye(4).tolist())
cfg["parts"] = [new if q["name"] == a.part else q for q in cfg["parts"]]
json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
json.dump({"part": a.part, "S": S.tolist()}, open(os.path.join(a.out, "sim3.json"), "w"), indent=1)
print(f"{a.part}: {len(A)} Gaussians, {len(sj['frames'])} views moved; scale {np.cbrt(np.linalg.det(S[:3, :3])):.5f}", flush=True)
