#!/usr/bin/env python3
"""Move one region of a part rigidly (CPU): a turn about a vertical axis and a shift, in building axes, applied to the
part's Gaussians and cameras inside the region only. For SfM drift between two spaces of one part that are joined only
through a doorway (e.g. the 3F rooms of e1d against its stairwell): the region is put where other parts' constraints
say it is, the rest of the part stays.
Region (building axes u, v, z): inside any --box and outside every --not box; a camera belongs to the region if its
centre does, a Gaussian if its centre does.
Writes OUT/<part>.ply (merged frame), OUT/d_<part>/scene.json (moved cameras; other entries linked), OUT/config.json
(the part at sim3 = I) and OUT/move.json.
Usage: m2_region_move.py CONFIG OUT --part e1d --box u0,u1,v0,v1,z0,z1 [--not ...] --yaw DEG --pivot u,v --d du,dv,dz
       [--ply P (same coordinates as the config's part, e.g. a retrained one) --angle 24]
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, write_ply, transform_gaussians, transform_w2c  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("out"); ap.add_argument("--part", required=True)
ap.add_argument("--box", nargs="+", required=True); ap.add_argument("--not", dest="nots", nargs="*", default=[])
ap.add_argument("--yaw", type=float, default=0.0); ap.add_argument("--pivot", default="0,0"); ap.add_argument("--d", default="0,0,0")
ap.add_argument("--ply", default=""); ap.add_argument("--angle", type=float, default=24.0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
cfg = json.load(open(a.config)); P = {p["name"]: p for p in cfg["parts"]}; p = P[a.part]
th = np.radians(a.angle); RB = np.eye(4); RB[:2, :2] = [[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]  # merged -> building
pu, pv = map(float, a.pivot.split(",")); d = np.array(list(map(float, a.d.split(","))))
y = np.radians(a.yaw); M = np.eye(4); M[:2, :2] = [[np.cos(y), -np.sin(y)], [np.sin(y), np.cos(y)]]
T1 = np.eye(4); T1[:2, 3] = [-pu, -pv]; T2 = np.eye(4); T2[:3, 3] = [pu + d[0], pv + d[1], d[2]]
S = np.linalg.inv(RB) @ T2 @ M @ T1 @ RB  # merged frame -> merged frame, rigid
boxes = [np.array(list(map(float, b.split(",")))) for b in a.box]; nots = [np.array(list(map(float, b.split(",")))) for b in a.nots]


def inside(X):  # merged-frame points -> bool
    U = X @ RB[:3, :3].T; inb = lambda B: np.all((U >= B[0::2]) & (U <= B[1::2]), 1)
    m = np.zeros(len(X), bool)
    for B in boxes: m |= inb(B)
    for B in nots: m &= ~inb(B)
    return m


hd, _, A = read_ply(a.ply or p["ply"]); A = transform_gaussians(A, p["sim3"]); m = inside(A[:, :3])
A[m] = transform_gaussians(A[m], S); write_ply(os.path.join(a.out, a.part + ".ply"), hd, A)
src = p["data"]; dst = os.path.join(a.out, "d_" + a.part); os.makedirs(dst, exist_ok=True)
for sub in os.listdir(src):
    if sub != "scene.json" and not os.path.lexists(os.path.join(dst, sub)): os.symlink(os.path.join(src, sub), os.path.join(dst, sub))
sj = json.load(open(os.path.join(src, "scene.json"))); nc = 0
for fr in sj["frames"]:
    W = np.array(transform_w2c(fr["w2c"], p["sim3"]), float); c = -W[:3, :3].T @ W[:3, 3]
    if inside(c[None])[0]: W = transform_w2c(W, S); nc += 1
    fr["w2c"] = W.tolist()
json.dump(sj, open(os.path.join(dst, "scene.json"), "w"))
new = dict(p); new.update(ply=os.path.join(a.out, a.part + ".ply"), data=dst, sim3=np.eye(4).tolist())
cfg["parts"] = [new if q["name"] == a.part else q for q in cfg["parts"]]
json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
json.dump({"part": a.part, "S": S.tolist(), "box": a.box, "not": a.nots, "yaw": a.yaw, "pivot": [pu, pv], "d": d.tolist(), "angle": a.angle},
          open(os.path.join(a.out, "move.json"), "w"), indent=1)
print(f"{a.part}: moved {int(m.sum())} of {len(A)} Gaussians, {nc} of {len(sj['frames'])} frames", flush=True)
