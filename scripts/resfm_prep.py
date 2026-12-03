#!/usr/bin/env python3
"""Prepare a re-run of one part's SfM with neighbour frames and pose-gated cross pairs (CPU).

The part's segments are taken whole; frames of other segments are added where their cameras (current merged poses) come
within --near metres of the part's cameras on the same storey, so the new model shares structure with the neighbours at the
junctions. Cross pairs (other segments, or the same segment far apart in time: e.g. a stairwell climbed and descended)
are only proposed between frames whose current merged positions are within --radius metres and on the same storey, and
only for views whose world axes are within --max_angle degrees: look-alike places elsewhere (the other stair flight,
the other wing) are never offered to the matcher.
Writes ROOT/images/<VIEW>/<name> and ROOT/masks/<VIEW>/<name>.png as symlinks, ROOT/pairs_cross.txt, ROOT/frames.json.
Usage: resfm_prep.py SRC_ROOT ROOT --segs 080,081 --scenes NAME=SCENE_JSON[@SIM3_CONFIG_PART] ... --part e1d
"""
import argparse, json, os
import numpy as np
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("root")
ap.add_argument("--segs", required=True); ap.add_argument("--part", required=True)
ap.add_argument("--scenes", nargs="+", required=True, help="NAME=scene.json (merged-frame w2c) or NAME=SCENE@CONFIG")
ap.add_argument("--near", type=float, default=8.0); ap.add_argument("--radius", type=float, default=3.0)
ap.add_argument("--radius_x", type=float, default=6.0, help="radius for pairs between different segments")
ap.add_argument("--storey", type=float, default=1.5); ap.add_argument("--max_angle", type=float, default=50.0)
ap.add_argument("--k", type=int, default=6, help="cross partners per frame"); ap.add_argument("--min_gap", type=int, default=80)
ap.add_argument("--views", default="L1C,L1L,L1R,L1U,L1D,L0L,L0R,L0U")
a = ap.parse_args()
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)))); from gs_xform import transform_w2c  # noqa: E402
views = a.views.split(","); segs = a.segs.split(",")
pos, axes = {}, {}  # frame name (SEG_NNNNNN.jpg) -> merged-frame centre; (frame, view) -> world optical axis
owner = {}
for spec in a.scenes:
    name, path = spec.split("=", 1); path, _, cfgp = path.partition("@")
    S = np.eye(4)
    if cfgp: S = np.array({p["name"]: p for p in json.load(open(cfgp))["parts"]}[name]["sim3"], float)
    for f in json.load(open(path))["frames"]:
        W = np.array(transform_w2c(f["w2c"], S)); fn = f["image"].split("/")[1]
        axes[(fn, f["view"])] = W[2, :3]
        if f["view"] == "L1C": pos[fn] = -W[:3, :3].T @ W[:3, 3]; owner[fn] = name
allnames = sorted(os.listdir(os.path.join(a.src, "images", "L1C")))
mine = [n for n in allnames if n[:3] in segs]
P = np.array([pos[n] for n in mine if n in pos]); Ps = P.copy(); Ps[:, 2] *= a.near / a.storey  # same storey: |dz| < storey
T = cKDTree(Ps)
extra = []
for n, c in pos.items():
    if n[:3] in segs or owner[n] == a.part: continue
    d, i = T.query(np.r_[c[:2], c[2] * a.near / a.storey])
    if d < a.near and abs(P[i, 2] - c[2]) < a.storey: extra.append(n)
sel = sorted(set(mine) | set(extra))
print(f"{a.part}: own segments {len(mine)} frames ({sum(n in pos for n in mine)} with poses), neighbours {len(extra)}:",
      {s: sum(n[:3] == s for n in extra) for s in sorted({n[:3] for n in extra})})
for sub, ext in (("images", ""), ("masks", ".png")):
    for v in os.listdir(os.path.join(a.src, sub)):
        os.makedirs(os.path.join(a.root, sub, v), exist_ok=True)
        for n in sel:
            s = os.path.join(a.src, sub, v, n + ext); d = os.path.join(a.root, sub, v, n + ext)
            if os.path.exists(s) and not os.path.lexists(d): os.symlink(s, d)
# cross pairs
fr = [n for n in sel if n in pos]; C = np.array([pos[n] for n in fr]); TT = cKDTree(C)
num = lambda n: int(n[4:10])  # noqa: E731
pairs = set(); nf = 0
for i, n in enumerate(fr):
    cand = [j for j in TT.query_ball_point(C[i], max(a.radius, a.radius_x)) if j > i and abs(C[j, 2] - C[i, 2]) < a.storey]
    cand = [j for j in cand if (fr[j][:3] != n[:3] and np.linalg.norm(C[j] - C[i]) < a.radius_x)
            or (fr[j][:3] == n[:3] and abs(num(fr[j]) - num(n)) >= a.min_gap and np.linalg.norm(C[j] - C[i]) < a.radius)]
    cand = sorted(cand, key=lambda j: np.linalg.norm(C[j] - C[i]))[:a.k]
    for j in cand:
        m = fr[j]; got = 0
        for va in views:
            for vb in views:
                if (n, va) in axes and (m, vb) in axes and axes[(n, va)] @ axes[(m, vb)] > np.cos(np.radians(a.max_angle)):
                    pairs.add((f"{va}/{n}", f"{vb}/{m}")); got += 1
        nf += got > 0
open(os.path.join(a.root, "pairs_cross.txt"), "w").writelines(f"{x} {y}\n" for x, y in sorted(pairs))
json.dump({"part": a.part, "own": mine, "neighbours": extra, "args": vars(a)}, open(os.path.join(a.root, "frames.json"), "w"))
segpair = {}
for x, y in pairs:
    k = "-".join(sorted((x.split("/")[1][:3], y.split("/")[1][:3]))); segpair[k] = segpair.get(k, 0) + 1
print(f"cross pairs: {len(pairs)} image pairs from {nf} frame pairs; by segments {segpair}")
