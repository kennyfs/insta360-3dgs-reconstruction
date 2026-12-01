#!/usr/bin/env python3
"""Export a rig SfM model to the trainer's scene.json (all views per registered frame, incl. views not used in SfM).
Usage: export_scene.py MODEL_DIR ROOT OUT_DIR [--ref L1C] [--views ...] [--holdout_every 25] [--transform T.json]
Writes OUT_DIR/scene.json and OUT_DIR/points.npy. Image/mask paths are relative to ROOT/images and ROOT/masks.
--transform: optional 4x4 world transform (e.g. gravity-align + metric scale) applied to poses and points.
"""
import argparse
import json
import os
import sys

import numpy as np
import pycolmap

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from toyo.views import ViewRig  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("root")
ap.add_argument("out")
ap.add_argument("--ref", default="L1C")
ap.add_argument("--views", default="L0C,L0L,L0R,L0U,L0D,L1C,L1L,L1R,L1U,L1D")
ap.add_argument("--holdout_every", type=int, default=25)
ap.add_argument("--transform", default="")
ap.add_argument("--drop", default="", help="comma list SEG:FROM-TO (frame numbers, inclusive) to exclude, e.g. 086:0-1647")
ap.add_argument("--pt_keep_frac", type=float, default=0.5, help="keep a 3D point if >= this fraction of its track is in kept frames")
a = ap.parse_args()
DROP = []
for d in filter(None, a.drop.split(",")):
    sg, rg = d.split(":")
    lo, hi = map(int, rg.split("-"))
    DROP.append((sg, lo, hi))


def dropped(key):
    sg, n = key.split("_")
    return any(sg == s0 and lo <= int(n) <= hi for s0, lo, hi in DROP)
os.makedirs(a.out, exist_ok=True)
vr = ViewRig()
views = a.views.split(",")
Rr, tr = vr.cam_from_rig(a.ref)


def cam_from_ref(v):
    Rv, tv = vr.cam_from_rig(v)
    R = Rv @ Rr.T
    return R, tv - R @ tr


r = pycolmap.Reconstruction(a.model)
# rig_from_world per (seg, frame) via any registered image of that frame
rig = {}
for img in r.images.values():
    if not img.has_pose:
        continue
    v, base = img.name.split("/")
    key = base[:-4]
    if key in rig and v != a.ref:
        continue
    cw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
    Rc, tc = cw.rotation.matrix(), np.asarray(cw.translation)
    Rv, tv = cam_from_ref(v)  # cam = Rv * ref + tv  -> ref_from_world = Rv^T (cam_from_world - tv)
    rig[key] = (Rv.T @ Rc, Rv.T @ (tc - tv))
n_all = len(rig)
rig = {k: v for k, v in rig.items() if not dropped(k)}
keys = sorted(rig)
print(f"frames {n_all} -> kept {len(keys)} after --drop")
Tw = np.eye(4)
if a.transform:
    Tw = np.array(json.load(open(a.transform))["T"])  # new_world = Tw * old_world (similarity allowed)
s = np.cbrt(np.linalg.det(Tw[:3, :3]))
Rw = Tw[:3, :3] / s
frames = []
for fi, key in enumerate(keys):
    Rrw, trw = rig[key]
    for v in views:
        name = f"{v}/{key}.jpg"
        if not os.path.exists(os.path.join(a.root, "images", name)):
            continue
        Rv, tv = cam_from_ref(v)
        R = Rv @ Rrw
        t = Rv @ trw + tv
        # apply similarity: x_old = (Rw^T (x_new - Tw_t)) / s  -> cam = R x_old + t
        Rn = R @ Rw.T
        tn = s * t - Rn @ Tw[:3, 3]
        w2c = np.eye(4)
        w2c[:3, :3], w2c[:3, 3] = Rn, tn
        frames.append({"image": name, "mask": name + ".png", "w": vr.size, "h": vr.size,
                       "K": [vr.f, vr.f, vr.c, vr.c], "w2c": w2c.tolist(),
                       "app": fi * 2 + vr.defs[v][0], "holdout": (fi % a.holdout_every) == a.holdout_every // 2,
                       "frame_key": key, "view": v})
img_key = {img.image_id: img.name.split("/")[1][:-4] for img in r.images.values()}
kept = set(keys)
sel = []
for p in r.points3D.values():
    els = p.track.elements
    k = sum(img_key[e.image_id] in kept for e in els)
    sel.append(k >= a.pt_keep_frac * len(els))
sel = np.array(sel)
xyz = np.array([p.xyz for p in r.points3D.values()])[sel]
rgb = (np.array([p.color for p in r.points3D.values()]) / 255.0)[sel]
print(f"points kept {sel.sum()} / {len(sel)}")
xyz = (s * (Rw @ xyz.T)).T + Tw[:3, 3]
np.save(os.path.join(a.out, "points.npy"), np.c_[xyz, rgb].astype(np.float32))
json.dump({"frames": frames, "points": "points.npy", "transform": Tw.tolist()}, open(os.path.join(a.out, "scene.json"), "w"))
print(f"registered frames {len(keys)}, views exported {len(frames)}, holdout {sum(f['holdout'] for f in frames)}, points {len(xyz)}")
