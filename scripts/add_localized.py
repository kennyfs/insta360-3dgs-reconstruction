#!/usr/bin/env python3
"""Append localized new frames (localize_frames.py output: rig_from_world of the ref view, SfM coords) to an exported
training scene, using the scene's own world transform. Old frames, their holdout flags and points stay unchanged, so
before/after holdout PSNR is comparable; new frames within --hold_gap source frames of a holdout frame are left out
(near-duplicate views would inflate it). New frames are never holdout; each takes the appearance id of its nearest
old frame (same lens, same moment in time).
Usage: add_localized.py SCENE_DIR POSES_JSON ROOT OUT_DIR [--ref L1C] [--views L0C,...]
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from toyo.views import ViewRig  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("scene"); ap.add_argument("poses"); ap.add_argument("root"); ap.add_argument("out")
ap.add_argument("--ref", default="L1C"); ap.add_argument("--views", default="L0C,L0L,L0R,L0U,L0D,L1C,L1L,L1R,L1U,L1D")
ap.add_argument("--hold_gap", type=int, default=12, help="skip new frames within this many source frames of a holdout frame")
a = ap.parse_args()
sc = json.load(open(os.path.join(a.scene, "scene.json"))); Tw = np.array(sc["transform"])
s = np.cbrt(np.linalg.det(Tw[:3, :3])); Rw = Tw[:3, :3] / s
P = json.load(open(a.poses)); P = P.get("poses", P)
vr = ViewRig(); Rr, tr = vr.cam_from_rig(a.ref)
def cam_from_ref(v):
    Rv, tv = vr.cam_from_rig(v); R = Rv @ Rr.T; return R, tv - R @ tr
old = sc["frames"]; app_of = {}
for f in old: app_of.setdefault(f["frame_key"], {})[f["view"]] = f["app"]
okeys = sorted(app_of); onum = {}
hold = {}
for f in old:
    if f["holdout"]: sg, nm = f["frame_key"].split("_"); hold.setdefault(sg, set()).add(int(nm))
hold = {k: np.array(sorted(v)) for k, v in hold.items()}; n_skip = 0
for k in okeys: onum.setdefault(k.split("_")[0], []).append((int(k.split("_")[1]), k))
add = []; n_ok = 0
for key, p in sorted(P.items()):
    if not p.get("ok", True) or key in app_of: continue
    seg, num = key.split("_"); cands = onum.get(seg)
    if not cands: continue
    if seg in hold and np.min(np.abs(hold[seg] - int(num))) <= a.hold_gap:
        n_skip += 1; continue  # near-duplicate of a holdout view: would leak into the holdout PSNR
    near = min(cands, key=lambda x: abs(x[0] - int(num)))[1]
    Rrw, trw = np.array(p["R"]), np.array(p["t"]); n_ok += 1
    for v in a.views.split(","):
        name = f"{v}/{key}.jpg"
        if v not in app_of[near] or not os.path.exists(os.path.join(a.root, "images", name)): continue
        Rv, tv = cam_from_ref(v); R = Rv @ Rrw; t = Rv @ trw + tv
        Rn = R @ Rw.T; tn = s * t - Rn @ Tw[:3, 3]; W = np.eye(4); W[:3, :3], W[:3, 3] = Rn, tn
        add.append({"image": name, "mask": name + ".png", "w": vr.size, "h": vr.size, "K": [vr.f, vr.f, vr.c, vr.c],
                    "w2c": W.tolist(), "app": app_of[near][v], "holdout": False, "frame_key": key, "view": v, "added": True})
os.makedirs(a.out, exist_ok=True)
for fn in ("points.npy", "transform.json"):
    src = os.path.join(os.path.abspath(a.scene), fn)
    if os.path.exists(src) and not os.path.exists(os.path.join(a.out, fn)): os.symlink(src, os.path.join(a.out, fn))
json.dump(dict(sc, frames=old + add), open(os.path.join(a.out, "scene.json"), "w"))
print(f"old frames {len(okeys)} images {len(old)}; added frames {n_ok} images {len(add)}; skipped near holdout {n_skip}")
