#!/usr/bin/env python3
"""Place a re-run part model (export_scene.py output, model coordinates) into the merged frame (CPU).

A similarity is fitted (Umeyama, robust) from the model's camera centres of anchor frames (frames of other parts that
were added to the re-run, whose merged-frame poses are known) to those merged positions. Residuals are printed per
anchor segment and storey: a model that is right agrees with its neighbours on every storey with one similarity.
Writes OUT/scene.json with the part's own training frames (keys, image/mask names, holdout flags from the old scene)
and their new merged-frame w2c, OUT/points.npy (merged frame), links the old data directory's other entries, and
OUT/align.json (sim3, residuals, old->new camera moves).
Usage: resfm_align.py EXPORT_DIR OUT --old NAME=OLD_SCENE.json@CONFIG --anchors NAME=SCENE.json[@CONFIG] ... [--angle 24]
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from gs_xform import transform_w2c  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("export"); ap.add_argument("out")
ap.add_argument("--old", required=True); ap.add_argument("--anchors", nargs="+", required=True)
ap.add_argument("--angle", type=float, default=24.0); ap.add_argument("--use", default="", help="comma list of anchor segments to fit on (default all)")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
th = np.radians(a.angle); RB = np.array([[np.cos(th), np.sin(th), 0], [-np.sin(th), np.cos(th), 0], [0, 0, 1]])


def load(spec):
    name, path = spec.split("=", 1); path, _, cfgp = path.partition("@"); S = np.eye(4)
    if cfgp: S = np.array({p["name"]: p for p in json.load(open(cfgp))["parts"]}[name]["sim3"], float)
    return name, path, S, json.load(open(path))


cen = lambda W: -np.asarray(W)[:3, :3].T @ np.asarray(W)[:3, 3]  # noqa: E731
new = json.load(open(os.path.join(a.export, "scene.json")))
NW = {(f["frame_key"], f["view"]): np.array(f["w2c"], float) for f in new["frames"]}
src, dst, tag = [], [], []
for spec in a.anchors:
    name, _, S, sj = load(spec)
    for f in sj["frames"]:
        k = (f["frame_key"], "L1C")
        if f["view"] != "L1C" or k not in NW: continue
        if a.use and f["frame_key"][:3] not in a.use.split(","): continue
        src.append(cen(NW[k])); dst.append(cen(transform_w2c(f["w2c"], S))); tag.append(f"{name}:{f['frame_key'][:3]}")
src, dst, tag = np.array(src), np.array(dst), np.array(tag)
print("anchor frames:", {t: int((tag == t).sum()) for t in sorted(set(tag))})


def umeyama(X, Y):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my; U, D, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    E = np.eye(3); E[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ E @ Vt; s = np.trace(np.diag(D) @ E) / Xc.var(0).sum()
    T = np.eye(4); T[:3, :3] = s * R; T[:3, 3] = my - s * R @ mx; return T


k = np.ones(len(src), bool)
for _ in range(5):
    T = umeyama(src[k], dst[k]); r = np.linalg.norm(src @ T[:3, :3].T + T[:3, 3] - dst, axis=1); k = r < max(0.1, 3 * np.median(r[k]))
s = np.cbrt(np.linalg.det(T[:3, :3])); print(f"sim3 scale {s:.5f}, inliers {k.sum()}/{len(k)}, median residual {np.median(r[k]):.3f} m")
res = {}
for t in sorted(set(tag)):
    m = tag == t; d = (src[m] @ T[:3, :3].T + T[:3, 3] - dst[m]) @ RB.T
    res[t] = {"n": int(m.sum()), "median_abs": np.round(np.median(np.abs(d), 0), 3).tolist(), "mean": np.round(d.mean(0), 3).tolist()}
    print(f"  {t}: n {m.sum()}, mean (u,v,z) {np.round(d.mean(0), 3).tolist()}, median |.| {np.round(np.median(np.abs(d), 0), 3).tolist()}")
# the part's own frames
name, opath, OS, old = load(a.old); moves = []
frames = []
for f in old["frames"]:
    kk = (f["frame_key"], f["view"])
    if kk not in NW: continue
    W = transform_w2c(NW[kk], T); g = dict(f); g["w2c"] = np.asarray(W).tolist(); frames.append(g)
    if f["view"] == "L1C": moves.append((cen(transform_w2c(f["w2c"], OS)), cen(W)))
miss = len({f["frame_key"] for f in old["frames"]}) - len({f["frame_key"] for f in frames})
print(f"{name}: {len({f['frame_key'] for f in frames})} frames placed, {miss} of the old frames not registered in the re-run")
M = np.array(moves); dm = (M[:, 1] - M[:, 0]) @ RB.T; zb = (M[:, 0] @ RB.T)[:, 2]
for lo, hi, lab in [(-9, -0.5, "1F"), (-0.5, 3.0, "2F"), (3.0, 9, "3F")]:
    m = (zb >= lo) & (zb < hi)
    if m.any(): print(f"  old->new camera move {lab}: n {m.sum()}, mean (u,v,z) {np.round(dm[m].mean(0), 3).tolist()}, max |.| {np.round(np.abs(dm[m]).max(0), 2).tolist()}")
sj = dict(old); sj["frames"] = frames; json.dump(sj, open(os.path.join(a.out, "scene.json"), "w"))
pts = os.path.join(a.export, "points.npy")
if os.path.exists(pts):
    Pn = np.load(pts); X = Pn[:, :3] @ T[:3, :3].T + T[:3, 3]; np.save(os.path.join(a.out, "points.npy"), np.c_[X, Pn[:, 3:]].astype(Pn.dtype))
od = os.path.dirname(opath)
for sub in os.listdir(od):
    if sub not in ("scene.json", "points.npy") and not os.path.lexists(os.path.join(a.out, sub)): os.symlink(os.path.join(od, sub), os.path.join(a.out, sub))
json.dump({"sim3": T.tolist(), "scale": float(s), "residuals": res}, open(os.path.join(a.out, "align.json"), "w"), indent=1)
