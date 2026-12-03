#!/usr/bin/env python3
"""Pose frames that a model left out, by rig PnP against the model's 3D points (CPU); the model itself is not changed.
For each missing frame, every view's verified matches (database two-view geometries) to registered images give 2D-3D
correspondences through those images' point3D ids; a generalized (rig) absolute pose is estimated with LO-RANSAC and
refined. Much faster than continuing incremental mapping, and the trusted frames stay exactly where they are.
Then the frames are written into a resfm_align.py output (merged frame, its align.json sim3), all views of each frame
from the rig relation of the old scene, so e1_final.py treats them like registered frames.
Usage: pnp_register.py DB MODEL ALIGNED_DIR OUT_DIR --old OLD_SCENE.json [--min_inliers 80]
"""
import argparse, json, os, sqlite3, sys
import numpy as np, pycolmap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from gs_xform import transform_w2c  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("db"); ap.add_argument("model"); ap.add_argument("aligned"); ap.add_argument("out")
ap.add_argument("--old", required=True); ap.add_argument("--min_inliers", type=int, default=80)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
rec = pycolmap.Reconstruction(a.model)
db = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
name2 = {n: (i, c) for i, n, c in db.execute("SELECT image_id, name, camera_id FROM images")}
id2name = {i: n for n, (i, c) in name2.items()}
reg = {i for i, im in rec.images.items() if im.has_pose}
p3d = {}
for i in reg:
    im = rec.images[i]; arr = np.full(im.num_points2D(), -1, np.int64)
    for k, p in enumerate(im.points2D):
        if p.has_point3D(): arr[k] = p.point3D_id
    p3d[i] = arr
P3 = {pid: p.xyz for pid, p in rec.points3D.items()}
old = json.load(open(a.old)); al = json.load(open(os.path.join(a.aligned, "scene.json")))
have = {f["frame_key"] for f in al["frames"]}; keys = sorted({f["frame_key"] for f in old["frames"]} - have)
views = sorted({n.split("/")[0] for n in name2})
print("missing frames", len(keys), "views", views, flush=True)
# rig: cam_from_rig per view from a registered frame (L1C is the reference sensor)
ref_key = next(f["frame_key"] for f in al["frames"] if all(f"{v}/{f['frame_key']}.jpg" in name2 and name2[f"{v}/{f['frame_key']}.jpg"][0] in reg for v in views))
C0 = rec.images[name2[f"L1C/{ref_key}.jpg"][0]].cam_from_world()
cfr = {v: rec.images[name2[f"{v}/{ref_key}.jpg"][0]].cam_from_world() * C0.inverse() for v in views}
cams = {v: rec.cameras[name2[f"{v}/{ref_key}.jpg"][1]] for v in views}
# matches touching the missing images
miss_ids = {name2[f"{v}/{k}.jpg"][0]: (k, v) for k in keys for v in views if f"{v}/{k}.jpg" in name2}
M = 2147483647; corr = {}
for pid, rows, data in db.execute("SELECT pair_id, rows, data FROM two_view_geometries WHERE rows > 0"):
    i1, i2 = pid // M, pid % M
    for a_, b_, col in ((i1, i2, 0), (i2, i1, 1)):
        if a_ in miss_ids and b_ in reg:
            m = np.frombuffer(data, np.uint32).reshape(rows, 2); ids = p3d[b_][m[:, 1 - col]]; ok = ids >= 0
            corr.setdefault(a_, []).append(np.c_[m[ok, col], ids[ok]])
kp = {}
def keyp(i):
    if i not in kp:
        r, c, d = db.execute("SELECT rows, cols, data FROM keypoints WHERE image_id=?", (i,)).fetchone(); kp[i] = np.frombuffer(d, np.float32).reshape(r, c)[:, :2]
    return kp[i]
out, stat = {}, []
vl = list(views)
for k in keys:
    p2, p3, ci = [], [], []
    for v in views:
        n = f"{v}/{k}.jpg"
        if n not in name2 or name2[n][0] not in corr: continue
        i = name2[n][0]; cc = np.concatenate(corr[i]); _, u = np.unique(cc[:, 0], return_index=True); cc = cc[u]
        if len(cc) == 0: continue
        p2.append(keyp(i)[cc[:, 0]].astype(np.float64)); p3.append(np.array([P3[j] for j in cc[:, 1]])); ci += [vl.index(v)] * len(cc)
    if not p2 or sum(len(x) for x in p2) < a.min_inliers: stat.append((k, 0)); continue
    ro = pycolmap.RANSACOptions(); ro.max_error = 4.0
    r = pycolmap.estimate_and_refine_generalized_absolute_pose(np.concatenate(p2), np.concatenate(p3), ci, [cfr[v] for v in vl], [cams[v] for v in vl], ro)
    if r is None: stat.append((k, 0)); continue
    ni = int(r["num_inliers"]); stat.append((k, ni))
    if ni >= a.min_inliers: out[k] = r["rig_from_world"].matrix().tolist()
ok = [s for s in stat if s[1] >= a.min_inliers]
print(f"posed {len(out)} of {len(keys)}; inliers median {np.median([s[1] for s in ok]) if ok else 0:.0f}, failed {[s[0] for s in stat if s[1] < a.min_inliers][:20]}", flush=True)
# into the aligned (merged) frame; other views from the old scene's rig relation
S = np.array(json.load(open(os.path.join(a.aligned, "align.json")))["sim3"])
OW = {(f["frame_key"], f["view"]): np.array(f["w2c"]) for f in old["frames"]}
rel = {v: OW[(ref_key, v)] @ np.linalg.inv(OW[(ref_key, "L1C")]) for v in {f["view"] for f in old["frames"]} if (ref_key, v) in OW}
frames = list(al["frames"]); n_new = 0
for f in old["frames"]:
    k = f["frame_key"]
    if k not in out: continue
    W1 = np.eye(4); W1[:3, :] = np.array(out[k])[:3, :]; W1m = np.asarray(transform_w2c(W1, S))
    g = dict(f); g["w2c"] = (rel[f["view"]] @ W1m).tolist(); frames.append(g); n_new += 1
sj = dict(al); sj["frames"] = frames; json.dump(sj, open(os.path.join(a.out, "scene.json"), "w"))
for sub in os.listdir(a.aligned):
    if sub != "scene.json" and not os.path.lexists(os.path.join(a.out, sub)): os.symlink(os.path.join(os.path.abspath(a.aligned), sub), os.path.join(a.out, sub))
json.dump({"posed": out, "inliers": dict(stat)}, open(os.path.join(a.out, "pnp.json"), "w"))
print("wrote", a.out, "views added", n_new)
