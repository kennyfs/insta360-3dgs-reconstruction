#!/usr/bin/env python3
"""Add newly rendered frames to an existing SfM database without disturbing its cameras, rig or frame ids:
features are extracted into each view's existing camera, the new images get rig frames like the old ones, and they
are matched with their temporal neighbours (old and new) only. Register them afterwards with register_new.py.
Usage: add_frames.py DB ROOT NEW_FRAMES_JSON [--offsets 6] [--old_each_side 2] [--threads 40]
NEW_FRAMES_JSON: {seg: [frame indices]} (images ROOT/images/VIEW/SEG_IDX.jpg must exist)
"""
import argparse, json, os, sqlite3, sys, time
import numpy as np, pycolmap
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from toyo.views import ViewRig  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("db"); ap.add_argument("root"); ap.add_argument("new")
ap.add_argument("--offsets", type=int, default=6); ap.add_argument("--old_each_side", type=int, default=2)
ap.add_argument("--threads", type=int, default=40); ap.add_argument("--max_view_angle", type=float, default=60.0)
ap.add_argument("--max_features", type=int, default=4096)
a = ap.parse_args()
new = json.load(open(a.new))
db = sqlite3.connect(a.db)
cam_of_view = {}
for cid, name in db.execute("SELECT camera_id, name FROM images"):
    cam_of_view.setdefault(name.split("/")[0], cid)
views = sorted(cam_of_view)
(rig_id, ref_cam), = db.execute("SELECT rig_id, ref_sensor_id FROM rigs").fetchall()
have = {n for (n,) in db.execute("SELECT name FROM images")}
max_frame = db.execute("SELECT max(frame_id) FROM frames").fetchone()[0]; max_rig = rig_id
db.close()
todo = {v: [f"{v}/{s}_{i:06d}.jpg" for s, L in new.items() for i in L if f"{v}/{s}_{i:06d}.jpg" not in have] for v in views}
for v in views:
    miss = [n for n in todo[v] if not os.path.exists(os.path.join(a.root, "images", n))]
    assert not miss, (v, miss[:3])
t = time.time()
vr = ViewRig()
for v in views:
    if not todo[v]: continue
    reader = pycolmap.ImageReaderOptions(); reader.existing_camera_id = cam_of_view[v]
    reader.mask_path = os.path.join(a.root, "masks")
    ext = pycolmap.FeatureExtractionOptions(); ext.num_threads = a.threads; ext.use_gpu = False
    ext.sift.max_num_features = a.max_features; ext.sift.max_num_orientations = 1
    pycolmap.extract_features(a.db, os.path.join(a.root, "images"), image_names=todo[v],
                              camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader, extraction_options=ext,
                              device=pycolmap.Device.cpu)
    print(v, len(todo[v]), "extracted", round(time.time() - t), "s", flush=True)
# replace the per-image frames/rigs the extractor made with rig frames
db = sqlite3.connect(a.db)
ids = {n: i for i, n in db.execute("SELECT image_id, name FROM images")}
newids = [ids[n] for v in views for n in todo[v]]
q = ",".join(map(str, newids))
fr = [f for (f,) in db.execute(f"SELECT DISTINCT frame_id FROM frame_data WHERE data_id IN ({q}) AND sensor_type=0")]
if fr:
    fq = ",".join(map(str, fr)); rigs = [r for (r,) in db.execute(f"SELECT DISTINCT rig_id FROM frames WHERE frame_id IN ({fq})") if r != rig_id]
    db.execute(f"DELETE FROM frame_data WHERE frame_id IN ({fq})"); db.execute(f"DELETE FROM frames WHERE frame_id IN ({fq})")
    for r in rigs:
        db.execute("DELETE FROM rig_sensors WHERE rig_id=?", (r,)); db.execute("DELETE FROM rigs WHERE rig_id=?", (r,))
    print("removed", len(fr), "extractor frames,", len(rigs), "extra rigs")
nxt = db.execute("SELECT max(frame_id) FROM frames").fetchone()[0] + 1
byf = {}
for v in views:
    for n in todo[v]: byf.setdefault(n.split("/")[1], []).append((ids[n], cam_of_view[v]))
for k, L in sorted(byf.items()):
    db.execute("INSERT INTO frames (frame_id, rig_id) VALUES (?, ?)", (nxt, rig_id))
    db.executemany("INSERT INTO frame_data (frame_id, data_id, sensor_id, sensor_type) VALUES (?, ?, ?, 0)", [(nxt, i, c) for i, c in L])
    nxt += 1
db.commit()
print("frames added", len(byf), flush=True)
# pairs: neighbours in time among all frames of the segment, at least one new
axes = {v: vr.R_rv[v][:, 2] for v in views}
vp = [(x, y) for x in views for y in views if np.degrees(np.arccos(np.clip(axes[x] @ axes[y], -1, 1))) <= a.max_view_angle]
frames = {}
for n in ids:
    f = n.split("/")[1][:-4]; frames.setdefault(f.split("_")[0], set()).add(f)
newset = {k[:-4] for k in byf}
pairs = set()
for seg, fs in frames.items():
    if seg not in new: continue
    fs = sorted(fs); isnew = np.array([f in newset for f in fs]); oldpos = np.where(~isnew)[0]
    for i, f in enumerate(fs):
        if not isnew[i]: continue
        nb = {i + o for o in range(-a.offsets, a.offsets + 1) if o and 0 <= i + o < len(fs)}
        j = np.searchsorted(oldpos, i); nb |= set(oldpos[max(0, j - a.old_each_side): j + a.old_each_side].tolist())
        for k in nb:
            x, y = sorted((f, fs[k]))
            pairs.add((x, y))
plist = [(f"{va}/{x}.jpg", f"{vb}/{y}.jpg") for x, y in sorted(pairs) for va, vb in vp]
pf = a.db + ".addpairs.txt"; open(pf, "w").write("".join(f"{p} {q}\n" for p, q in plist))
print("frame pairs", len(pairs), "image pairs", len(plist), flush=True)
db.close()
mo = pycolmap.FeatureMatchingOptions(); mo.num_threads = max(1, a.threads // 2); mo.use_gpu = False
mo.skip_image_pairs_in_same_frame = True
ip = pycolmap.ImportedPairingOptions(); ip.match_list_path = pf
vo = pycolmap.TwoViewGeometryOptions(); vo.filter_stationary_matches = True
t = time.time()
pycolmap.match_image_pairs(a.db, matching_options=mo, pairing_options=ip, verification_options=vo, device=pycolmap.Device.cpu)
print("matched", round(time.time() - t), "s")
