#!/usr/bin/env python3
"""Localize new rig frames against a FIXED SfM model (old frames and 3D points do not move), e.g. to add frames
between registered ones. For each new frame: SIFT on its SfM views (same settings as run_sfm.py, static SfM mask),
match each view to the same view of the nearest registered frames before and after it (ratio + cross check),
take the 3D points of the matched old keypoints, and solve the rig pose with generalized absolute pose (LO-RANSAC +
refinement). Accepted only if enough inliers and close to the pose interpolated between the neighbours.
Usage: localize_frames.py MODEL DB VIEWS_ROOT NEW_ROOT FRAMES_JSON OUT_JSON [--seg 371] [--nb 2] [--workers 32]
       [--test N]   (instead: re-localize N registered frames from their neighbours and report the errors)
OUT_JSON: {frame_key: {"R": rig_from_world 3x3, "t": [3], "inliers": n, "rms_px": e}} in SfM coordinates
(rig = ref view L1C, as in export_scene.py).
"""
import argparse, json, os, sys, time
import cv2
import numpy as np
import pycolmap
from multiprocessing import Pool
from scipy.spatial.transform import Rotation as Rot, Slerp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from toyo.views import ViewRig  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("db"); ap.add_argument("root"); ap.add_argument("new_root")
ap.add_argument("frames"); ap.add_argument("out")
ap.add_argument("--seg", default="371"); ap.add_argument("--views", default="L1C,L1L,L1R,L1U,L1D,L0L,L0R,L0U")
ap.add_argument("--ref", default="L1C"); ap.add_argument("--nb", type=int, default=2)
ap.add_argument("--workers", type=int, default=32); ap.add_argument("--test", type=int, default=0)
ap.add_argument("--min_inliers", type=int, default=80); ap.add_argument("--max_dt", type=float, default=0.5)
ap.add_argument("--max_drot", type=float, default=20.0)
a = ap.parse_args()
cv2.setNumThreads(1)
VIEWS = a.views.split(",")
vr = ViewRig()
Rr, tr = vr.cam_from_rig(a.ref)
def cam_from_ref(v):
    Rv, tv = vr.cam_from_rig(v); R = Rv @ Rr.T
    return R, tv - R @ tr
CFR = {v: cam_from_ref(v) for v in VIEWS}

# ---- registered frames: rig_from_world, per-view image id
rec = pycolmap.Reconstruction(a.model)
reg = {}  # frame number -> {"R","t", "img": {view: image_id}}
for img in rec.images.values():
    if not img.has_pose: continue
    v, base = img.name.split("/")
    if base.split("_")[0] != a.seg: continue  # models with several segments: frame numbers repeat across segments
    fn = int(base[:-4].split("_")[1])
    e = reg.setdefault(fn, {"img": {}})
    e["img"][v] = img.image_id
    if v == a.ref or "R" not in e:
        cw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        Rc, tc = cw.rotation.matrix(), np.asarray(cw.translation)
        Rv, tv = CFR.get(v, cam_from_ref(v))
        e["R"], e["t"] = Rv.T @ Rc, Rv.T @ (tc - tv)
regnums = np.array(sorted(reg))
# 3D point id per keypoint of each needed old image
def p3d_of(image_id):
    im = rec.images[image_id]
    ids = np.array([p.point3D_id if p.has_point3D() else -1 for p in im.points2D], np.int64)
    return ids
XYZ = {pid: p.xyz for pid, p in rec.points3D.items()}

static = {}
for v in VIEWS:  # per-view static SfM mask = an existing mask file that is a hard link (frames without detections)
    d = os.path.join(a.root, "masks", v)
    for f in sorted(os.listdir(d)):
        if os.stat(os.path.join(d, f)).st_nlink > 1:
            static[v] = cv2.imread(os.path.join(d, f), cv2.IMREAD_GRAYSCALE); break

def neighbours(fn, exclude=None):
    nums = regnums[regnums != exclude] if exclude is not None else regnums
    i = np.searchsorted(nums, fn)
    return [int(x) for x in nums[max(0, i - a.nb):i]] + [int(x) for x in nums[i:i + a.nb]]

def interp_pose(fn, nb):
    lo = [x for x in nb if x < fn]; hi = [x for x in nb if x > fn]
    if not lo or not hi: x = nb[0]; return reg[x]["R"], reg[x]["t"]
    f0, f1 = lo[-1], hi[0]; w = (fn - f0) / (f1 - f0)
    C0 = -reg[f0]["R"].T @ reg[f0]["t"]; C1 = -reg[f1]["R"].T @ reg[f1]["t"]
    rs = Slerp([0, 1], Rot.from_matrix([reg[f0]["R"], reg[f1]["R"]]))
    R = rs([w]).as_matrix()[0]; C = (1 - w) * C0 + w * C1
    return R, -R @ C

DBC = {}
def old_feats(image_id):
    if image_id not in DBC:
        import sqlite3  # read-only and concurrent (pycolmap's Database cannot be opened by many workers at once)
        db = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
        r, c, blob = db.execute("select rows, cols, data from keypoints where image_id=?", (image_id,)).fetchone()
        kp = np.frombuffer(blob, np.float32).reshape(r, c)[:, :2]
        r, c, blob = db.execute("select rows, cols, data from descriptors where image_id=?", (image_id,)).fetchone()
        de = np.frombuffer(blob, np.uint8).reshape(r, c).astype(np.float32) / 512.0
        db.close()
        if len(DBC) >= 96:  # bounded cache (jobs are given to workers in contiguous blocks, so neighbours repeat)
            DBC.pop(next(iter(DBC)))
        DBC[image_id] = (kp, de, p3d_of(image_id))
    return DBC[image_id]

_sift = None
def sift(path, v):
    global _sift
    if _sift is None:
        o = pycolmap.FeatureExtractionOptions(); o.num_threads = 1; o.use_gpu = False
        o.sift.max_num_features = 4096; o.sift.max_num_orientations = 1
        _sift = pycolmap.Sift(o, pycolmap.Device.cpu)
    g = np.ascontiguousarray(cv2.imread(path, cv2.IMREAD_GRAYSCALE))
    k, d = _sift.extract(g)
    m = static.get(v)
    if m is not None:
        keep = m[np.clip(k[:, 1].astype(int), 0, m.shape[0] - 1), np.clip(k[:, 0].astype(int), 0, m.shape[1] - 1)] > 127
        k, d = k[keep], d[keep]
    return k[:, :2], d.astype(np.float32)

BF = None
def match(d1, d2):
    global BF
    if BF is None: BF = cv2.BFMatcher(cv2.NORM_L2)
    if len(d1) < 2 or len(d2) < 2: return []
    m12 = BF.knnMatch(d1, d2, k=2); m21 = BF.match(d2, d1)
    back = {m.queryIdx: m.trainIdx for m in m21}
    return [(p[0].queryIdx, p[0].trainIdx) for p in m12 if len(p) == 2 and p[0].distance < 0.8 * p[1].distance
            and p[0].distance < 0.7 and back.get(p[0].trainIdx) == p[0].queryIdx]

CAM = pycolmap.Camera(model="PINHOLE", width=vr.size, height=vr.size, params=[vr.f, vr.f, vr.c, vr.c])
CFR_RIGID = [pycolmap.Rigid3d(pycolmap.Rotation3d(CFR[v][0]), CFR[v][1]) for v in VIEWS]

def localize(job):
    fn, img_root, exclude = job
    nb = neighbours(fn, exclude)
    p2, p3, ci = [], [], []
    for vi, v in enumerate(VIEWS):
        path = os.path.join(img_root, "images", v, f"{a.seg}_{fn:06d}.jpg")
        if not os.path.exists(path): continue
        k, d = sift(path, v)
        used = {}
        for o in nb:
            iid = reg[o]["img"].get(v)
            if iid is None: continue
            ok, od, op = old_feats(iid)
            for qi, ti in match(d, od):
                pid = op[ti]
                if pid >= 0 and qi not in used:
                    used[qi] = pid
        for qi, pid in used.items():
            p2.append(k[qi]); p3.append(XYZ[pid]); ci.append(vi)
    if len(p2) < a.min_inliers: return fn, None, f"few matches {len(p2)}"
    ro = pycolmap.RANSACOptions(); ro.max_error = 4.0
    res = pycolmap.estimate_and_refine_generalized_absolute_pose(np.array(p2, np.float64), np.array(p3, np.float64), ci,
                                                                 CFR_RIGID, [CAM] * len(VIEWS), ro)
    if res is None: return fn, None, "ransac failed"
    rw = res["rig_from_world"]; R = rw.rotation.matrix(); t = np.asarray(rw.translation); ni = int(res["num_inliers"])
    Ri, ti = interp_pose(fn, nb)
    C = -R.T @ t; Ci = -Ri.T @ ti
    dt = float(np.linalg.norm(C - Ci)); dr = float(np.degrees((Rot.from_matrix(R) * Rot.from_matrix(Ri).inv()).magnitude()))
    inl = np.asarray(res["inlier_mask"], bool)
    P2, P3, CI = np.array(p2)[inl], np.array(p3)[inl], np.array(ci)[inl]
    err = []
    for vi in np.unique(CI):
        Rv, tv = CFR[VIEWS[vi]]; s = CI == vi
        pc = (P3[s] @ R.T + t) @ Rv.T + tv
        uv = pc[:, :2] / pc[:, 2:3] * vr.f + vr.c
        err.append(np.linalg.norm(uv - P2[s], axis=1))
    rms = float(np.sqrt(np.mean(np.concatenate(err) ** 2)))
    ok = ni >= a.min_inliers and dt <= a.max_dt and dr <= a.max_drot
    return fn, {"R": R.tolist(), "t": t.tolist(), "inliers": ni, "matches": len(p2), "rms_px": rms, "d_interp": dt,
                "drot_interp": dr, "ok": ok}, None

if __name__ == "__main__":
    t0 = time.time()
    if a.test:
        pick = regnums[a.nb + 5:-a.nb - 5][:: max(1, (len(regnums) - 2 * a.nb - 10) // a.test)][:a.test]
        jobs = [(int(f), a.root, int(f)) for f in pick]
    else:
        new = json.load(open(a.frames))[a.seg]
        jobs = [(int(f), a.new_root, None) for f in new if f not in reg]
    print(f"{len(jobs)} frames to localize ({'test' if a.test else 'new'})", flush=True)
    out = {}; fails = {}
    with Pool(a.workers) as pool:
        cs = max(1, len(jobs) // (a.workers * 4))
        for k, (fn, r, why) in enumerate(pool.imap_unordered(localize, jobs, chunksize=cs)):
            if r is None: fails[fn] = why
            else: out[f"{a.seg}_{fn:06d}"] = r
            if (k + 1) % 100 == 0: print(f"  {k + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    ok = [r for r in out.values() if r["ok"]]
    print(f"done {time.time() - t0:.0f}s: solved {len(out)}, accepted {len(ok)}, failed {len(fails)}", flush=True)
    if ok:
        q = lambda k: np.percentile([r[k] for r in ok], [50, 90, 99]).round(3).tolist()  # noqa: E731
        print("inliers p50/90/99", q("inliers"), "rms_px", q("rms_px"), "d_interp", q("d_interp"), "drot_interp", q("drot_interp"))
    if a.test:
        errs_t, errs_r = [], []
        for key, r in out.items():
            fn = int(key.split("_")[1]); g = reg[fn]
            C = -np.array(r["R"]).T @ np.array(r["t"]); Cg = -g["R"].T @ g["t"]
            errs_t.append(np.linalg.norm(C - Cg)); errs_r.append(np.degrees((Rot.from_matrix(np.array(r["R"])) * Rot.from_matrix(g["R"]).inv()).magnitude()))
        print("TEST vs SfM pose: position err (SfM units) p50/90/max", np.percentile(errs_t, [50, 90, 100]).round(4).tolist(),
              "rotation err deg p50/90/max", np.percentile(errs_r, [50, 90, 100]).round(3).tolist())
    json.dump({"poses": out, "failed": fails}, open(a.out, "w"))
