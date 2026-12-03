#!/usr/bin/env python3
"""Localize still photos (e.g. phone photos) against a FIXED SfM model (frames and 3D points do not move).
No time prior: candidates come from vocab-tree retrieval over all model images. The photos' SIFT go into a COPY of
the database (the original stays untouched). For each photo: match its SIFT to the retrieved images' keypoints
(ratio + cross check), take the 3D points of the matched keypoints and solve the pose with LO-RANSAC + refinement,
refining the focal length and radial distortion from the EXIF prior.
Also reports, per photo, how much finer it samples the surfaces than the best video view of the same 3D points
(px per metre ratio, from depth and focal length; the video's real detail is lower still, because of blur).
Usage: localize_photos.py MODEL DB DB_COPY VOCAB PHOTO_DIR PHOTOS_CSV OUT_JSON [--files a.jpg,b.jpg] [--workers 24]
       [--transform T.json] [--plot top.png]
Rig mode (stitched panoramas cut into pinhole views by pano_views.py): --rig PANO_VIEWS_JSON, PHOTO_DIR = its
images/ folder, --files = panorama stems; all views of one panorama are solved together as a rig with fixed
intrinsics (generalized absolute pose). PHOTOS_CSV is then ignored (pass any file).
"""
import argparse, csv, json, os, shutil, sqlite3, sys, time
import cv2
import numpy as np
import pycolmap
from multiprocessing import Pool

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("db"); ap.add_argument("db_copy"); ap.add_argument("vocab")
ap.add_argument("photo_dir"); ap.add_argument("photos_csv"); ap.add_argument("out")
ap.add_argument("--files", default="", help="comma list of photo files (default: all in the CSV)")
ap.add_argument("--max_size", type=int, default=1600, help="SIFT on photos downscaled to this long side")
ap.add_argument("--retrieve", type=int, default=50); ap.add_argument("--min_inliers", type=int, default=60)
ap.add_argument("--max_error", type=float, default=8.0, help="RANSAC threshold in full-resolution photo pixels")
ap.add_argument("--workers", type=int, default=24); ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--transform", default=""); ap.add_argument("--plot", default="")
ap.add_argument("--video_f", type=float, default=720.0, help="focal length of the video views (px)")
ap.add_argument("--rig", default="", help="pano_views.json: rig mode for panoramas")
ap.add_argument("--cand_cache", default="", help="JSON cache of the retrieval candidates (skips the vocab tree)")
ap.add_argument("--expand", type=int, default=3, help="add all views of registered frames within +-N of the best frames")
ap.add_argument("--min_ratio", type=float, default=0.12, help="minimum inlier ratio to accept")
ap.add_argument("--min_pair", type=int, default=15, help="minimum verified matches per photo-image pair")
ap.add_argument("--f_thresh", type=float, default=3.0, help="fundamental-matrix RANSAC threshold (px)")
a = ap.parse_args()
cv2.setNumThreads(1)
t0 = time.time()
def log(*x): print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)

RIG = json.load(open(a.rig)) if a.rig else None
if RIG:
    rows = {}
    stems = a.files.split(",")
    VIEWS = sorted(RIG["views"])
    files = [f"{v}/{st}" for st in stems for v in VIEWS]
else:
    rows = {r["file"]: r for r in csv.DictReader(open(a.photos_csv))}
    files = a.files.split(",") if a.files else sorted(rows)

# ---- 1. photo features into a copy of the database
if not os.path.exists(a.db_copy):
    shutil.copyfile(a.db, a.db_copy)
    log("db copied")
with sqlite3.connect(a.db_copy) as c:
    have = {n for (n,) in c.execute("select name from images")}
todo = [f for f in files if f not in have]
if todo:
    ro = pycolmap.ImageReaderOptions(); ro.camera_model = "SIMPLE_RADIAL"
    if RIG:
        c_ = (RIG["size"] - 1) / 2; ro.camera_model = "PINHOLE"; ro.camera_params = f"{RIG['f']},{RIG['f']},{c_},{c_}"
    eo = pycolmap.FeatureExtractionOptions(); eo.use_gpu = False; eo.num_threads = a.threads
    eo.max_image_size = a.max_size; eo.sift.max_num_features = 8192
    pycolmap.extract_features(a.db_copy, a.photo_dir, image_names=todo, reader_options=ro, extraction_options=eo,
                              camera_mode=pycolmap.CameraMode.PER_IMAGE)
    log(f"extracted {len(todo)} photos")
with sqlite3.connect(a.db_copy) as c:
    n2i = {n: i for (i, n) in c.execute("select image_id, name from images")}
qids = [n2i[f] for f in files if f in n2i]

# ---- 2. retrieval
rec = pycolmap.Reconstruction(a.model)
reg_ids = {i for i, im in rec.images.items() if im.has_pose}
i2n = {i: n for n, i in n2i.items()}
cache = json.load(open(a.cand_cache)) if a.cand_cache and os.path.exists(a.cand_cache) else {}
cand = {q: cache[i2n[q]] for q in qids if i2n[q] in cache}
need = [q for q in qids if q not in cand]
if need:
    vt = pycolmap.VocabTreePairingOptions(); vt.vocab_tree_path = a.vocab; vt.num_images = a.retrieve
    vt.num_threads = a.threads
    db = pycolmap.Database.open(a.db_copy)
    gen = pycolmap.VocabTreePairGenerator(vt, db, need)
    for q in need: cand[q] = []
    for i1, i2 in gen.all_pairs():
        if i1 in need and i2 in reg_ids: cand[i1].append(i2)
        elif i2 in need and i1 in reg_ids: cand[i2].append(i1)
    db.close()
    if a.cand_cache:
        cache.update({i2n[q]: cand[q] for q in need}); json.dump(cache, open(a.cand_cache, "w"))
log(f"retrieval: {sum(map(len, cand.values()))} candidate pairs for {len(qids)} photos ({len(need)} retrieved now)")

# ---- 3. localization
XYZ = {pid: p.xyz for pid, p in rec.points3D.items()}
TRACK = {pid: [e.image_id for e in p.track.elements] for pid, p in rec.points3D.items()}
POSE = {}
for i in reg_ids:
    cw = rec.images[i].cam_from_world(); POSE[i] = (cw.rotation.matrix(), np.asarray(cw.translation))
NAME = {i: rec.images[i].name for i in reg_ids}
FRAME_VIEWS = {}  # frame key (e.g. 371_000123) -> registered image ids of its views
for i in reg_ids:
    if "/" in NAME[i] and NAME[i].split("/")[1].startswith("371_"):
        FRAME_VIEWS.setdefault(NAME[i].split("/")[1][:-4], []).append(i)
FRAMES = sorted(FRAME_VIEWS); FPOS = {k: j for j, k in enumerate(FRAMES)}
def frame_of(i): return NAME[i].split("/")[1][:-4] if i in NAME and "/" in NAME[i] else None
def expand(frames, n):
    out = set()
    for k in frames:
        if k in FPOS:
            for j in range(max(0, FPOS[k] - n), min(len(FRAMES), FPOS[k] + n + 1)): out.update(FRAME_VIEWS[FRAMES[j]])
    return out

def feats(image_id):
    c = sqlite3.connect(f"file:{a.db_copy}?mode=ro", uri=True)
    r, cc, blob = c.execute("select rows, cols, data from keypoints where image_id=?", (image_id,)).fetchone()
    kp = np.frombuffer(blob, np.float32).reshape(r, cc)[:, :2]
    r, cc, blob = c.execute("select rows, cols, data from descriptors where image_id=?", (image_id,)).fetchone()
    de = np.frombuffer(blob, np.uint8).reshape(r, cc).astype(np.float32) / 512.0
    cam = c.execute("select width, height from cameras where camera_id=(select camera_id from images where image_id=?)",
                    (image_id,)).fetchone()
    c.close()
    return kp, de, cam

MT = None
def match(d1, d2):
    """Mutual nearest neighbours with the ratio test (FLANN kd-trees; brute force was too slow for 8k x 8k)."""
    global MT
    if MT is None: MT = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))
    if len(d1) < 2 or len(d2) < 2: return []
    m12 = MT.knnMatch(d1, d2, k=2); m21 = MT.knnMatch(d2, d1, k=1)
    back = {m[0].queryIdx: m[0].trainIdx for m in m21 if m}
    return [(p[0].queryIdx, p[0].trainIdx) for p in m12 if len(p) == 2 and p[0].distance < 0.8 * p[1].distance
            and p[0].distance < 0.7 and back.get(p[0].trainIdx) == p[0].queryIdx]

def verified(k1, k2, m):
    """Keep the matches consistent with one fundamental matrix (MAGSAC); drop the pair if fewer than --min_pair remain.
    Removes most wrong matches (repeated windows, ceiling grids) and wrongly retrieved images before the 2D-3D step."""
    if len(m) < a.min_pair: return []
    m = np.array(m); p1 = k1[m[:, 0]].astype(np.float64); p2 = k2[m[:, 1]].astype(np.float64)
    F, inl = cv2.findFundamentalMat(p1, p2, cv2.USAC_MAGSAC, a.f_thresh, 0.999, 2000)
    if F is None or inl is None: return []
    m = m[inl.ravel() > 0]
    return [tuple(x) for x in m] if len(m) >= a.min_pair else []

def p3d_of(image_id):
    return np.array([p.point3D_id if p.has_point3D() else -1 for p in rec.images[image_id].points2D], np.int64)

def corr(f, extra_frames=(), prior=None):
    """2D-3D matches of photo f against its retrieved images, then against all views of the best frames' neighbours.
    prior: (used, per_img) from an earlier pass; only images not matched yet are matched now."""
    qi = n2i[f]; kp, de, (w, h) = feats(qi)
    used, per_img = (dict(prior[0]), dict(prior[1])) if prior else ({}, {})
    done = set(per_img)
    def run(ids):
        for o in ids:
            if o in done or o not in POSE: continue
            done.add(o); op = p3d_of(o); n = 0; okp, ode, _ = feats(o)
            for a_, b_ in verified(kp, okp, match(de, ode)):
                if op[b_] >= 0:
                    n += 1
                    if a_ not in used: used[a_] = op[b_]
            per_img[o] = n
    run(cand.get(qi, []))
    fr_score = {}
    for o, n in per_img.items(): fr_score[frame_of(o)] = fr_score.get(frame_of(o), 0) + n
    best = [k for k, _ in sorted(fr_score.items(), key=lambda x: -x[1])[:3] if k]
    run(expand(set(best) | set(extra_frames), a.expand))
    return kp, (w, h), used, per_img

def solve(f, kp, wh, used, per_img, intr=None):
    w, h = wh
    r = rows[f]; f35 = float(r["focal35"]) if r.get("focal35") else 24.0
    f0 = f35 * np.hypot(w, h) / 43.27  # 35 mm equivalent focal length is defined on the diagonal
    if len(used) < a.min_inliers: return None, f"few 2D-3D matches {len(used)}"
    qk = np.array(list(used)); pids = np.array([used[k] for k in qk])
    p2 = kp[qk].astype(np.float64); p3 = np.array([XYZ[p] for p in pids], np.float64)
    fs, k1 = intr if intr else (1.0, 0.0)
    cam = pycolmap.Camera(model="SIMPLE_RADIAL", width=w, height=h, params=[f0 * fs, w / 2, h / 2, k1])
    eo = pycolmap.AbsolutePoseEstimationOptions(); eo.ransac.max_error = a.max_error
    ro = pycolmap.AbsolutePoseRefinementOptions()
    ro.refine_focal_length = intr is None; ro.refine_extra_params = intr is None
    res = pycolmap.estimate_and_refine_absolute_pose(p2, p3, cam, eo, ro)
    if res is None: return None, "ransac failed"
    inl = np.asarray(res["inlier_mask"], bool); ni = int(inl.sum())
    cw = res["cam_from_world"]; R = cw.rotation.matrix(); t = np.asarray(cw.translation)
    fr = float(cam.params[0]); k1 = float(cam.params[3])
    pc = p3[inl] @ R.T + t; uv = pc[:, :2] / pc[:, 2:3]; r2 = (uv ** 2).sum(1)
    uv = uv * (1 + k1 * r2)[:, None] * fr + np.array([cam.params[1], cam.params[2]])
    rms = float(np.sqrt(np.mean(((uv - p2[inl]) ** 2).sum(1))))
    ratios = []  # sampling density: photo px per unit length vs the best video view of the same 3D point
    for pid, z in zip(pids[inl], pc[:, 2]):
        best = 0.0
        for im in TRACK[pid]:
            if im not in POSE: continue
            Ri, ti = POSE[im]; zi = (Ri @ XYZ[pid] + ti)[2]
            if zi > 0: best = max(best, a.video_f / zi)
        if best > 0 and z > 0: ratios.append((fr / z) / best)
    fr_in = {}
    for pid in pids[inl]:
        for im in TRACK[pid]:
            k = frame_of(im)
            if k: fr_in[k] = fr_in.get(k, 0) + 1
    top = sorted(per_img.items(), key=lambda x: -x[1])[:5]
    return {"R": R.tolist(), "t": t.tolist(), "C": (-R.T @ t).tolist(), "f0": f0, "f": fr, "k1": k1, "w": w, "h": h,
            "lens": r.get("focal35"), "fixed_intr": intr is not None,
            "inliers": ni, "matches": len(used), "inlier_ratio": ni / len(used), "rms_px": rms,
            "px_ratio_p50": float(np.median(ratios)) if ratios else None,
            "px_ratio_p10_p90": np.percentile(ratios, [10, 90]).tolist() if ratios else None,
            "frames": [k for k, _ in sorted(fr_in.items(), key=lambda x: -x[1])[:3]],
            "top_views": [(NAME[i], n) for i, n in top],
            "ok": ni >= a.min_inliers and ni / len(used) >= a.min_ratio}, None

def localize(job):
    f, extra, intr, prior = job
    kp, wh, used, per_img = corr(f, extra, prior)
    r, why = solve(f, kp, wh, used, per_img, intr)
    return f, r, why, (used, per_img)

def localize_rig(stem):
    S = RIG["size"]; c_ = (S - 1) / 2; F = RIG["f"]
    p2, p3, ci, pidl, cams, cfr, vn = [], [], [], [], [], [], []
    for v in VIEWS:
        name = f"{v}/{stem}"
        if name not in n2i: continue
        qi = n2i[name]; kp, de, _ = feats(qi); used = {}
        for o in cand.get(qi, []):
            op = p3d_of(o); okp, ode, _ = feats(o)
            for a_, b_ in verified(kp, okp, match(de, ode)):
                if op[b_] >= 0 and a_ not in used: used[a_] = op[b_]
        k = len(cams)
        cams.append(pycolmap.Camera(model="PINHOLE", width=S, height=S, params=[F, F, c_, c_]))
        Rpc = np.array(RIG["views"][v]["pano_from_cam"]); cfr.append(pycolmap.Rigid3d(pycolmap.Rotation3d(Rpc.T), np.zeros(3)))
        vn.append(v)
        for q_, pid in used.items():
            p2.append(kp[q_]); p3.append(XYZ[pid]); ci.append(k); pidl.append(pid)
    if len(p2) < a.min_inliers: return stem, None, f"few 2D-3D matches {len(p2)}"
    ro_ = pycolmap.RANSACOptions(); ro_.max_error = 4.0
    res = pycolmap.estimate_and_refine_generalized_absolute_pose(np.array(p2, np.float64), np.array(p3, np.float64), ci,
                                                                 cfr, cams, ro_)
    if res is None: return stem, None, "ransac failed"
    rw = res["rig_from_world"]; R = rw.rotation.matrix(); t = np.asarray(rw.translation)
    inl = np.asarray(res["inlier_mask"], bool); ni = int(inl.sum())
    per_view = {vn[k]: int(((np.array(ci) == k) & inl).sum()) for k in range(len(vn))}
    return stem, {"R": R.tolist(), "t": t.tolist(), "C": (-R.T @ t).tolist(), "rig": True, "inliers": ni,
                  "matches": len(p2), "inlier_ratio": ni / len(p2), "rms_px": None, "px_ratio_p50": None,
                  "per_view_inliers": per_view, "ok": ni >= a.min_inliers}, None

order = sorted(files, key=lambda f: rows.get(f, {}).get("datetime", f)) if not RIG else []
with Pool(a.workers) as pool:
    out, fails = {}, {}
    if RIG:
        for f, r, why in pool.imap_unordered(localize_rig, stems):
            if r is None: fails[f] = why
            else: out[f] = r
    else:
        # pass 1: free intrinsics per photo
        p1, M1 = {}, {}
        for k, (f, r, _, m) in enumerate(pool.imap_unordered(localize, [(f, (), None, None) for f in order if f in n2i])):
            p1[f] = r; M1[f] = m
            if (k + 1) % 20 == 0: log(f"pass 1: {k + 1}/{len(order)}")
        # shared intrinsics per lens from the strong solutions
        INTR = {}
        for lens in {r["lens"] for r in p1.values() if r}:
            st = [r for r in p1.values() if r and r["lens"] == lens and r["inliers"] >= 150 and r["inlier_ratio"] >= 0.25]
            if len(st) >= 3:
                INTR[lens] = (float(np.median([r["f"] / r["f0"] for r in st])), float(np.median([r["k1"] for r in st])))
                log(f"lens {lens} mm: f/f0 {INTR[lens][0]:.3f} k1 {INTR[lens][1]:.3f} from {len(st)} photos "
                    f"(spread f/f0 p10-p90 {np.percentile([r['f'] / r['f0'] for r in st], [10, 90]).round(3).tolist()})")
        log(f"pass 1: {sum(1 for r in p1.values() if r and r['ok'])} accepted of {len(order)}")
        # pass 2: fixed intrinsics; candidates also from the frames that time-adjacent photos (+-2) were seen with
        jobs = []
        for j, f in enumerate(order):
            if f not in n2i: continue
            extra = set()
            for g in order[max(0, j - 2):j + 3]:
                if p1.get(g) and p1[g]["ok"]: extra.update(p1[g]["frames"])
            lens = rows[f].get("focal35")
            jobs.append((f, tuple(extra), INTR.get(lens), M1.get(f)))
        for k, (f, r, why, _) in enumerate(pool.imap_unordered(localize, jobs)):
            if r is None: fails[f] = why
            else: out[f] = r
            if (k + 1) % 20 == 0: log(f"pass 2: {k + 1}/{len(jobs)}")
        json.dump({"intrinsics": INTR}, open(a.out[:-5] + "_intr.json", "w"))
log(f"localized: {sum(r['ok'] for r in out.values())} accepted, {len(out)} solved, {len(fails)} failed of {len(files)}")
ok = [r for r in out.values() if r["ok"]]
if ok:
    q = lambda k: (np.percentile([r[k] for r in ok if r[k] is not None], [10, 50, 90]).round(3).tolist()  # noqa: E731
                   if any(r[k] is not None for r in ok) else None)
    log("p10/50/90 inliers", q("inliers"), "inlier_ratio", q("inlier_ratio"), "rms_px", q("rms_px"), "px_ratio", q("px_ratio_p50"))
    if not RIG: log("f/f0", np.percentile([r["f"] / r["f0"] for r in ok], [10, 50, 90]).round(3).tolist())
json.dump({"poses": out, "failed": fails}, open(a.out, "w"), indent=1)

# ---- 4. top-down plot: video path (one view per frame) and the accepted photos with their viewing direction
if a.plot:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    T = np.eye(4); up = np.array([0, -1.0, 0])
    if a.transform:
        J = json.load(open(a.transform)); T = np.array(J["T"])
        up = T[:3, :3] @ np.array(J["up_world_old"]); up /= np.linalg.norm(up)
    e1 = np.cross(up, [1.0, 0, 0]); e1 = e1 if np.linalg.norm(e1) > .1 else np.cross(up, [0, 1.0, 0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    P = lambda X: np.stack([(X @ T[:3, :3].T + T[:3, 3]) @ e1, (X @ T[:3, :3].T + T[:3, 3]) @ e2], -1)  # noqa: E731
    H = lambda X: (X @ T[:3, :3].T + T[:3, 3]) @ up  # noqa: E731
    vid = sorted((NAME[i], -POSE[i][0].T @ POSE[i][1]) for i in reg_ids if NAME[i].startswith("L1C/"))
    C = np.array([c for _, c in vid]); hc = H(C); split = np.median(hc)
    fig, axs = plt.subplots(1, 2, figsize=(22, 11))
    for ax, sel, title in zip(axs, [hc < split, hc >= split], ["lower floor (by camera height)", "upper floor"]):
        ax.plot(*P(C[sel]).T, ".", ms=1, color="0.6")
        for f, r in out.items():
            if not r["ok"]: continue
            c = np.array(r["C"]); hh = H(c[None])[0]
            if (hh >= split) != (title == "upper floor"): continue
            d = np.array(r["R"])[2] if not r.get("rig") else np.array(r["R"]).T @ np.array([0, 0, 1.0]); p = P(c[None])[0]; dd = P((c + 0.5 * d)[None])[0] - p
            ax.arrow(*p, *dd, color="C3", width=0.02, head_width=0.15)
            ax.text(*p, f[13:19] if not r.get("rig") else f[9:15], fontsize=6)
        ax.set_aspect("equal"); ax.set_title(title)
    plt.tight_layout(); plt.savefig(a.plot, dpi=110)
    log("plot", a.plot)
