#!/usr/bin/env python3
"""Rig SfM with pycolmap (CPU) on rendered pinhole views.
Usage: run_sfm.py ROOT OUT [--views L1C,L0L,...] [--threads 24] [--mapper global|incremental] [--steps extract,rig,match,map]
ROOT has images/<VIEW>/<SEG>_<frame>.jpg and masks/<VIEW>/<name>.png. First view = reference sensor.
Intrinsics and sensor_from_rig are exact by construction -> fixed in BA.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pycolmap

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from toyo.views import ViewRig  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("out")
ap.add_argument("--views", default="L1C,L1L,L1R,L1U,L1D,L0L,L0R,L0U")
ap.add_argument("--threads", type=int, default=24)
ap.add_argument("--match_threads", type=int, default=0, help="matching threads; COLMAP runs a matcher AND a verifier pool of this size, so peak runnable threads ~2x (default threads//2)")
ap.add_argument("--max_features", type=int, default=4096)
ap.add_argument("--overlap", type=int, default=10)
ap.add_argument("--mapper", default="global")
ap.add_argument("--steps", default="extract,rig,match,map")
ap.add_argument("--extra_pairs", default="", help="text file with extra 'imgA imgB' pairs to match")
ap.add_argument("--pairs", default="smart", help="smart (view-adjacent sequential pairs) | colmap (match_sequential + expand_rig)")
ap.add_argument("--max_view_angle", type=float, default=60.0, help="smart: match views whose rig axes differ by <= this")
ap.add_argument("--quad", default="16,32,64", help="smart: extra frame offsets beyond --overlap")
ap.add_argument("--vocab", default="", help="vocab tree (faiss) for retrieval pairs (loop closure / cross-segment)")
ap.add_argument("--vocab_views", default="L1C,L1L,L1R,L0L,L0R", help="query views for retrieval")
ap.add_argument("--vocab_every", type=int, default=2, help="query every k-th frame")
ap.add_argument("--vocab_k", type=int, default=15)
ap.add_argument("--vocab_min_gap", type=int, default=0,
                help=">0: retrieve vocab_k candidates per query, drop pairs whose frame indices differ by < this "
                     "(same segment only; sequential pairs cover those), keep the best --vocab_keep per query")
ap.add_argument("--vocab_keep", type=int, default=8)
ap.add_argument("--map_segs", default="", help="map step only: comma list of segments to reconstruct (pairs to other segments are ignored). "
                "Use when segments look alike (wings, floors) and cross-segment matches are aliased.")
ap.add_argument("--map_ranges", default="", help="map step only: comma list SEG:FROM-TO (frame numbers, inclusive); "
                "maps just these frames, e.g. to rebuild a weak stretch on its own and merge chunks later by Sim3")
ap.add_argument("--db", default="", help="database path (default OUT/database.db), e.g. a filtered copy for the map step")
ap.add_argument("--tag", default="", help="suffix for the sparse output directory and the log")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
db_path = a.db or os.path.join(a.out, "database.db")
views = a.views.split(",")
steps = a.steps.split(",")
vr = ViewRig()
log = {}


def tic():
    return time.time()


names = []
for v in views:
    names += sorted(os.path.relpath(f, os.path.join(a.root, "images")) for f in glob.glob(os.path.join(a.root, "images", v, "*.jpg")))
print(len(names), "images in", len(views), "views", flush=True)

if "extract" in steps:
    t = tic()
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    reader.camera_params = f"{vr.f},{vr.f},{vr.c},{vr.c}"
    reader.mask_path = os.path.join(a.root, "masks")
    ext = pycolmap.FeatureExtractionOptions()
    ext.num_threads = a.threads
    ext.use_gpu = False
    ext.sift.max_num_features = a.max_features
    ext.sift.max_num_orientations = 1
    pycolmap.extract_features(db_path, os.path.join(a.root, "images"), image_names=names,
                              camera_mode=pycolmap.CameraMode.PER_FOLDER, reader_options=reader,
                              extraction_options=ext, device=pycolmap.Device.cpu)
    log["extract_s"] = time.time() - t
    print("extract", log["extract_s"], flush=True)
    # The intrinsics are exact (virtual pinhole views): mark the focal length as known, otherwise every pair is verified
    # with a fundamental matrix, which is degenerate on close walls (see docs/HANDOFF.md, reverify_calibrated.py).
    import sqlite3
    _db = sqlite3.connect(db_path); _db.execute("UPDATE cameras SET prior_focal_length = 1"); _db.commit(); _db.close()

if "rig" in steps:
    # cam_from_ref = cam_from_rig(v) * rig_from_cam(ref)
    Rr, tr = vr.cam_from_rig(views[0])
    cams = []
    for k, v in enumerate(views):
        cam = pycolmap.Camera(model="PINHOLE", width=vr.size, height=vr.size, params=[vr.f, vr.f, vr.c, vr.c])
        cam.has_prior_focal_length = True  # exact intrinsics: lets verification use the essential matrix
        if k == 0:
            cams.append(pycolmap.RigConfigCamera(ref_sensor=True, image_prefix=f"{v}/", camera=cam))
            continue
        Rv, tv = vr.cam_from_rig(v)
        R = Rv @ Rr.T
        tt = tv - R @ tr
        cams.append(pycolmap.RigConfigCamera(ref_sensor=False, image_prefix=f"{v}/", camera=cam,
                                             cam_from_rig=pycolmap.Rigid3d(pycolmap.Rotation3d(R), tt)))
    cfg = pycolmap.RigConfig(cameras=cams)
    db = pycolmap.Database.open(db_path)
    pycolmap.apply_rig_config([cfg], db)
    db.close()
    print("rig config applied", flush=True)

def smart_pairs():
    """Sequential frame pairs within each segment; only view pairs whose axes are within max_view_angle."""
    axes = {v: vr.R_rv[v][:, 2] for v in views}
    vp = [(va, vb) for va in views for vb in views
          if np.degrees(np.arccos(np.clip(axes[va] @ axes[vb], -1, 1))) <= a.max_view_angle]
    frames = {}
    for n in names:
        v, f = n.split("/")
        frames.setdefault(f.split("_")[0], set()).add(f)
    offs = list(range(1, a.overlap + 1)) + [int(q) for q in a.quad.split(",") if q]
    pairs = []
    for seg, fs in frames.items():
        fs = sorted(fs)
        for i in range(len(fs)):
            for o in offs:
                if i + o < len(fs):
                    pairs += [(f"{va}/{fs[i]}", f"{vb}/{fs[i + o]}") for va, vb in vp]
    return pairs, vp


if "match" in steps:
    t = tic()
    mo = pycolmap.FeatureMatchingOptions()
    mo.num_threads = a.match_threads or max(1, a.threads // 2)
    mo.use_gpu = False
    mo.skip_image_pairs_in_same_frame = True
    vo = pycolmap.TwoViewGeometryOptions()
    vo.filter_stationary_matches = True
    if a.pairs == "smart":
        pairs, vp = smart_pairs()
        pf = os.path.join(a.out, "pairs_smart.txt")
        with open(pf, "w") as fh:
            fh.writelines(f"{x} {y}\n" for x, y in pairs)
        print(f"smart pairs {len(pairs)} ({len(vp)} view pairs: {vp})", flush=True)
        ip = pycolmap.ImportedPairingOptions()
        ip.match_list_path = pf
        pycolmap.match_image_pairs(db_path, matching_options=mo, pairing_options=ip, verification_options=vo,
                                   device=pycolmap.Device.cpu)
        log["n_pairs_smart"] = len(pairs)
    else:
        po = pycolmap.SequentialPairingOptions()
        po.overlap = a.overlap
        po.quadratic_overlap = True
        po.expand_rig_images = True
        po.num_threads = a.threads
        pycolmap.match_sequential(db_path, matching_options=mo, pairing_options=po, verification_options=vo,
                                  device=pycolmap.Device.cpu)
    log["match_seq_s"] = time.time() - t
    print("match sequential", log["match_seq_s"], flush=True)
    if a.vocab:
        t = tic()
        qv = a.vocab_views.split(",")
        allf = sorted({n.split("/")[1] for n in names})
        q = [f"{v}/{f}" for f in allf[::a.vocab_every] for v in qv if f"{v}/{f}" in set(names)]
        qf = os.path.join(a.out, "vocab_queries.txt")
        open(qf, "w").writelines(x + "\n" for x in q)
        vt = pycolmap.VocabTreePairingOptions()
        vt.vocab_tree_path = a.vocab
        vt.num_images = a.vocab_k
        if a.vocab_min_gap > 0:
            vt.num_threads = a.threads
            db = pycolmap.Database.open(db_path)
            n2i = {im.name: im.image_id for im in db.read_all_images()}
            i2n = {v: k for k, v in n2i.items()}
            gen = pycolmap.VocabTreePairGenerator(vt, db, [n2i[x] for x in q if x in n2i])
            cand = gen.all_pairs()
            db.close()
            seg_idx = lambda n: (n.split("/")[1].split("_")[0], int(n.split("/")[1].split("_")[1].split(".")[0]))  # noqa: E731
            kept, per_q = [], {}
            for i1, i2 in cand:
                n1, n2 = i2n[i1], i2n[i2]
                (s1, f1), (s2, f2) = seg_idx(n1), seg_idx(n2)
                near = s1 == s2 and abs(f1 - f2) < a.vocab_min_gap  # other segments always count as far
                if near or per_q.get(i1, 0) >= a.vocab_keep:
                    continue
                per_q[i1] = per_q.get(i1, 0) + 1
                kept.append((n1, n2))
            pf = os.path.join(a.out, "pairs_vocab_far.txt")
            with open(pf, "w") as fh:
                fh.writelines(f"{x} {y}\n" for x, y in kept)
            print(f"vocab: {len(cand)} candidates, {len(kept)} far pairs (gap >= {a.vocab_min_gap}) kept", flush=True)
            log["n_vocab_cand"], log["n_vocab_far"] = len(cand), len(kept)
            ip = pycolmap.ImportedPairingOptions()
            ip.match_list_path = pf
            pycolmap.match_image_pairs(db_path, matching_options=mo, pairing_options=ip, verification_options=vo,
                                       device=pycolmap.Device.cpu)
        else:
            pycolmap.match_vocabtree(db_path, matching_options=mo, pairing_options=vt, verification_options=vo,
                                     device=pycolmap.Device.cpu)
        log["match_vocab_s"] = time.time() - t
        log["n_vocab_queries"] = len(q)
        print("match vocab", log["match_vocab_s"], len(q), "queries", flush=True)
    if a.extra_pairs:
        t = tic()
        ip = pycolmap.ImportedPairingOptions()
        ip.match_list_path = a.extra_pairs
        pycolmap.match_image_pairs(db_path, matching_options=mo, pairing_options=ip, verification_options=vo,
                                   device=pycolmap.Device.cpu)
        log["match_extra_s"] = time.time() - t
        print("match extra", log["match_extra_s"], flush=True)

if "map" in steps:
    t = tic()
    sp = os.path.join(a.out, f"sparse_{a.mapper}{'_' + a.tag if a.tag else ''}")
    map_names = [n for n in names if n.split("/")[1].split("_")[0] in a.map_segs.split(",")] if a.map_segs else []
    if a.map_ranges:
        rr = [(r.split(":")[0], *map(int, r.split(":")[1].split("-"))) for r in a.map_ranges.split(",")]
        def in_r(n):
            sg, fr_ = n.split("/")[1].split(".")[0].split("_")
            return any(sg == s0 and lo <= int(fr_) <= hi for s0, lo, hi in rr)
        map_names = [n for n in names if in_r(n)]
        print("map_ranges:", len(map_names), "images", flush=True)
    os.makedirs(sp, exist_ok=True)
    if a.mapper == "global":
        go = pycolmap.GlobalPipelineOptions()
        go.num_threads = a.threads
        if map_names:
            go.image_names = map_names
        for k in ("ba_refine_focal_length", "ba_refine_principal_point", "ba_refine_extra_params", "ba_refine_sensor_from_rig"):
            if hasattr(go, k):
                setattr(go, k, False)
        go.mapper.num_threads = a.threads
        go.mapper.refine_sensor_from_rig = False
        ba = go.mapper.bundle_adjustment
        ba.refine_focal_length = False
        ba.refine_principal_point = False
        ba.refine_extra_params = False
        ba.refine_sensor_from_rig = False
        recs = pycolmap.global_mapping(db_path, os.path.join(a.root, "images"), sp, go)
    else:
        io = pycolmap.IncrementalPipelineOptions()
        io.num_threads = a.threads
        if map_names:
            io.image_names = map_names
        io.ba_refine_focal_length = False
        io.ba_refine_principal_point = False
        io.ba_refine_extra_params = False
        io.ba_refine_sensor_from_rig = False
        recs = pycolmap.incremental_mapping(db_path, os.path.join(a.root, "images"), sp, io)
    log["map_s"] = time.time() - t
    summ = {}
    for i, r in recs.items():
        segs = {}
        for img in r.images.values():
            if img.has_pose:
                s = img.name.split("/")[1].split("_")[0]
                segs[s] = segs.get(s, 0) + 1
        summ[int(i)] = {"images_reg": r.num_reg_images(), "frames_reg": r.num_reg_frames() if hasattr(r, "num_reg_frames") else None,
                        "points": r.num_points3D(), "mean_reproj": r.compute_mean_reprojection_error(), "per_seg_images": segs}
    log["models"] = summ
    print("map", json.dumps(log, indent=1), flush=True)
json.dump(log, open(os.path.join(a.out, f"sfm_log_{a.tag + '_' if a.tag else ''}{int(time.time())}.json"), "w"), indent=1)
