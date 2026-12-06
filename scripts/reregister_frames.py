#!/usr/bin/env python3
"""Re-register a misplaced time segment into an otherwise good rig model, keeping the rest fixed.
Usage: reregister_frames.py DB IMAGES MODEL_IN OUT_DIR --frames F0-F1 [--threads 32]
1. Deregister every rig frame whose images have frame numbers in [F0, F1] (their observations are removed).
2. Continue incremental mapping from that model with fix_existing_frames=True: only the removed frames are re-registered
   (from the database matches) and refined; existing poses do not move, so scale and layout elsewhere are unchanged.
Use when a global SfM placed one weakly linked segment wrongly (e.g. a room joined to the rest only through a doorway).
"""
import argparse
import os
import time

import pycolmap

ap = argparse.ArgumentParser()
ap.add_argument("db")
ap.add_argument("images")
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--frames", required=True)
ap.add_argument("--threads", type=int, default=32)
a = ap.parse_args()
f0, f1 = map(int, a.frames.split("-"))
fnum = lambda n: int(n.split("/")[1].split("_")[1].split(".")[0])  # noqa: E731
r = pycolmap.Reconstruction(a.model)
drop = sorted({img.frame_id for img in r.images.values() if img.has_pose and f0 <= fnum(img.name) <= f1})
print(f"model: {r.num_reg_frames()} reg frames, {r.num_points3D()} points; deregistering {len(drop)} frames in {f0}-{f1}", flush=True)
for fid in drop:
    r.deregister_frame(fid)
cut = os.path.join(a.out, "cut")
os.makedirs(cut, exist_ok=True)
r.write(cut)
print(f"cut model: {r.num_reg_frames()} reg frames, {r.num_points3D()} points", flush=True)
o = pycolmap.IncrementalPipelineOptions()
o.fix_existing_frames = True
o.num_threads = a.threads
o.multiple_models = False
o.ba_refine_focal_length = False
o.ba_refine_principal_point = False
o.ba_refine_extra_params = False
o.ba_refine_sensor_from_rig = False
t = time.time()
res = pycolmap.incremental_mapping(a.db, a.images, os.path.join(a.out, "sparse"), o, input_path=cut)
for k, m in res.items():
    back = sum(1 for img in m.images.values() if img.has_pose and f0 <= fnum(img.name) <= f1)
    print(f"model {k}: {m.num_reg_frames()} reg frames, {m.num_points3D()} points, re-registered images in range: {back}, "
          f"{time.time() - t:.0f}s", flush=True)
