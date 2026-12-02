#!/usr/bin/env python3
"""Re-register a misaligned stretch of frames against the rest of a model, which stays fixed.
Deregisters the chosen frames (segment + kept-frame index range, or camera height above the median of a reference
segment), then runs incremental mapping from that model with fix_existing_frames, so the frames come back via PnP
against the trusted structure instead of the global solver's averaged rotations.
Usage: reregister.py DB MODEL GRAVITY_JSON OUT --seg 085 [--min_rise 0.5 --ref 084 | --frames FROM-TO] --images IMAGE_DIR [--threads 40]
"""
import argparse, json, os
import numpy as np, pycolmap

ap = argparse.ArgumentParser()
ap.add_argument("db"); ap.add_argument("model"); ap.add_argument("grav"); ap.add_argument("out")
ap.add_argument("--seg", required=True); ap.add_argument("--ref", default=None)
ap.add_argument("--min_rise", type=float, default=0.5); ap.add_argument("--threads", type=int, default=40)
ap.add_argument("--images", required=True)
ap.add_argument("--frames", default="", help="FROM-TO: deregister the --seg frames in this number range instead of using heights")
a = ap.parse_args()
rec = pycolmap.Reconstruction(a.model)
T = np.array(json.load(open(a.grav))["T"]); R, t = T[:3, :3], T[:3, 3]
def h(im): return (R @ im.projection_center() + t)[2]
key = lambda im: im.name.split("/")[1][:10]
ref = np.median([h(im) for im in rec.images.values() if a.ref and key(im).startswith(a.ref)]) if a.ref else -1e9
if a.frames:
    lo, hi = map(int, a.frames.split("-"))
    drop = {im.frame_id for im in rec.images.values() if key(im).startswith(a.seg) and lo <= int(key(im).split("_")[1]) <= hi}
else:
    drop = {im.frame_id for im in rec.images.values() if key(im).startswith(a.seg) and h(im) > ref + a.min_rise}
names = sorted({im.name for im in rec.images.values()})
print("frames", rec.num_frames(), "deregister", len(drop), "ref height", round(float(ref), 2), flush=True)
for fid in drop:
    rec.deregister_frame(fid)
base = a.out + "_base"; os.makedirs(base, exist_ok=True); rec.write(base)
o = pycolmap.IncrementalPipelineOptions()
o.image_names = names; o.fix_existing_frames = True; o.multiple_models = False
o.constant_rigs = set(rec.rigs.keys()); o.constant_cameras = set(rec.cameras.keys()); o.ba_refine_sensor_from_rig = False; o.num_threads = a.threads; o.extract_colors = False
o.ba_refine_focal_length = False; o.ba_refine_principal_point = False; o.ba_refine_extra_params = False
os.makedirs(a.out, exist_ok=True)
res = pycolmap.incremental_mapping(a.db, a.images, a.out, o, input_path=base)
for i, r in res.items():
    print(i, r.summary(), flush=True)
