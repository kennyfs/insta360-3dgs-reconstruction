#!/usr/bin/env python3
"""Register images that are in the database but not in a model (e.g. frames added by add_frames.py) while every frame
already in the model stays fixed: incremental mapping continued from the model with fix_existing_frames.
Usage: register_new.py DB MODEL OUT --segs 082,083 --images IMAGE_DIR [--threads 40]
Only images of the listed segments are considered.
"""
import argparse, os, sqlite3
import pycolmap

ap = argparse.ArgumentParser()
ap.add_argument("db"); ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--segs", required=True); ap.add_argument("--images", required=True); ap.add_argument("--threads", type=int, default=40)
a = ap.parse_args()
rec = pycolmap.Reconstruction(a.model); segs = a.segs.split(",")
db = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
names = sorted({n for (n,) in db.execute("SELECT name FROM images") if n.split("/")[1][:3] in segs} | {im.name for im in rec.images.values()})
print("model frames", rec.num_frames(), "images considered", len(names), flush=True)
o = pycolmap.IncrementalPipelineOptions()
o.image_names = names; o.fix_existing_frames = True; o.multiple_models = False
o.constant_rigs = set(rec.rigs.keys()); o.constant_cameras = set(rec.cameras.keys()); o.ba_refine_sensor_from_rig = False
o.num_threads = a.threads; o.extract_colors = False
o.ba_refine_focal_length = False; o.ba_refine_principal_point = False; o.ba_refine_extra_params = False
os.makedirs(a.out, exist_ok=True)
res = pycolmap.incremental_mapping(a.db, a.images, a.out, o, input_path=a.model)
for i, r in res.items():
    print(i, "frames", r.num_frames(), "images", r.num_reg_images(), flush=True)
