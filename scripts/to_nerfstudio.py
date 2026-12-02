#!/usr/bin/env python3
"""Training scene (scene.json, OpenCV w2c) -> Nerfstudio transforms.json for other trainers (e.g. Spirula Studio).
Holdout frames are left out of the training file and written to holdout.json (same format) for our own evaluation.
Masks: masks_train (255 = keep, 0 = ignore). Seed points from points.npy -> points.ply.
Usage: to_nerfstudio.py SCENE_DIR OUT_DIR [--img_prefix images/] [--mask_prefix masks/]
"""
import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("scene"); ap.add_argument("out")
ap.add_argument("--img_prefix", default="images/"); ap.add_argument("--mask_prefix", default="masks/")
a = ap.parse_args()
sc = json.load(open(os.path.join(a.scene, "scene.json"))); os.makedirs(a.out, exist_ok=True)
flip = np.diag([1, -1, -1, 1.0])  # OpenCV camera -> OpenGL camera
tr, ho = [], []
for f in sc["frames"]:
    c2w = np.linalg.inv(np.array(f["w2c"])) @ flip
    fx, fy, cx, cy = f["K"]
    e = {"file_path": a.img_prefix + f["image"], "mask_path": a.mask_prefix + f["mask"], "transform_matrix": c2w.tolist(),
         "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy, "w": f["w"], "h": f["h"]}
    (ho if f["holdout"] else tr).append(e)
P = np.load(os.path.join(a.scene, "points.npy"))
with open(os.path.join(a.out, "points.ply"), "wb") as fh:
    fh.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" % len(P)).encode())
    rec = np.zeros(len(P), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = P[:, 0], P[:, 1], P[:, 2]
    rgb = np.clip(P[:, 3:6] * 255, 0, 255).astype(np.uint8); rec["r"], rec["g"], rec["b"] = rgb.T
    fh.write(rec.tobytes())
base = {"camera_model": "OPENCV", "k1": 0, "k2": 0, "p1": 0, "p2": 0, "ply_file_path": "points.ply"}
json.dump(dict(base, frames=tr), open(os.path.join(a.out, "transforms.json"), "w"))
json.dump(dict(base, frames=ho), open(os.path.join(a.out, "holdout.json"), "w"))
print("train", len(tr), "holdout", len(ho), "points", len(P))
