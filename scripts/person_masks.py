#!/usr/bin/env python3
"""People masks for rendered views (CPU, ultralytics YOLO-seg) + static stick/nadir cone + view validity.
Usage: person_masks.py ROOT VIEW [VIEW ...] [--model yolo11l-seg.pt] [--imgsz 1024] [--dilate 21] [--shard i/n]
Reads ROOT/images/VIEW/*.jpg, ROOT/valid/VIEW.png. Writes:
  ROOT/masks/VIEW/<name>.png        COLMAP-style keep mask (255 keep, 0 ignore) = valid & ~dilated(people) & ~nadir
  ROOT/people/VIEW/<name>.png       raw (undilated) people mask, 255 = person/bag
Threads: torch uses OMP_NUM_THREADS; ultralytics' own torch.set_num_threads call is neutralised.
"""
import argparse
import glob
import os
import sys
import time

import torch

torch.set_num_threads = lambda n: None  # keep OMP_NUM_THREADS (ws thread rule); ultralytics would force 8
import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from toyo.views import ViewRig  # noqa: E402
from ultralytics import YOLO  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("views", nargs="+")
ap.add_argument("--model", default=os.path.join(os.environ["T"], "models", "yolo11l-seg.pt"))
ap.add_argument("--imgsz", type=int, default=1024)
ap.add_argument("--conf", type=float, default=0.2)
ap.add_argument("--dilate", type=int, default=21)
ap.add_argument("--nadir_deg", type=float, default=30.0)
ap.add_argument("--shard", default="0/1")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
si, sn = map(int, a.shard.split("/"))
CLASSES = [0, 24, 26]  # person, backpack, handbag
model = YOLO(a.model)
vr = ViewRig()
ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.dilate + 1, 2 * a.dilate + 1))
t0, n = time.time(), 0
for v in a.views:
    valid = cv2.imread(os.path.join(a.root, "valid", f"{v}.png"), 0) > 0
    # static nadir cone (stick + hand): rays within nadir_deg of rig +y
    S = vr.size
    i = np.arange(S) + 0.5
    uu, vv = np.meshgrid(i, i)
    rays = np.stack([(uu - vr.c) / vr.f, (vv - vr.c) / vr.f, np.ones_like(uu)], -1) @ vr.R_rv[v].T
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    nadir = rays[..., 1] > np.cos(np.deg2rad(a.nadir_deg))
    os.makedirs(os.path.join(a.root, "masks", v), exist_ok=True)
    os.makedirs(os.path.join(a.root, "people", v), exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.root, "images", v, "*.jpg")))[si::sn]
    if a.limit:
        files = files[:a.limit]
    for f in files:
        name = os.path.basename(f)
        outm = os.path.join(a.root, "masks", v, name + ".png")
        if os.path.exists(outm):
            continue
        im = cv2.imread(f)
        r = model.predict(im, imgsz=a.imgsz, conf=a.conf, classes=CLASSES, retina_masks=True, verbose=False, device="cpu")[0]
        people = np.zeros(im.shape[:2], bool)
        if r.masks is not None:
            people = r.masks.data.cpu().numpy().astype(bool).any(0)
            if people.shape != im.shape[:2]:
                people = cv2.resize(people.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        dil = cv2.dilate(people.astype(np.uint8), ker) > 0
        keep = valid & ~dil & ~nadir
        cv2.imwrite(outm, keep.astype(np.uint8) * 255)
        cv2.imwrite(os.path.join(a.root, "people", v, name + ".png"), people.astype(np.uint8) * 255)
        n += 1
print(f"shard {a.shard} views {a.views}: {n} images in {time.time() - t0:.0f}s ({(time.time() - t0) / max(n, 1):.2f}s/img)", flush=True)
