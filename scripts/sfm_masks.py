#!/usr/bin/env python3
"""Conservative SfM masks from a detection subsample, so SfM can start before full person detection is done.
Usage: sfm_masks.py VIEWS_ROOT SUB_ROOT [--views ...] [--zone 0.15] [--dilate 25] [--nadir_deg 30]
  VIEWS_ROOT: images/<VIEW>/*.jpg, valid/<VIEW>.png         (all selected frames)
  SUB_ROOT  : inst/<VIEW>/<name>.json from person_masks2.py --mode detect on a frame subsample
Writes VIEWS_ROOT/masks/<VIEW>/<name>.png (COLMAP convention: mask of 'V/x.jpg' is 'V/x.jpg.png'; 255 = use).
  static per view := valid & ~nadir cone & ~dilate(person-box frequency >= --zone)   (the photographer zone)
  frames that have subsample detections additionally drop all their person instances (any CLIP score).
Frames without detections get a hard link to the per-view static mask (cheap: one inode per view).
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

cv2.setNumThreads(2)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from toyo.views import ViewRig  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("sub")
ap.add_argument("--views", default="L0C,L0L,L0R,L0U,L0D,L1C,L1L,L1R,L1U,L1D")
ap.add_argument("--zone", type=float, default=0.15)
ap.add_argument("--dilate", type=int, default=25)
ap.add_argument("--nadir_deg", type=float, default=30.0)
a = ap.parse_args()
vr = ViewRig()
ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.dilate + 1, 2 * a.dilate + 1))
summary = {}
for v in a.views.split(","):
    valid = cv2.imread(os.path.join(a.root, "valid", f"{v}.png"), 0) > 0
    H, W = valid.shape
    i = np.arange(vr.size) + 0.5
    uu, vv = np.meshgrid(i, i)
    rays = np.stack([(uu - vr.c) / vr.f, (vv - vr.c) / vr.f, np.ones_like(uu)], -1) @ vr.R_rv[v].T
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    nadir = rays[..., 1] > np.cos(np.deg2rad(a.nadir_deg))
    D = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.sub, "inst", v, "*.json")))}
    freq = np.zeros((H, W), np.float32)
    for d in D.values():
        m = np.zeros((H, W), bool)
        for b in d["boxes"]:
            x0, y0, x1, y1 = [int(round(t)) for t in b]
            m[max(0, y0):y1 + 1, max(0, x0):x1 + 1] = True
        freq += m
    freq /= max(1, len(D))
    zone = cv2.dilate((freq >= a.zone).astype(np.uint8), ker) > 0
    static = valid & ~nadir & ~zone
    od = os.path.join(a.root, "masks", v)
    os.makedirs(od, exist_ok=True)
    sp = os.path.join(a.root, "masks", f"_static_{v}.png")
    cv2.imwrite(sp, static.astype(np.uint8) * 255)
    cv2.imwrite(os.path.join(a.root, "masks", f"_freq_{v}.png"), (np.clip(freq, 0, 1) * 255).astype(np.uint8))
    n_own = 0
    for f in sorted(glob.glob(os.path.join(a.root, "images", v, "*.jpg"))):
        name = os.path.basename(f)
        out = os.path.join(od, name + ".png")
        if os.path.exists(out):
            os.remove(out)
        d = D.get(name)
        if d and d["boxes"]:
            m = np.zeros((H, W), np.uint8)
            for b, polys in zip(d["boxes"], d.get("polys", [[]] * len(d["boxes"]))):
                if polys:
                    cv2.fillPoly(m, [np.array(q, np.int32) for q in polys], 1)
                else:
                    x0, y0, x1, y1 = [int(round(t)) for t in b]
                    m[max(0, y0):y1 + 1, max(0, x0):x1 + 1] = 1
            keep = static & ~(cv2.dilate(m, ker) > 0)
            cv2.imwrite(out, keep.astype(np.uint8) * 255)
            n_own += 1
        else:
            os.link(sp, out)
    summary[v] = {"sub_frames": len(D), "zone_frac": round(float(zone.mean()), 4), "nadir_frac": round(float((nadir & valid).mean()), 4),
                  "keep_frac": round(float(static.mean()), 4), "own_masks": n_own}
    print(v, summary[v], flush=True)
json.dump(summary, open(os.path.join(a.root, "masks", "_summary.json"), "w"), indent=1)
