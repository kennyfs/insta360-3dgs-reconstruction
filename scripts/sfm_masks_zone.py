#!/usr/bin/env python3
"""SfM masks without a detection pass: valid area minus the nadir cone (stick, hand) minus the photographer's static zone.
Usage: sfm_masks_zone.py ROOT ZONE_DIR [--views L1C,...] [--zone 0.2] [--nadir_deg 30] [--dilate 15]
ZONE_DIR holds _zone_<VIEW>.png (per-pixel frequency of person boxes x 255, written by person_masks2.py compose on an
earlier capture with the same rig and photographer). Passers-by are left in: RANSAC copes, and the photographer, who is
static relative to the rig, is what would bias SfM. Writes ROOT/masks/<VIEW>/<image>.png as hard links to one mask per view.
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

cv2.setNumThreads(2)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from toyo.views import ViewRig  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("zone_dir")
ap.add_argument("--views", default="L1C,L1L,L1R,L1U,L1D,L0L,L0R,L0U,L0C,L0D")
ap.add_argument("--zone", type=float, default=0.2)
ap.add_argument("--nadir_deg", type=float, default=30.0)
ap.add_argument("--dilate", type=int, default=15)
a = ap.parse_args()
vr = ViewRig()
ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.dilate + 1, 2 * a.dilate + 1))
for v in a.views.split(","):
    valid = cv2.imread(os.path.join(a.root, "valid", f"{v}.png"), 0) > 0
    i = np.arange(vr.size) + 0.5
    uu, vv = np.meshgrid(i, i)
    rays = np.stack([(uu - vr.c) / vr.f, (vv - vr.c) / vr.f, np.ones_like(uu)], -1) @ vr.R_rv[v].T
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    nadir = rays[..., 1] > np.cos(np.deg2rad(a.nadir_deg))
    zf = cv2.imread(os.path.join(a.zone_dir, f"_zone_{v}.png"), 0)
    zone = cv2.dilate((zf >= a.zone * 255).astype(np.uint8), ker) > 0 if zf is not None else np.zeros_like(valid)
    keep = valid & ~nadir & ~zone
    out = os.path.join(a.root, "masks", v)
    os.makedirs(out, exist_ok=True)
    proto = os.path.join(a.root, "masks", f"_proto_{v}.png")
    cv2.imwrite(proto, keep.astype(np.uint8) * 255)
    n = 0
    for f in sorted(glob.glob(os.path.join(a.root, "images", v, "*.jpg"))):
        dst = os.path.join(out, os.path.basename(f) + ".png")
        if not os.path.exists(dst):
            os.link(proto, dst)
        n += 1
    print(f"{v}: {n} images, keep {keep.mean():.3f} (zone {zone.mean():.3f}, nadir {nadir.mean():.3f})", flush=True)
