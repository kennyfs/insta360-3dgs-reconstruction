#!/usr/bin/env python3
"""Scale factor that brings a part model to a reference model's scale, from per-step camera displacements of the frames
both contain: s = median(|dC_ref| / |dC_part|) over consecutive kept frames (robust to stretches where one model is off).
With --speed V instead of a reference: s = V / median walking speed of the part.
Usage: scale_from_ref.py PART_MODEL [REF_MODEL] [--speed 0.85] [--ref_view L1C] [--fps 29.97] [--seg 082]
Prints JSON {"s": ..., "n": ...}. Multiply the part's gravity transform by s before export.
"""
import argparse
import json

import numpy as np
import pycolmap

ap = argparse.ArgumentParser()
ap.add_argument("part")
ap.add_argument("ref", nargs="?", default="")
ap.add_argument("--speed", type=float, default=0.0)
ap.add_argument("--ref_view", default="L1C")
ap.add_argument("--fps", type=float, default=29.97)
ap.add_argument("--seg", default="", help="only these segments (comma list)")
ap.add_argument("--min_step", type=float, default=0.05, help="ignore steps shorter than this in the reference (near-still)")
a = ap.parse_args()


def centres(path):
    r = pycolmap.Reconstruction(path)
    out = {}
    for im in r.images.values():
        v, n = im.name.split("/")
        if v == a.ref_view and (not a.seg or n[:3] in a.seg.split(",")):
            s, f = n.split(".")[0].split("_")
            out[(s, int(f))] = im.projection_center()
    return out


P = centres(a.part)
keys = sorted(P)
if a.speed:
    sp = [np.linalg.norm(P[k2] - P[k1]) / ((k2[1] - k1[1]) / a.fps) for k1, k2 in zip(keys, keys[1:]) if k1[0] == k2[0]]
    print(json.dumps({"s": a.speed / float(np.median(sp)), "n": len(sp), "median_speed": float(np.median(sp))}))
else:
    R = centres(a.ref)
    rat = []
    for k1, k2 in zip(keys, keys[1:]):
        if k1[0] != k2[0] or k1 not in R or k2 not in R:
            continue
        dr, dp = np.linalg.norm(R[k2] - R[k1]), np.linalg.norm(P[k2] - P[k1])
        if dr > a.min_step and dp > 1e-9:
            rat.append(dr / dp)
    rat = np.array(rat)
    print(json.dumps({"s": float(np.median(rat)), "n": int(len(rat)), "iqr": [float(x) for x in np.percentile(rat, [25, 75])]}))
