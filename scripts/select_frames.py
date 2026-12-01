#!/usr/bin/env python3
"""Select frames per segment from frame_stats JSON: time bins, sharpest frame per bin, sparse when stationary.
Usage: select_frames.py OUT_JSON SEG[:t0-t1] ... [--dt 0.33] [--dt_still 2.0]
Relative sharpness = min over lenses of sharp / rolling-median(sharp, +-1 s) -> robust to scene content.
Stationary = 1 s mean of low-res frame difference < --diff_thr and gyro < --gyro_thr (acc_std is unreliable: slow walking looks still).
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("segs", nargs="+")
ap.add_argument("--dt", type=float, default=0.33)
ap.add_argument("--dt_still", type=float, default=2.0)
ap.add_argument("--diff_thr", type=float, default=1.6)
ap.add_argument("--gyro_thr", type=float, default=10.0)
ap.add_argument("--min_rel", type=float, default=0.6)
a = ap.parse_args()
T = os.environ["T"]
res, summary = {}, {}
for spec in a.segs:
    seg, rng = (spec.split(":") + [None])[:2]
    st = json.load(open(os.path.join(T, "stats", f"{seg}.json")))
    fps = st["fps"]
    n = st["n"]
    t = np.arange(n) / fps
    sharp = np.array(st["sharp"])
    half = int(round(fps))
    med = np.zeros_like(sharp)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        med[i] = np.median(sharp[lo:hi], axis=0)
    rel = (sharp / np.maximum(med, 1e-6)).min(1)
    dif = np.convolve(np.array(st["imgdiff"]), np.ones(2 * half + 1) / (2 * half + 1), mode="same")
    still = (dif < a.diff_thr) & (np.array(st["gyro"]) < a.gyro_thr)
    t0, t1 = 0.0, t[-1]
    if rng:
        t0, t1 = [float(x) for x in rng.split("-")]
    sel, cur = [], t0
    while cur < t1:
        i0 = int(np.searchsorted(t, cur))
        # bin length depends on whether the bin start is stationary
        step = a.dt_still if still[min(i0, n - 1)] else a.dt
        i1 = int(np.searchsorted(t, min(cur + step, t1 + 1e-9)))
        if i1 > i0:
            cand = np.arange(i0, i1)
            best = cand[np.argmax(rel[cand])]
            if rel[best] >= a.min_rel or not sel:
                sel.append(int(best))
        cur += step
    res[seg] = sel
    summary[seg] = {"range": [t0, t1], "n_sel": len(sel), "still_frac": float(still[(t >= t0) & (t <= t1)].mean()),
                    "rel_sharp_sel_median": float(np.median(rel[sel])) if sel else None}
    print(seg, summary[seg])
json.dump(res, open(a.out, "w"))
json.dump(summary, open(a.out.replace(".json", "_summary.json"), "w"), indent=1)
