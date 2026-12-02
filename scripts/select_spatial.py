#!/usr/bin/env python3
"""Spatially even extra frames (joint version of the Toyosato and Kaigake selectors).
Every video frame is placed on the capture path by interpolating the registered frames (scene.json, ref view):
progress u = path length + (D / --deg) * full 3-D rotation angle, accumulated between consecutive registered frames.
u is cut into bins of length D; each bin without a registered frame gets the sharpest frame (relative sharpness,
as select_frames.py) from the middle half of the bin, so spacing stays even and there is still a choice of frames.
D: --d metres when the scene scale is trusted; otherwise --densify N gives D = median registered step / N per segment.
Gaps longer than --max_gap s between registered frames are skipped (interpolation is unreliable there).
Usage: select_spatial.py SCENE_JSON FRAMES_JSON OUT_JSON (--d 0.1 | --densify 2.6) [--deg 8] [--ref L1C] [--segs 084,085]
STATS: $T/stats/SEG.json. OUT_JSON: {seg: [new frame numbers]} (only the new ones).
"""
import argparse, json, os
import numpy as np
from scipy.spatial.transform import Rotation as Rot

ap = argparse.ArgumentParser()
ap.add_argument("scene"); ap.add_argument("frames"); ap.add_argument("out")
ap.add_argument("--d", type=float, default=0.0); ap.add_argument("--densify", type=float, default=0.0)
ap.add_argument("--deg", type=float, default=8.0); ap.add_argument("--ref", default="L1C"); ap.add_argument("--segs", default="")
ap.add_argument("--min_rel", type=float, default=0.6); ap.add_argument("--max_gap", type=float, default=2.0)
a = ap.parse_args(); assert (a.d > 0) != (a.densify > 0), "give --d or --densify"
old = json.load(open(a.frames)) if os.path.exists(a.frames) else {}
by = {}
for f in json.load(open(a.scene))["frames"]:
    if f["view"] != a.ref: continue
    seg, num = f["frame_key"].split("_")
    if a.segs and seg not in a.segs.split(","): continue
    W = np.array(f["w2c"]); by.setdefault(seg, []).append((int(num), W[:3, :3], -W[:3, :3].T @ W[:3, 3]))
out = {}
for seg, L in sorted(by.items()):
    L.sort(key=lambda x: x[0]); I = np.array([x[0] for x in L]); C = np.array([x[2] for x in L])
    st = json.load(open(os.path.join(os.environ["T"], "stats", f"{seg}.json"))); fps = st["fps"]; n = st["n"]
    sharp = np.array(st["sharp"]); half = int(round(fps))
    med = np.array([np.median(sharp[max(0, i - half): i + half + 1], axis=0) for i in range(n)])
    rel = (sharp / np.maximum(med, 1e-6)).min(1)
    dist = np.linalg.norm(np.diff(C, axis=0), axis=1)
    ang = np.array([np.degrees((Rot.from_matrix(L[i + 1][1]) * Rot.from_matrix(L[i][1]).inv()).magnitude()) for i in range(len(L) - 1)])
    D = a.d if a.d > 0 else np.median(dist) / a.densify
    uk = np.concatenate([[0], np.cumsum(dist + D / a.deg * ang)])
    idx = np.arange(I[0], I[-1] + 1); u = np.interp(idx, I, uk)
    gap = np.searchsorted(I, idx, side="right") - 1; gap = np.clip(gap, 0, len(I) - 2)
    ok = (np.diff(I)[gap] / fps <= a.max_gap) & ~np.isin(idx, list(set(old.get(seg, [])) | set(I.tolist())))
    b = np.floor(u / D).astype(int); have = set(b[np.isin(idx, I)].tolist())
    frac = u / D - b; mid = (frac > 0.25) & (frac < 0.75)
    new = []
    for bb in np.unique(b):
        if bb in have: continue
        c = idx[(b == bb) & ok & mid]
        if len(c) == 0: c = idx[(b == bb) & ok]
        if len(c) == 0: continue
        best = int(c[np.argmax(rel[c])])
        if rel[best] >= a.min_rel: new.append(best)
    out[seg] = new
    print(seg, "registered", len(I), "new", len(new), "D", round(float(D), 3), flush=True)
json.dump(out, open(a.out, "w")); print("new total", sum(map(len, out.values())))
