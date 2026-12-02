#!/usr/bin/env python3
"""Add frames so the capture is spatially even: positions of every video frame are interpolated from the registered
kept frames (scene.json, L1C), and progress u = path length + k * heading change is cut into bins of length D;
each bin without a kept frame gets its sharpest frame (relative sharpness >= --min_rel).
D = median kept-frame step of the segment / --densify (scale-free, so it also works on scenes with a rough scale);
k = D / --deg (one bin per --deg degrees of turning).
Only between registered frames less than --max_gap s apart (interpolation is unreliable over long gaps).
Usage: select_dense.py SCENE_JSON FRAMES_JSON OUT_JSON [--densify 2.6] [--deg 8] [--min_rel 0.6]
OUT_JSON: {seg: [new frame indices]} (the old ones are not repeated)
"""
import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("scene"); ap.add_argument("frames"); ap.add_argument("out")
ap.add_argument("--densify", type=float, default=2.6); ap.add_argument("--deg", type=float, default=8.0)
ap.add_argument("--min_rel", type=float, default=0.6); ap.add_argument("--max_gap", type=float, default=2.0)
a = ap.parse_args()
T = os.environ["T"]
old = json.load(open(a.frames))
fr = [f for f in json.load(open(a.scene))["frames"] if f["view"] == "L1C"]
by = {}
for f in fr:
    seg, idx = f["frame_key"].split("_"); W = np.array(f["w2c"]); R = W[:3, :3]
    by.setdefault(seg, []).append((int(idx), -R.T @ W[:3, 3], R[2]))
out = {}; tot_old = tot_new = 0
for seg, L in sorted(by.items()):
    L.sort(key=lambda x: x[0]); I = np.array([x[0] for x in L]); C = np.array([x[1] for x in L]); F = np.array([x[2] for x in L])
    st = json.load(open(os.path.join(T, "stats", f"{seg}.json"))); fps = st["fps"]; n = st["n"]
    sharp = np.array(st["sharp"]); half = int(round(fps))
    med = np.array([np.median(sharp[max(0, i - half): i + half + 1], axis=0) for i in range(n)])
    rel = (sharp / np.maximum(med, 1e-6)).min(1)
    steps = np.linalg.norm(np.diff(C, axis=0), axis=1); D = np.median(steps) / a.densify; k = D / a.deg
    up = np.array([0, 0, 1.0])
    head = np.degrees(np.arctan2(F[:, 1], F[:, 0])); head = np.degrees(np.unwrap(np.radians(head)))
    # progress at the kept frames, then linear in frame index between them
    u_k = np.concatenate([[0], np.cumsum(steps + k * np.abs(np.diff(head)))])
    ok_gap = np.diff(I) / fps <= a.max_gap
    idx = np.arange(I[0], I[-1] + 1); u = np.interp(idx, I, u_k)
    seg_of = np.searchsorted(I, idx, side="right") - 1; seg_of = np.clip(seg_of, 0, len(I) - 2)
    valid = ok_gap[seg_of] | np.isin(idx, I)
    b = np.floor(u / D).astype(int); have = set(b[np.isin(idx, I)])
    oldset = set(old.get(seg, [])) | set(I.tolist())
    new = []
    for bb in np.unique(b):
        if bb in have: continue
        c = idx[(b == bb) & valid]; c = c[[x not in oldset for x in c]]
        if len(c) == 0: continue
        best = c[np.argmax(rel[c])]
        if rel[best] >= a.min_rel: new.append(int(best))
    out[seg] = sorted(new); tot_old += len(I); tot_new += len(new)
    print(seg, "kept", len(I), "new", len(new), "bin", round(D, 3), "scene units", flush=True)
json.dump(out, open(a.out, "w")); print("total kept", tot_old, "new", tot_new)
