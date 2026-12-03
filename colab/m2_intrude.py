#!/usr/bin/env python3
"""Intrusion benchmark: in each part's holdout views, how much of the merged picture other parts' Gaussians draw.

Every merged Gaussian is traced to its part by position (nearest source Gaussian within 1 mm, so it works for carve and
opacity-only merges, and for v1's merge_scenes output). The library (m0c08) stands apart from every other part, so a
good merge draws its interior almost entirely from its own Gaussians: its "other" share should be close to 0. Parts that
share space (corridors, stairs) legitimately show some share.
Usage: m2_intrude.py CONFIG.json NAME=MERGED.ply [NAME=MERGED.ply ...] [--parts m0c08,...]  -> table on stdout
"""
import argparse, json, os, sys
import numpy as np, torch
from PIL import Image
from scipy.spatial import cKDTree
from gsplat import rasterization
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, transform_gaussians, transform_w2c  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("models", nargs="+")
ap.add_argument("--parts", default=""); ap.add_argument("--every", type=int, default=4); ap.add_argument("--res", type=int, default=720)
a = ap.parse_args(); dev = "cuda"
P = json.load(open(a.config))["parts"]; names = [p["name"] for p in P]
use = [k for k, n in enumerate(names) if not a.parts or n in a.parts.split(",")]
src = [transform_gaussians(read_ply(p["ply"])[2], p["sim3"])[:, 0:3] for p in P]
tree = cKDTree(np.concatenate(src)); src_pid = np.concatenate([np.full(len(s), k) for k, s in enumerate(src)]); del src
t = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
res = {}
for spec in a.models:
    name, path = spec.split("=", 1); A = read_ply(path)[2]
    d, i = tree.query(A[:, 0:3], workers=8); pid = np.where(d < 1e-3, src_pid[i], -1)
    G = {"means": t(A[:, 0:3]), "quats": t(A[:, 55:59]), "scales": torch.exp(t(A[:, 52:55])), "opac": torch.sigmoid(t(A[:, 51]))}
    PID = torch.tensor(pid, device=dev); res[name] = {"untraced": round(float((pid < 0).mean()), 4)}
    for k in use:
        p = P[k]; col = torch.stack([(PID != k).float(), torch.ones_like(PID, dtype=torch.float32), torch.zeros_like(PID, dtype=torch.float32)], 1)
        fr = [f for f in json.load(open(os.path.join(p["data"], "scene.json")))["frames"] if f.get("holdout")][::a.every]
        sh = []
        for f in fr:
            W = transform_w2c(f["w2c"], p["sim3"]); s = a.res / f["w"]; fx, fy, cx, cy = (v * s for v in f["K"])
            Km = t([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])[None]
            with torch.no_grad():
                im, _, _ = rasterization(G["means"], G["quats"], G["scales"], G["opac"], col, t(W)[None], Km, a.res, a.res)
            sh.append(float(im[0, ..., 0].sum() / im[0, ..., 1].sum().clamp(min=1e-6)))  # other parts' share of drawn weight
        res[name][names[k]] = round(float(np.mean(sh)), 4)
    print(name, json.dumps(res[name]), flush=True)
    del G, PID; torch.cuda.empty_cache()
json.dump(res, open("/content/intrude_last.json", "w"), indent=1)
