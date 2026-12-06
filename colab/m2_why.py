#!/usr/bin/env python3
"""Why the carve drops a part's Gaussians: for part PART, the "through" drops by passer part, with their visual weight,
and a PLY of the part after the drops (merged frame) for m2_cmp.  Usage: m2_why.py CONFIG.json STATS_DIR PART OUT.ply"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, write_ply, transform_gaussians  # noqa: E402
cfg = json.load(open(sys.argv[1])); P = cfg["parts"]; K = len(P); names = [p["name"] for p in P]; j = names.index(sys.argv[3])
S = torch.load(os.path.join(sys.argv[2], "stats.pt")); n_k = S["n_k"]; off = np.cumsum([0] + n_k); sl = slice(off[j], off[j + 1])
vis, pas, agr, dpas, dvis = (S[x].numpy()[sl] for x in ("vis", "pass", "agree", "d_pass", "d_vis"))
own_d = dvis[:, j]
hd, _, A = read_ply(P[j]["ply"]); A = transform_gaussians(A, P[j]["sim3"])
w = 1 / (1 + np.exp(-A[:, 51])) * np.sort(np.exp(A[:, 52:55]), 1)[:, 1:].prod(1)
thr = np.zeros_like(pas, dtype=bool)
for k in range(K):
    if k == j: continue
    thr[:, k] = (pas[:, k] >= 2) & (pas[:, k] >= 0.5 * (pas[:, k] + agr[:, k])) & (dpas[:, k] < own_d)
    m = thr[:, k]
    print(f"{names[j]} through by {names[k]}: {m.sum()} Gaussians, weight share {w[m].sum() / w.sum():.3f}, "
          f"own agree>=2 among them {(agr[m, j] >= 2).mean() if m.any() else 0:.2f}, median own_d {np.median(own_d[m]) if m.any() else 0:.1f} "
          f"median pass dist {np.median(dpas[m, k]) if m.any() else 0:.1f}")
drop = thr.any(1); print("total", drop.sum())
write_ply(sys.argv[4], hd, A[~drop])
