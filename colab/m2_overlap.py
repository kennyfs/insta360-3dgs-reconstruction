#!/usr/bin/env python3
"""Where do two parts' captures overlap? Camera centres of every pair of parts in the merged frame (CPU, scene.json only).

A part's placement in the merged frame is only constrained where its cameras come close to another part's: there both
saw the same surfaces, so an offset can be measured. For each pair (A, B): B cameras within --near metres of some A
camera, grouped into sites (clusters along the path), with each site's centre in building axes (u along the main
corridor, v across, z up) and size. Writes overlap.json and a top view (all cameras grey, overlap sites coloured).
Usage: m2_overlap.py CONFIG.json OUT_DIR [--near 1.5 --angle 24 --every 4]
"""
import argparse, itertools, json, os, sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import transform_w2c  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("out")
ap.add_argument("--near", type=float, default=1.5); ap.add_argument("--angle", type=float, default=24.0)
ap.add_argument("--every", type=int, default=4, help="use every n-th frame of the centre view")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
th = np.radians(a.angle); R2 = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
P = json.load(open(a.config))["parts"]; C = {}
for p in P:
    fr = [f for f in json.load(open(os.path.join(p["data"], "scene.json")))["frames"] if f["view"] == "L1C"][::a.every]
    X = np.array([(lambda W: -W[:3, :3].T @ W[:3, 3])(transform_w2c(f["w2c"], p["sim3"])) for f in fr])
    C[p["name"]] = (np.c_[X[:, :2] @ R2.T, X[:, 2]], [f["frame_key"] for f in fr])
res = {}; fig, ax = plt.subplots(figsize=(26, 16)); cm = plt.get_cmap("tab10")
for n, (U, _) in C.items(): ax.scatter(U[:, 0], U[:, 1], s=0.3, color="0.75")
for i, (na, nb) in enumerate(itertools.combinations(C, 2)):
    (UA, _), (UB, kb) = C[na], C[nb]
    d, _ = cKDTree(UA).query(UB); m = d < a.near
    if not m.any(): continue
    Q = UB[m]; pr = cKDTree(Q).query_pairs(3.0, output_type="ndarray")  # sites: chains of close cameras
    g = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(Q), len(Q)))
    nc, lab = connected_components(g, directed=False); sites = []
    for c in range(nc):
        S = Q[lab == c]
        if len(S) < 3: continue
        sites.append({"n": int(len(S)), "centre_uvz": S.mean(0).round(2).tolist(), "u_range": [round(float(S[:, 0].min()), 1), round(float(S[:, 0].max()), 1)],
                      "z": round(float(np.median(S[:, 2])), 2)})
    sites.sort(key=lambda s: -s["n"]); res[f"{na}~{nb}"] = sites
    print(f"{na} ~ {nb}: {int(m.sum())} close {nb} cameras, sites:", [(s['n'], s['centre_uvz']) for s in sites], flush=True)
    ax.scatter(Q[:, 0], Q[:, 1], s=4, color=cm(i % 10), label=f"{na}~{nb}")
    for s in sites: ax.annotate(f"{na}~{nb} ({s['n']})", s["centre_uvz"][:2], fontsize=8)
ax.set_aspect("equal"); ax.grid(True, lw=0.3); ax.legend(markerscale=5); ax.set_xlabel("u (m)"); ax.set_ylabel("v (m)")
fig.tight_layout(); fig.savefig(os.path.join(a.out, "overlap.png"), dpi=60)
json.dump(res, open(os.path.join(a.out, "overlap.json"), "w"), indent=1)
