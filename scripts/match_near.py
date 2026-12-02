#!/usr/bin/env python3
"""Match frames of two segments that are near each other in space (positions from a rough model, e.g. a global
model whose join is unreliable), all view pairs, into DB. Use it to link segments the vocab tree did not connect.
Usage: match_near.py DB ROUGH_MODEL SEG_A SEG_B [--k 3] [--max_d 0 (rough-model units; 0 = 2x median nearest)]
       [--max_pairs 400] [--views ...] [--threads 40]
"""
import argparse, sqlite3
import numpy as np, pycolmap
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser()
ap.add_argument("db"); ap.add_argument("model"); ap.add_argument("a"); ap.add_argument("b")
ap.add_argument("--k", type=int, default=3); ap.add_argument("--max_d", type=float, default=0)
ap.add_argument("--max_pairs", type=int, default=400); ap.add_argument("--threads", type=int, default=40)
ap.add_argument("--views", default="L1C,L1L,L1R,L1U,L1D,L0L,L0R,L0U")
a = ap.parse_args()
r = pycolmap.Reconstruction(a.model); C = {}
for im in r.images.values():
    k = im.name.split("/")[1][:-4]; C.setdefault(k, im.projection_center())
ka = sorted(k for k in C if k.startswith(a.a)); kb = sorted(k for k in C if k.startswith(a.b))
A = np.array([C[k] for k in ka]); B = np.array([C[k] for k in kb])
d, j = cKDTree(A).query(B, k=a.k)
md = a.max_d or 2 * np.median(d[:, 0])
cand = sorted({(float(dd), ka[jj], kb[i]) for i in range(len(kb)) for dd, jj in zip(d[i], j[i]) if dd <= md})[: a.max_pairs]
print("frame pairs", len(cand), "max_d", round(float(md), 3), "nearest d min/med", round(float(d[:, 0].min()), 3), round(float(np.median(d[:, 0])), 3), flush=True)
V = a.views.split(",")
pf = a.db + f".near_{a.a}_{a.b}.txt"
open(pf, "w").write("".join(f"{v1}/{x}.jpg {v2}/{y}.jpg\n" for _, x, y in cand for v1 in V for v2 in V))
mo = pycolmap.FeatureMatchingOptions(); mo.num_threads = a.threads // 2; mo.use_gpu = False
ip = pycolmap.ImportedPairingOptions(); ip.match_list_path = pf
vo = pycolmap.TwoViewGeometryOptions(); vo.filter_stationary_matches = True
pycolmap.match_image_pairs(a.db, matching_options=mo, pairing_options=ip, verification_options=vo, device=pycolmap.Device.cpu)
db = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True); names = dict(db.execute("SELECT image_id, name FROM images")); M = 2147483647
n = tot = 0
for pid, rows in db.execute("SELECT pair_id, rows FROM two_view_geometries WHERE rows >= 15"):
    i, jx = divmod(pid, M)
    if {names[i].split("/")[1][:3], names[jx].split("/")[1][:3]} == {a.a, a.b}: n += 1; tot += rows
print(f"verified {a.a}-{a.b} pairs {n}, inliers {tot}")
