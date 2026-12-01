#!/usr/bin/env python3
"""Match the end of one segment to the start of the next (the photographer walked on between two recordings, so these
frames see the same place). Writes all view pairs between the last N kept frames of A and the first N of B and runs
matching + verification on them in the given database.
Usage: match_bridge.py DB ROOT SEG_A SEG_B [--n 25] [--views L1C,...] [--threads 40]
"""
import argparse
import json
import os

import pycolmap

ap = argparse.ArgumentParser()
ap.add_argument("db")
ap.add_argument("root")
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--n", type=int, default=25)
ap.add_argument("--views", default="L1C,L1L,L1R,L1U,L1D,L0L,L0R,L0U")
ap.add_argument("--threads", type=int, default=40)
a = ap.parse_args()
fr = json.load(open(os.path.join(a.root, "frames.json")))
fa, fb = fr[a.a][-a.n:], fr[a.b][: a.n]
V = a.views.split(",")
pairs = [(f"{v1}/{a.a}_{x:06d}.jpg", f"{v2}/{a.b}_{y:06d}.jpg") for x in fa for y in fb for v1 in V for v2 in V]
pf = a.db + f".bridge_{a.a}_{a.b}.txt"
open(pf, "w").write("".join(f"{p} {q}\n" for p, q in pairs))
print(len(pairs), "pairs", flush=True)
mo = pycolmap.FeatureMatchingOptions(); mo.num_threads = a.threads // 2; mo.use_gpu = False
ip = pycolmap.ImportedPairingOptions(); ip.match_list_path = pf
vo = pycolmap.TwoViewGeometryOptions(); vo.filter_stationary_matches = True
pycolmap.match_image_pairs(a.db, matching_options=mo, pairing_options=ip, verification_options=vo, device=pycolmap.Device.cpu)
import sqlite3
db = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
names = dict(db.execute("SELECT image_id, name FROM images")); M = 2147483647; n = 0; tot = 0
for pid, rows in db.execute("SELECT pair_id, rows FROM two_view_geometries WHERE rows >= 15"):
    i, j = divmod(pid, M); s1, s2 = names[i].split("/")[1][:3], names[j].split("/")[1][:3]
    if {s1, s2} == {a.a, a.b}:
        n += 1; tot += rows
print(f"verified bridge pairs {n}, inliers {tot}")
