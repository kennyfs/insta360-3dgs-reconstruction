#!/usr/bin/env python3
"""Copy a COLMAP database without within-segment pairs that are far apart in time inside given frame ranges
(look-alike places visited at different times: e.g. the two flights of a stairwell, 1F->2F and 2F->3F).
Usage: db_drop_far.py IN.db OUT.db SEG:FROM-TO[,...] [--max_gap 300]   (frame numbers; gap in frames)
"""
import argparse
import shutil
import sqlite3

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("ranges")
ap.add_argument("--max_gap", type=int, default=300)
a = ap.parse_args()
R = [(r.split(":")[0], *map(int, r.split(":")[1].split("-"))) for r in a.ranges.split(",")]
shutil.copyfile(a.src, a.dst)
db = sqlite3.connect(a.dst)
names = dict(db.execute("SELECT image_id, name FROM images"))
M = 2147483647
drop = []
for (pid,) in db.execute("SELECT pair_id FROM two_view_geometries"):
    i, j = divmod(pid, M)
    na, nb = names[i].split("/")[1], names[j].split("/")[1]
    sa, fa, sb, fb = na[:3], int(na[4:10]), nb[:3], int(nb[4:10])
    if sa != sb or abs(fa - fb) <= a.max_gap:
        continue
    if any(sa == s and lo <= fa <= hi and lo <= fb <= hi for s, lo, hi in R):
        drop.append((pid,))
db.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", drop)
db.commit()
print(f"dropped {len(drop)} far pairs inside {a.ranges}")
