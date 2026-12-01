#!/usr/bin/env python3
"""Copy a COLMAP database without the verified geometry of the listed image pairs (e.g. vocab-tree retrieval pairs
that turned out to be aliased: look-alike wings or floors).
Usage: db_drop_pairs.py IN.db OUT.db PAIRS.txt   (PAIRS.txt: 'nameA nameB' per line)
"""
import shutil
import sqlite3
import sys

src, dst, pairs = sys.argv[1:4]
shutil.copyfile(src, dst)
db = sqlite3.connect(dst)
ids = dict(db.execute("SELECT name, image_id FROM images"))
M = 2147483647
pid = []
for line in open(pairs):
    a, b = line.split()[:2]
    i, j = sorted((ids[a], ids[b]))
    pid.append((i * M + j,))
before = db.execute("SELECT count(*) FROM two_view_geometries WHERE rows > 0").fetchone()[0]
db.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", pid)
db.executemany("DELETE FROM matches WHERE pair_id = ?", pid)
db.commit()
after = db.execute("SELECT count(*) FROM two_view_geometries WHERE rows > 0").fetchone()[0]
print(f"dropped {len(pid)} listed pairs; verified pairs {before} -> {after}")
