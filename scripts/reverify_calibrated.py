#!/usr/bin/env python3
"""Re-run geometric verification with known intrinsics. Our databases had prior_focal_length = 0 on every camera, so
COLMAP verified every pair with a fundamental matrix (config 3 UNCALIBRATED / 6 PLANAR_OR_PANORAMIC) instead of the
essential matrix. F is degenerate on planar scenes (close walls in stairwells and small rooms), which is where the global
mapper failed. This copies the database, marks the focal length as known, drops all two-view geometries and verifies
the stored raw matches again.
Usage: reverify_calibrated.py IN.db OUT.db [--threads 40]
"""
import argparse
import shutil
import sqlite3
import time

import pycolmap

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--threads", type=int, default=40)
a = ap.parse_args()
t = time.time()
shutil.copyfile(a.src, a.dst)
db = sqlite3.connect(a.dst)
db.execute("UPDATE cameras SET prior_focal_length = 1")
db.execute("DELETE FROM two_view_geometries")
db.commit()
db.execute("VACUUM") if False else None
db.close()
print(f"copied and reset in {time.time() - t:.0f}s", flush=True)
vo = pycolmap.GeometricVerifierOptions()
vo.num_threads = a.threads
tv = pycolmap.TwoViewGeometryOptions()
tv.filter_stationary_matches = True
t = time.time()
pycolmap.geometric_verification(a.dst, verifier_options=vo, two_view_geometry_options=tv)
print(f"verified in {time.time() - t:.0f}s", flush=True)
db = sqlite3.connect(f"file:{a.dst}?mode=ro", uri=True)
print("configs", dict(db.execute("SELECT config, count(*) FROM two_view_geometries WHERE rows >= 15 GROUP BY config").fetchall()))
