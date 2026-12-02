#!/usr/bin/env python3
"""Drop frames (all views) in given frame-number ranges from a training scene, in place (scene.json.bak keeps the original).
Used for moments when the scene itself changes, e.g. a door open while the photographer walks through it: dropping those
seconds leaves only the closed state, so the trainer does not blend two door states into a ghost.
Usage: drop_frames.py SCENE_DIR SEG:FROM-TO [SEG:FROM-TO ...]   (inclusive frame numbers)
"""
import json, os, shutil, sys

sc_dir, rules = sys.argv[1], [r.split(":") for r in sys.argv[2:]]
rules = [(s, *map(int, r.split("-"))) for s, r in rules]
p = os.path.join(sc_dir, "scene.json")
if os.path.islink(p):  # never edit a shared file through a link
    real = os.path.realpath(p); os.unlink(p); shutil.copy(real, p)
if not os.path.exists(p + ".bak"):
    shutil.copy(p, p + ".bak")
sc = json.load(open(p + ".bak"))
drop = lambda k: any(k[:3] == s and lo <= int(k[4:]) <= hi for s, lo, hi in rules)
keep = [f for f in sc["frames"] if not drop(f["frame_key"])]
gone = {f["frame_key"] for f in sc["frames"] if drop(f["frame_key"])}
print(f"{sc_dir}: dropped {len(gone)} frames ({len(sc['frames']) - len(keep)} views, "
      f"{sum(1 for f in sc['frames'] if drop(f['frame_key']) and f['holdout'])} holdout views); {len(keep)} views left")
sc["frames"] = keep
sc.setdefault("dropped", []).extend(f"{s}:{lo}-{hi}" for s, lo, hi in rules)
json.dump(sc, open(p, "w"))
