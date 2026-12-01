#!/usr/bin/env python3
"""Review sheets of person detections OUTSIDE the photographer zone, to build the verified-event allowlist for
person_masks2.py --allow. Zone = same rule as compose (box frequency >= --zone_test, instance inside if mean >= 0.3).
Usage: review_people.py ROOT OUT_DIR [--views ...] [--sort p_l14v3] [--min_conf 0.2] [--min_p 0] [--per_sheet 64]
Writes OUT_DIR/sheet_NN.jpg (tiles: crop with context; label = id, view, time, conf, score) and OUT_DIR/index.json.
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("out")
ap.add_argument("--views", default="L0C,L0L,L0R,L0U,L0D,L1C,L1L,L1R,L1U,L1D")
ap.add_argument("--sort", default="p_l14v3")
ap.add_argument("--min_conf", type=float, default=0.2)
ap.add_argument("--min_p", type=float, default=0.0)
ap.add_argument("--zone_test", type=float, default=0.3)
ap.add_argument("--per_sheet", type=int, default=64)
ap.add_argument("--fps", type=float, default=24.0)
ap.add_argument("--chrono", action="store_true", help="order by view and time instead of score")
ap.add_argument("--tracks", action="store_true", help="link detections into tracks (same view, gap <= --gap frames, "
                "centre within --link_px) and show one tile per track (its best-scoring detection)")
ap.add_argument("--gap", type=int, default=30)
ap.add_argument("--link_px", type=float, default=200)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rows = []
for v in a.views.split(","):
    js = sorted(glob.glob(os.path.join(a.root, "inst", v, "*.json")))
    D = {f: json.load(open(f)) for f in js}
    if not D:
        continue
    H = W = 1440
    freq = np.zeros((H, W), np.float32)
    for d in D.values():
        m = np.zeros((H, W), bool)
        for b in d["boxes"]:
            x0, y0, x1, y1 = [int(round(t)) for t in b]
            m[max(0, y0):y1 + 1, max(0, x0):x1 + 1] = True
        freq += m
    zone = freq / len(D) >= a.zone_test
    for f, d in D.items():
        for i, b in enumerate(d["boxes"]):
            x0, y0, x1, y1 = [int(round(t)) for t in b]
            bz = zone[max(0, y0):y1 + 1, max(0, x0):x1 + 1]
            if bz.size > 0 and bz.mean() >= 0.3:
                continue
            c = d["conf"][i]
            p = d.get(a.sort, d.get("p_real"))[i]
            if c < a.min_conf or p < a.min_p:
                continue
            fr = int(os.path.basename(f).split("_")[1].split(".")[0])
            rows.append({"view": v, "frame": fr, "t": round(fr / a.fps, 2), "conf": round(c, 3), "p": round(p, 3),
                         "box": [round(t) for t in b], "img": os.path.basename(f)[:-5]})
if a.tracks:
    rows.sort(key=lambda r: (r["view"], r["frame"]))
    tracks = []
    for r in rows:
        cx, cy = (r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2
        best = None
        for tr in tracks[::-1]:
            if tr["view"] != r["view"] or r["frame"] - tr["f1"] > a.gap:
                continue
            lx, ly = tr["last_c"]
            if np.hypot(cx - lx, cy - ly) <= a.link_px:
                best = tr
                break
        if best is None:
            best = {"view": r["view"], "f0": r["frame"], "f1": r["frame"], "n": 0, "rep": r, "last_c": (cx, cy),
                    "u": list(r["box"])}
            tracks.append(best)
        best["f1"], best["n"], best["last_c"] = r["frame"], best["n"] + 1, (cx, cy)
        best["u"] = [min(best["u"][0], r["box"][0]), min(best["u"][1], r["box"][1]),
                     max(best["u"][2], r["box"][2]), max(best["u"][3], r["box"][3])]
        if r["p"] * r["conf"] > best["rep"]["p"] * best["rep"]["conf"]:
            best["rep"] = r
    reps = []
    for tr in tracks:
        r = dict(tr["rep"])
        r.update({"track_f0": tr["f0"], "track_f1": tr["f1"], "track_n": tr["n"], "track_box": tr["u"]})
        reps.append(r)
    rows = reps
    print(f"{len(rows)} tracks")
rows.sort(key=(lambda r: (r["view"], r["frame"])) if a.chrono else (lambda r: -r["p"]))
for k, r in enumerate(rows):
    r["id"] = k
json.dump(rows, open(os.path.join(a.out, "index.json"), "w"))
print(f"{len(rows)} non-zone instances (conf >= {a.min_conf}, {a.sort} >= {a.min_p})")
TS = 220
for s in range(0, len(rows), a.per_sheet):
    tiles = []
    for r in rows[s:s + a.per_sheet]:
        im = cv2.imread(os.path.join(a.root, "images", r["view"], r["img"]))
        x0, y0, x1, y1 = r["box"]
        w, h = x1 - x0, y1 - y0
        m = int(0.4 * max(w, h)) + 20
        X0, Y0, X1, Y1 = max(0, x0 - m), max(0, y0 - m), min(im.shape[1], x1 + m), min(im.shape[0], y1 + m)
        cr = im[Y0:Y1, X0:X1].copy()
        cv2.rectangle(cr, (x0 - X0, y0 - Y0), (x1 - X0, y1 - Y0), (0, 0, 255), 2)
        sc = TS / max(cr.shape[:2])
        cr = cv2.resize(cr, (max(1, int(cr.shape[1] * sc)), max(1, int(cr.shape[0] * sc))))
        t = np.zeros((TS + 34, TS, 3), np.uint8)
        t[:cr.shape[0], :cr.shape[1]] = cr
        cv2.putText(t, f"#{r['id']} {r['view']} {r['t']:.1f}s", (2, TS + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        extra = f" n{r['track_n']} {r['track_f0'] / a.fps:.0f}-{r['track_f1'] / a.fps:.0f}s" if "track_n" in r else ""
        cv2.putText(t, f"c{r['conf']:.2f} p{r['p']:.2f}{extra}", (2, TS + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        tiles.append(t)
    while len(tiles) % 8:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
    cv2.imwrite(os.path.join(a.out, f"sheet_{s // a.per_sheet:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 82])
print("sheets:", (len(rows) + a.per_sheet - 1) // a.per_sheet)
