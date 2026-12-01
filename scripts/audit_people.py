#!/usr/bin/env python3
"""People-leak audit on rendered splat images: YOLO person boxes + CLIP real-person score.
Flags boxes with conf >= --conf and p_real >= --p_real, writes audit.json and a contact sheet of flagged crops
(GT standees/posters usually score low p_real; the photographer/visitors score high).
Usage: audit_people.py IMG_DIR OUT_DIR [--conf 0.35] [--p_real 0.3]
CPU-safe on ws machines: torch.set_num_threads is disabled; set OMP_NUM_THREADS instead.
"""
import argparse
import glob
import json
import os
import sys

import torch

if not torch.cuda.is_available():
    torch.set_num_threads = lambda n: None  # ws thread rule
import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(2)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from toyo.realperson import RealPersonClassifier, crop  # noqa: E402
from ultralytics import YOLO  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("imgs")
ap.add_argument("out")
ap.add_argument("--model", default=os.path.join(os.environ.get("T", "/content"), "models", "yolo11l-seg.pt"))
ap.add_argument("--conf", type=float, default=0.35)
ap.add_argument("--p_real", type=float, default=0.3)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(a.out, exist_ok=True)
model = YOLO(a.model)
clf = RealPersonClassifier()
files = sorted(glob.glob(os.path.join(a.imgs, "*.jpg")) + glob.glob(os.path.join(a.imgs, "*.png")))
res, flagged = [], []
for f in files:
    im = cv2.imread(f)
    r = model.predict(im, conf=a.conf, classes=[0], verbose=False, device=dev)[0]
    boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None and len(r.boxes) else np.zeros((0, 4))
    confs = r.boxes.conf.cpu().numpy() if len(boxes) else np.zeros(0)
    crops = [crop(im, b)[..., ::-1].copy() for b in boxes]
    pr = clf.p_real(crops) if crops else np.zeros(0)
    for b, c, p, cr in zip(boxes, confs, pr, crops):
        d = {"file": os.path.basename(f), "box": [round(float(v), 1) for v in b], "conf": round(float(c), 3), "p_real": round(float(p), 3)}
        res.append(d)
        if p >= a.p_real:
            flagged.append((d, cv2.resize(cr[..., ::-1], (160, 240))))
json.dump({"n_images": len(files), "detections": res, "flagged": [d for d, _ in flagged]}, open(os.path.join(a.out, "audit.json"), "w"), indent=1)
if flagged:
    tiles = []
    for d, t in flagged[:60]:
        t = t.copy(); cv2.putText(t, f"{d['p_real']:.2f}", (4, 18), 0, 0.6, (0, 255, 255), 2)
        cv2.putText(t, d["file"][-14:-4], (4, 234), 0, 0.45, (0, 255, 255), 1); tiles.append(t)
    while len(tiles) % 10:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)])
    cv2.imwrite(os.path.join(a.out, "flagged.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
print(f"images {len(files)}, person boxes {len(res)}, flagged real {len(flagged)}")
