#!/usr/bin/env python3
"""Training masks for the pinhole views of stitched panoramas (pano_views.py output): every person instance is the
photographer (the user confirmed nobody else is in them), so all of them are masked, dilated, fail-closed (low
confidence). Writes OUT/masks_train/<view>/<image>.png (255 = keep, 0 = ignore) and a contact sheet for review.
CPU workstations: torch.set_num_threads is neutralised; set OMP_NUM_THREADS.
Usage: pano_person_masks.py PANO_ROOT YOLO_SEG.pt [--conf 0.1] [--dilate 61] [--fixed "P8:0,0.75,1,1"] [--sheet review.jpg]
"""
import argparse, os
import torch
torch.set_num_threads = lambda n: None  # ws thread rule (ultralytics calls it)
import cv2
import numpy as np
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("model")
ap.add_argument("--conf", type=float, default=0.1); ap.add_argument("--dilate", type=int, default=61)
ap.add_argument("--sheet", default="")
ap.add_argument("--fixed", default="P8:0,0.75,1,1", help="always-masked boxes VIEW:x0,y0,x1,y1 (fractions), ;-separated "
                "(default: the bottom of the straight-down view, where the photographer's feet are)")
a = ap.parse_args()
cv2.setNumThreads(2)
model = YOLO(a.model)
img_root = os.path.join(a.root, "images"); out_root = os.path.join(a.root, "masks_train")
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (a.dilate, a.dilate))
tiles = []
for v in sorted(os.listdir(img_root)):
    os.makedirs(os.path.join(out_root, v), exist_ok=True)
    for f in sorted(os.listdir(os.path.join(img_root, v))):
        p = os.path.join(img_root, v, f); im = cv2.imread(p)
        r = model.predict(im, conf=a.conf, classes=[0], retina_masks=True, verbose=False)[0]
        ign = np.zeros(im.shape[:2], np.uint8)
        if r.masks is not None:
            for m in r.masks.data.cpu().numpy(): ign |= (m > 0.5).astype(np.uint8)
            for b in r.boxes.xyxy.cpu().numpy().astype(int):  # boxes too: segmentation can miss limbs and the stick
                x0, y0, x1, y1 = b; ign[max(0, y0):y1, max(0, x0):x1] |= 1
        for fb in filter(None, a.fixed.split(";")):
            fv, bx = fb.split(":"); x0, y0, x1, y1 = [float(q) for q in bx.split(",")]
            if fv == v: H_, W_ = ign.shape; ign[int(y0 * H_):int(y1 * H_), int(x0 * W_):int(x1 * W_)] = 1
        ign = cv2.dilate(ign, k)
        cv2.imwrite(os.path.join(out_root, v, f + ".png"), np.where(ign > 0, 0, 255).astype(np.uint8))
        n = 0 if r.boxes is None else len(r.boxes)
        print(f"{v}/{f} persons {n} masked {ign.mean():.3f}", flush=True)
        if a.sheet:
            t = im.copy(); t[ign > 0] = (t[ign > 0] * 0.3 + np.array([0, 0, 180]) * 0.7).astype(np.uint8)
            t = cv2.resize(t, (240, 240)); cv2.putText(t, f"{v} {f[9:15]}", (4, 14), 0, 0.45, (0, 255, 255), 1)
            tiles.append(((f, v), t))
if a.sheet and tiles:
    tiles = [t for _, t in sorted(tiles, key=lambda x: x[0])]  # one row per panorama
    C = 10; rows_ = [np.hstack(tiles[i:i + C] + [np.zeros_like(tiles[0])] * (C - len(tiles[i:i + C])))
                     for i in range(0, len(tiles), C)]
    cv2.imwrite(a.sheet, np.vstack(rows_), [cv2.IMWRITE_JPEG_QUALITY, 80])
