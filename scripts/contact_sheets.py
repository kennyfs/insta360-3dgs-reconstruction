#!/usr/bin/env python3
"""Contact sheets from equirect proxies. Usage: contact_sheets.py PROXY_DIR OUT_DIR STEP_SECONDS [SEG...]
Proxy frame k (1-based file eq_%05d) = source frame GOP*(k-1); fps from data_inventory/videos.json.
GOP (env, default 16) is the keyframe interval: 16 for Toyosato (29.97/25 fps), 12 for Kaigake (24 fps)."""
import glob
import json
import os
import sys

import cv2
import numpy as np

proxy_dir, out_dir, step_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
segs = sys.argv[4:]
videos = {v["segment"]: v for v in json.load(open(os.path.join(os.path.dirname(__file__), "..", "data_inventory", "videos.json")))}
os.makedirs(out_dir, exist_ok=True)
TW, TH, COLS, ROWS = 400, 200, 5, 8
for seg in segs or sorted(os.listdir(proxy_dir)):
    num, den = map(int, videos[seg]["files"]["00"]["fps"].split("/"))
    fps = num / den
    files = sorted(glob.glob(os.path.join(proxy_dir, seg, "eq_*.jpg")))
    gop = int(os.environ.get("GOP", 16))
    times = [gop * i / fps for i in range(len(files))]
    picks, nxt = [], 0.0
    for f, t in zip(files, times):
        if t >= nxt:
            picks.append((f, t))
            nxt = t + step_s
    per = COLS * ROWS
    for s in range(0, len(picks), per):
        chunk = picks[s:s + per]
        rows = (len(chunk) + COLS - 1) // COLS
        sheet = np.full((rows * (TH + 4), COLS * (TW + 4), 3), 255, np.uint8)
        for i, (f, t) in enumerate(chunk):
            im = cv2.resize(cv2.imread(f), (TW, TH), interpolation=cv2.INTER_AREA)
            label = f"{seg} {t:6.1f}s"
            cv2.putText(im, label, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(im, label, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            r, c = divmod(i, COLS)
            sheet[r * (TH + 4):r * (TH + 4) + TH, c * (TW + 4):c * (TW + 4) + TW] = im
        out = os.path.join(out_dir, f"sheet_{seg}_{s // per:02d}.jpg")
        cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
        print(out, len(chunk))
