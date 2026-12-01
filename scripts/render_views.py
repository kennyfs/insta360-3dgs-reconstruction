#!/usr/bin/env python3
"""Render virtual pinhole views for selected frames of one segment.
Usage: render_views.py SEG FRAMES_JSON OUT_DIR [--views L0C,L0L,...] [--size 1440] [--quality 92]
FRAMES_JSON: {"SEG": [frame indices]}. Writes OUT_DIR/images/<VIEW>/<SEG>_<n:06d>.jpg and OUT_DIR/valid/<VIEW>.png
Decodes _00_ and _10_ in lockstep with PyAV (frame i pairs with frame i, verified).
"""
import argparse
import json
import os
import sys
import time

import av
import cv2
import numpy as np

cv2.setNumThreads(2)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from toyo.views import ViewRig  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("seg")
ap.add_argument("frames_json")
ap.add_argument("out")
ap.add_argument("--views", default="L0C,L0L,L0R,L0U,L0D,L1C,L1L,L1R,L1U,L1D")
ap.add_argument("--size", type=int, default=1440)
ap.add_argument("--quality", type=int, default=92)
a = ap.parse_args()

T = os.environ["T"]
src = os.path.join(T, "raw", "insta360_videos")
f00 = os.path.join(src, [f for f in os.listdir(src) if f.endswith(f"_00_{a.seg}.insv")][0])
f10 = f00.replace("_00_", "_10_")
want = sorted(set(json.load(open(a.frames_json))[a.seg]))
wantset = set(want)
views = a.views.split(",")
vr = ViewRig(size=a.size)
for v in views:
    os.makedirs(os.path.join(a.out, "images", v), exist_ok=True)
os.makedirs(os.path.join(a.out, "valid"), exist_ok=True)
for v in views:
    p = os.path.join(a.out, "valid", f"{v}.png")
    if not os.path.exists(p):
        cv2.imwrite(p, vr.valid[v].astype(np.uint8) * 255)


def open_stream(f):
    c = av.open(f)
    s = c.streams.video[0]
    s.thread_type = "AUTO"
    s.codec_context.thread_count = 3
    return c, c.decode(s)


c0, d0 = open_stream(f00)
c1, d1 = open_stream(f10)
t0 = time.time()
done = 0
last = want[-1] if want else -1
for n, (fr0, fr1) in enumerate(zip(d0, d1)):
    if n > last:
        break
    if n not in wantset:
        continue
    ims = (fr0.to_ndarray(format="bgr24"), fr1.to_ndarray(format="bgr24"))
    name = f"{a.seg}_{n:06d}.jpg"
    for v in views:
        li = vr.defs[v][0]
        mx, my = vr.maps[v]
        out = cv2.remap(ims[li], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        out[~vr.valid[v]] = 0
        cv2.imwrite(os.path.join(a.out, "images", v, name), out, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
    done += 1
c0.close()
c1.close()
print(f"{a.seg}: rendered {done}/{len(want)} frames x {len(views)} views in {time.time() - t0:.0f}s", flush=True)
