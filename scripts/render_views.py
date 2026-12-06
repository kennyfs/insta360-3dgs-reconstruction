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
ap.add_argument("--dec_threads", type=int, default=3, help="decoder threads per lens")
ap.add_argument("--cv_threads", type=int, default=2)
ap.add_argument("--chunk", default="0/1", help="i/n: render only the i-th of n contiguous parts (seeks; run n processes in parallel)")
a = ap.parse_args()
cv2.setNumThreads(a.cv_threads)

T = os.environ["T"]
src = os.path.join(T, "raw", "insta360_videos")
f00 = os.path.join(src, [f for f in os.listdir(src) if f.endswith(f"_00_{a.seg}.insv")][0])
f10 = f00.replace("_00_", "_10_")
want = sorted(set(json.load(open(a.frames_json))[a.seg]))
ci, cn = map(int, a.chunk.split("/"))
want = [int(x) for x in np.array_split(np.array(want, dtype=int), cn)[ci]]
views = a.views.split(",")
wantset = set(want)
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
    s.codec_context.thread_count = a.dec_threads
    return c, c.decode(s)


c0, d0 = open_stream(f00)
c1, d1 = open_stream(f10)
fps = float(c0.streams.video[0].average_rate)
if want and want[0] > 0:  # seek both lenses to the keyframe at or before the chunk start; pair frames by pts
    for c in (c0, c1):
        st = c.streams.video[0]
        c.seek(int(max(0.0, want[0] / fps - 1.0) / st.time_base), stream=st, backward=True)
t0 = time.time()
done = 0
last = want[-1] if want else -1
fr1 = None
for fr0 in d0:
    n = int(round(float(fr0.pts * fr0.time_base) * fps))
    if n > last:
        break
    try:
        while fr1 is None or fr1.pts < fr0.pts:
            fr1 = next(d1)
    except StopIteration:  # _00_ has one extra frame at the end
        break
    if fr1.pts != fr0.pts or n not in wantset:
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
