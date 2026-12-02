#!/usr/bin/env python3
"""Find mid-video moments where the photographer slowed down or stopped, to check for scene state changes (mostly doors
being opened or closed). Turnarounds (walking direction reverses) are labelled separately, since they slow down too.
For each segment: camera centres of the reference view, interpolated every 0.25 s; speed over a 1 s window; a span is
slow when speed < --rel x the segment's median speed for >= --min_s seconds, ignoring the first/last --edge_s seconds.
Turnaround: walking direction over --dir_s seconds before vs after the span differs by more than --turn_deg AND the next
3 s retrace the previous 3 s (within half a second of walking). Pulling a door open also reverses direction briefly,
but the photographer then goes through it, so it stays CHECK.
The labels only set the order of checking: geometry alone cannot tell a turnaround from a door pulled open at the end of
the path (Toyosato 086, old library door: reversed direction AND retraced, i.e. labelled turnaround). So look at every
span: --sheet DIR writes one contact sheet per span (forward + backward view, 8 times across span +-1 s).
Drop frames while a door is open with drop_frames.py. A door passed without slowing down is not found at all
(Toyosato 080 main entrance): also look at every entrance/exit by eye.
Usage: slow_spans.py SCENE_JSON [SCENE_JSON ...] [--ref L1C] [--fps 29.97] [--sheet DIR --root IMG_ROOT
       --pattern "images/{view}/{seg}_{frame:06d}.jpg" --views L1C,L0C]
"""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("scenes", nargs="+"); ap.add_argument("--ref", default="L1C"); ap.add_argument("--fps", type=float, default=29.97)
ap.add_argument("--rel", type=float, default=0.3); ap.add_argument("--min_s", type=float, default=1.5)
ap.add_argument("--edge_s", type=float, default=5.0); ap.add_argument("--dir_s", type=float, default=2.0)
ap.add_argument("--turn_deg", type=float, default=120.0)
ap.add_argument("--sheet", default=""); ap.add_argument("--root", default="")
ap.add_argument("--pattern", default="images/{view}/{seg}_{frame:06d}.jpg"); ap.add_argument("--views", default="L1C,L0C")
a = ap.parse_args()

rows = {}
for p in a.scenes:
    fr = [f for f in json.load(open(p))["frames"] if f["view"] == a.ref]
    for sg in sorted({f["frame_key"][:3] for f in fr}):
        ff = sorted([f for f in fr if f["frame_key"][:3] == sg], key=lambda f: int(f["frame_key"][4:]))
        t = np.array([int(f["frame_key"][4:]) / a.fps for f in ff])
        C = np.array([np.linalg.inv(np.array(f["w2c"]))[:3, 3] for f in ff])
        g = np.arange(t[0], t[-1], 0.25); P = np.stack([np.interp(g, t, C[:, k]) for k in range(3)], 1)
        w = 4; v = np.full(len(g), np.nan); v[:-w] = np.linalg.norm(P[w:] - P[:-w], axis=1) / (w * 0.25)
        med = np.nanmedian(v); slow = v < a.rel * med
        i, n = 0, len(g)
        while i < n:
            if not slow[i]: i += 1; continue
            j = i
            while j + 1 < n and slow[j + 1]: j += 1
            t0, t1 = g[i], g[j] + 1.0
            if t1 - t0 >= a.min_s and t0 >= t[0] + a.edge_s and t1 <= t[-1] - a.edge_s:
                k = int(a.dir_s / 0.25)
                d0 = P[i] - P[max(i - k, 0)]; d1 = P[min(j + w + k, n - 1)] - P[min(j + w, n - 1)]
                d0[2] = d1[2] = 0  # horizontal walking direction
                ang = np.degrees(np.arccos(np.clip(d0 @ d1 / (np.linalg.norm(d0) * np.linalg.norm(d1) + 1e-9), -1, 1)))
                # a real turnaround walks back over the path it came along; a door pulled open (step back, then through)
                # also reverses direction but then goes somewhere new: require the path after the span to retrace the one before
                m = int(3.0 / 0.25); B = P[max(i - m, 0):i + 1]; A = P[min(j + w, n - 1):min(j + w + m, n - 1) + 1]
                retr = np.median(np.min(np.linalg.norm(A[:, None, :2] - B[None, :, :2], axis=2), axis=1)) if len(A) and len(B) else 1e9
                kind = "turnaround" if ang > a.turn_deg and retr < 0.5 * med else "CHECK"
                key = (sg, round(t0))
                if key not in rows:
                    rows[key] = (sg, t0, t1, ang, retr / med, kind, p)
            i = j + 1
for sg, t0, t1, ang, retr, kind, p in sorted(rows.values()):
    print(f"{sg} {t0:7.1f} - {t1:7.1f} s ({t1 - t0:4.1f} s)  direction change {ang:4.0f} deg, retrace {retr:4.2f} s  {kind:10s} {p}")

if a.sheet:
    import glob, os, re
    from PIL import Image, ImageDraw
    os.makedirs(a.sheet, exist_ok=True); views = a.views.split(","); W, ncol = 200, 8
    rx = re.compile(re.escape(a.pattern).replace(r"\{frame:06d\}", r"(\d+)").replace(r"\{view\}", r"[^/]+").replace(r"\{seg\}", r"[^/]+"))
    for sg, t0, t1, ang, retr, kind, p in sorted(rows.values()):
        avail = {}
        for v in views:
            pat = os.path.join(a.root, a.pattern.replace("{frame:06d}", "*").format(view=v, seg=sg))
            avail[v] = {int(m.group(1)): f for f in glob.glob(pat) if (m := rx.search(os.path.relpath(f, a.root)))}
        if not all(avail.values()): print(f"  no images for {sg} under {a.root}"); continue
        out = Image.new("RGB", (ncol * W, len(views) * W + 20), "white"); d = ImageDraw.Draw(out)
        for i in range(ncol):
            tt = t0 - 1 + (t1 - t0 + 2) * i / (ncol - 1)
            for j, v in enumerate(views):
                k = min(avail[v], key=lambda q: abs(q - tt * a.fps)); out.paste(Image.open(avail[v][k]).resize((W, W)), (i * W, 20 + j * W))
            d.text((i * W + 4, 4), f"{sg} {k / a.fps:.1f}s", fill="black")
        f = os.path.join(a.sheet, f"slow_{sg}_{t0:06.1f}_{kind}.jpg"); out.save(f, quality=85); print("  sheet", f)
