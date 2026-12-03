#!/usr/bin/env python3
"""Facade elevation from a part's photos (CPU): each photo that faces the wall is projected onto the wall plane with the
part's own camera poses (merged frame) and the views are blended. Sharper than splatting the part's Gaussians where the
part saw the wall only from afar (the exterior), and a direct check of the poses: a misplaced part puts its windows at
the wrong u / z. Same grid and .npz format as m2_facade.py, so m2_facade_match.py compares the two kinds.

Plane: v = c0 + c1 u in building axes (the wall face the part saw), sampled on u0..u1 x z0..z1 at --px.
A grid point takes the colour of every frame that sees it within --max_angle of the wall normal and --max_dist; weight
cos(angle)^4 / dist (frontal, near views win). Frames are taken from the part's centre views (--views).
Usage: m2_ortho_photo.py CONFIG OUT --part x1sky2 --plane c0,c1 --side -1 --z z0,z1 [--u -92,-8 --px 0.02 --every 2]
  --side: -1 if the part looked at the wall from smaller v (the exterior), +1 from larger v (the corridors)
"""
import argparse, json, os, sys
import numpy as np
from PIL import Image
from scipy.ndimage import sobel, gaussian_filter, map_coordinates
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import transform_w2c  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("out")
ap.add_argument("--part", required=True); ap.add_argument("--plane", required=True); ap.add_argument("--side", type=int, required=True)
ap.add_argument("--z", required=True); ap.add_argument("--u", default="-92,-8"); ap.add_argument("--px", type=float, default=0.02)
ap.add_argument("--angle", type=float, default=24.0); ap.add_argument("--views", default="L1C,L1L,L1R,L0C,L0L,L0R")
ap.add_argument("--max_angle", type=float, default=40.0); ap.add_argument("--max_dist", type=float, default=30.0)
ap.add_argument("--every", type=int, default=2); ap.add_argument("--tag", default="")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
p = {q["name"]: q for q in json.load(open(a.config))["parts"]}[a.part]
th = np.radians(a.angle); R2 = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
c0, c1 = map(float, a.plane.split(",")); u0, u1 = map(float, a.u.split(",")); z0, z1 = map(float, a.z.split(","))
W = int(round((u1 - u0) / a.px)); H = int(round((z1 - z0) / a.px))
uu = u0 + (np.arange(W) + 0.5) * a.px; zz = z1 - (np.arange(H) + 0.5) * a.px
UG, ZG = np.meshgrid(uu, zz); VG = c0 + c1 * UG
G = np.stack([UG, VG, ZG], -1).reshape(-1, 3); Xw = np.c_[G[:, :2] @ R2, G[:, 2]]  # building axes -> merged frame
nb = np.array([-c1, 1.0, 0.0]) / np.hypot(c1, 1.0) * a.side  # wall normal towards the viewer, building axes
nw = np.r_[R2.T @ nb[:2], 0.0]
acc = np.zeros((len(G), 3)); wsum = np.zeros(len(G)); used = 0
frames = [f for f in json.load(open(os.path.join(p["data"], "scene.json")))["frames"] if f["view"] in a.views.split(",")][::a.every]
for f in frames:
    Wc = transform_w2c(f["w2c"], p["sim3"]); Rcw, t = Wc[:3, :3], Wc[:3, 3]; c = -Rcw.T @ t
    if (c - Xw.mean(0)) @ nw < 0: continue  # camera on the wrong side of the wall
    fx, fy, cx, cy = f["K"]; Xc = Xw @ Rcw.T + t; zc = Xc[:, 2]
    ok = zc > 0.3
    if not ok.any(): continue
    x = fx * Xc[:, 0] / np.maximum(zc, 1e-6) + cx; y = fy * Xc[:, 1] / np.maximum(zc, 1e-6) + cy
    ok &= (x > 1) & (x < f["w"] - 2) & (y > 1) & (y < f["h"] - 2)
    d = c - Xw; dist = np.linalg.norm(d, axis=1); cosang = (d @ nw) / np.maximum(dist, 1e-6)
    ok &= (cosang > np.cos(np.radians(a.max_angle))) & (dist < a.max_dist)
    if ok.sum() < 1000: continue
    im = np.asarray(Image.open(os.path.join(p["data"], "images", f["image"])).convert("RGB"), np.float32) / 255
    idx = np.nonzero(ok)[0]; col = np.stack([map_coordinates(im[..., k], [y[idx], x[idx]], order=1) for k in range(3)], 1)
    w = cosang[idx] ** 4 / dist[idx]; acc[idx] += w[:, None] * col; wsum[idx] += w; used += 1
rgb = (acc / np.maximum(wsum, 1e-9)[:, None]).reshape(H, W, 3); wmap = wsum.reshape(H, W)
cov = wmap > 0; wn = np.where(cov, 3.0, 0.0)  # m2_facade.npz convention: coverage = 1 - exp(-w)
g = gaussian_filter(rgb.mean(2) * cov, 1.0); edge = np.hypot(sobel(g, 0), sobel(g, 1))
tag = a.tag or f"photo_{a.part}_z{z0:+.1f}"
Image.fromarray((np.clip(rgb * cov[..., None] + 0.15 * (~cov[..., None]), 0, 1) * 255).astype(np.uint8)).save(os.path.join(a.out, tag + ".png"))
np.savez_compressed(os.path.join(a.out, tag + ".npz"), rgb=rgb.astype(np.float16), w=wn.astype(np.float32), edge=edge.astype(np.float32), u0=u0, z1=z1, px=a.px)
print(tag, "frames used", used, "of", len(frames), "covered", round(float(cov.mean()), 3), flush=True)
