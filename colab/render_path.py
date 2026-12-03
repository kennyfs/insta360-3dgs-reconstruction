#!/usr/bin/env python3
"""Render a fly-through video along the capture path from a trained splat (ckpt.pt from train_gs.py).
Usage: render_path.py DATA CKPT OUT_MP4 [--view L1C] [--sub 10] [--w 960 --h 540 --hfov 90] [--offset_m 0] [--yaw_deg 0]
Path = camera centres of VIEW frames (sorted by frame key), smoothed; orientation = VIEW forward, levelled with gravity.
Gravity: up = -mean(camera +y) over the path (camera held upright).
"""
import argparse
import json
import math
import os
import subprocess

import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("ckpt")
ap.add_argument("out")
ap.add_argument("--view", default="L1C")
ap.add_argument("--sub", type=int, default=10)
ap.add_argument("--w", type=int, default=960)
ap.add_argument("--h", type=int, default=540)
ap.add_argument("--hfov", type=float, default=90.0)
ap.add_argument("--smooth", type=int, default=5)
ap.add_argument("--offset_m", type=float, default=0.0, help="lateral offset (right) from the path")
ap.add_argument("--yaw_deg", type=float, default=0.0)
ap.add_argument("--pitch_deg", type=float, default=0.0)
ap.add_argument("--segs", default="")
ap.add_argument("--frames_dir", default="")
ap.add_argument("--frange", default="", help="F0-F1: only path frames whose frame number is in this range")
ap.add_argument("--still_every", type=int, default=0, help="save a still every N path samples (default sub*15)")
ap.add_argument("--sky", default="", help="'R,G,B;R,G,B' zenith;horizon colours (0-255): gradient behind the splats instead of black")
ap.add_argument("--up", default="auto", help="'x,y,z', or auto: +Z if scene.json has a non-identity transform, else -mean(cam y)")
a = ap.parse_args()
dev = "cuda"
scene = json.load(open(os.path.join(a.data, "scene.json")))
fr = [f for f in scene["frames"] if f["view"] == a.view and (not a.segs or f["frame_key"].split("_")[0] in a.segs.split(","))]
fr.sort(key=lambda f: f["frame_key"])
if a.frange:
    _f0, _f1 = map(int, a.frange.split("-"))
    fr = [f for f in fr if _f0 <= int(f["frame_key"].split("_")[1]) <= _f1]
W2C = np.array([f["w2c"] for f in fr])
R = W2C[:, :3, :3]
t = W2C[:, :3, 3]
C = -np.einsum("nji,nj->ni", R, t)  # centres
fwd = R[:, 2, :]  # camera +z in world
down = R[:, 1, :]
if a.up == "auto":
    up = np.array([0.0, 0, 1]) if not np.allclose(np.array(scene.get("transform", np.eye(4))), np.eye(4)) else -down.mean(0)
else:
    up = np.array([float(v) for v in a.up.split(",")])
up /= np.linalg.norm(up)
print("up", up.round(3))


def smooth(x, k):
    if k <= 1:
        return x
    ker = np.ones(k) / k
    pad = np.pad(x, ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, d], ker, mode="valid") for d in range(x.shape[1])], 1)


C = smooth(C, a.smooth)
fwd = smooth(fwd, a.smooth * 2 + 1)
# dense interpolation
n = len(C)
ts = np.linspace(0, n - 1, (n - 1) * a.sub + 1)
Ci = np.stack([np.interp(ts, np.arange(n), C[:, d]) for d in range(3)], 1)
Fi = np.stack([np.interp(ts, np.arange(n), fwd[:, d]) for d in range(3)], 1)
ck = torch.load(a.ckpt, map_location=dev)
sp = dict(ck["splats"])
if "norm" in ck:  # trained in normalized coords -> back to scene coords
    _s = float(ck["norm"]["s"]); _c = torch.tensor(ck["norm"]["c"], dtype=torch.float32, device=sp["means"].device)
    sp["means"] = sp["means"] / _s + _c
    sp["scales"] = sp["scales"] - math.log(_s)
sh_deg = int(math.isqrt(sp["shN"].shape[1] + 1) - 1)
colors = torch.cat([sp["sh0"], sp["shN"]], 1)
f = a.w / 2 / math.tan(math.radians(a.hfov) / 2)
K = torch.tensor([[f, 0, a.w / 2], [0, f, a.h / 2], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{a.w}x{a.h}", "-r", "30",
                         "-i", "-", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
if a.frames_dir:
    os.makedirs(a.frames_dir, exist_ok=True)
for i, (c, fw) in enumerate(zip(Ci, Fi)):
    z = fw - (fw @ up) * up
    z /= np.linalg.norm(z) + 1e-9
    x = np.cross(-up, z)  # right (y down = -up)
    x /= np.linalg.norm(x)
    # yaw/pitch adjustments
    yaw, pit = math.radians(a.yaw_deg), math.radians(a.pitch_deg)
    z2 = math.cos(yaw) * z + math.sin(yaw) * x
    x2 = np.cross(-up, z2)
    x2 /= np.linalg.norm(x2)
    y2 = np.cross(z2, x2)
    z3 = math.cos(pit) * z2 - math.sin(pit) * y2
    y3 = np.cross(z3, x2)
    Rc = np.stack([x2, y3, z3])  # rows: camera axes in world
    cc = c + a.offset_m * x
    w2c = np.eye(4)
    w2c[:3, :3] = Rc
    w2c[:3, 3] = -Rc @ cc
    with torch.no_grad():
        img, alpha, _ = rasterization(sp["means"], F.normalize(sp["quats"], dim=-1), torch.exp(sp["scales"]),
                                  torch.sigmoid(sp["opacities"]), colors,
                                  torch.tensor(w2c, dtype=torch.float32, device=dev)[None], K, a.w, a.h,
                                  sh_degree=sh_deg, packed=False, rasterize_mode="antialiased")
    if a.sky:
        if i == 0 or "_pix" not in globals():
            _yy, _xx = torch.meshgrid(torch.arange(a.h, device=dev) + 0.5, torch.arange(a.w, device=dev) + 0.5, indexing="ij")
            _pix = torch.stack([(_xx - a.w / 2) / f, (_yy - a.h / 2) / f, torch.ones_like(_xx)], -1)
            _zen, _hor = [torch.tensor([float(v) / 255 for v in c.split(",")], device=dev) for c in a.sky.split(";")]
        d = _pix @ torch.tensor(Rc, dtype=torch.float32, device=dev)  # world ray directions (rows of Rc = camera axes)
        el = (d @ torch.tensor(up, dtype=torch.float32, device=dev) / d.norm(dim=-1)).clamp(0, 1) ** 0.6
        bg = _hor + (_zen - _hor) * el[..., None]
        img = img + (1 - alpha) * bg[None]
    im = (img[0].clamp(0, 1) * 255).byte().cpu().numpy()
    proc.stdin.write(im.tobytes())
    if a.frames_dir and i % (a.still_every or a.sub * 15) == 0:
        import imageio.v2 as iio
        iio.imwrite(os.path.join(a.frames_dir, f"still_{i:05d}.jpg"), im, quality=90)
proc.stdin.close()
proc.wait()
print("wrote", a.out, len(Ci), "frames")
