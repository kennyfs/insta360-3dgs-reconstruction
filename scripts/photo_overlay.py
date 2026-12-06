#!/usr/bin/env python3
"""Check localized photos by projecting the SfM point cloud into them (CPU point projection, not a splat render).
For each photo: left = the photo, middle = the SfM points (own colours, z-buffered dots, nearest wins) seen from the
solved pose, right = the photo with the projected points blended on top. A wrong pose shows as misaligned edges.
Usage: photo_overlay.py MODEL LOC_JSON PHOTO_DIR OUT_DIR [--width 800] [--only a.jpg,b.jpg] [--sheet sheet.jpg]
"""
import argparse, json, os
import numpy as np
import pycolmap
from PIL import Image, ImageDraw, ImageOps

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("loc"); ap.add_argument("photo_dir"); ap.add_argument("out")
ap.add_argument("--width", type=int, default=800); ap.add_argument("--only", default="")
ap.add_argument("--sheet", default="", help="also write all triptychs into one contact sheet")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rec = pycolmap.Reconstruction(a.model)
X = np.array([p.xyz for p in rec.points3D.values()]); RGB = np.array([p.color for p in rec.points3D.values()], np.uint8)
L = json.load(open(a.loc))["poses"]
names = a.only.split(",") if a.only else sorted(k for k, r in L.items() if r["ok"])
tiles = []
for f in names:
    r = L[f]; R = np.array(r["R"]); t = np.array(r["t"])
    s = a.width / r["w"]; W, H = a.width, int(round(r["h"] * s))
    pc = X @ R.T + t; z = pc[:, 2]; v = z > 0.05
    uv = pc[v, :2] / z[v, None]; r2 = (uv ** 2).sum(1)
    uv = uv * (1 + r["k1"] * r2)[:, None] * r["f"] + np.array([r["w"] / 2, r["h"] / 2])
    uv *= s; zz = z[v]; col = RGB[v]
    ins = (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
    uv, zz, col = uv[ins], zz[ins], col[ins]
    img = np.zeros((H, W, 3), np.uint8); zb = np.full((H, W), np.inf)
    order = np.argsort(-zz)  # far first, near overwrite
    for du in (0, 1):  # 2x2 dots
        for dv in (0, 1):
            x = (uv[order, 0] + du).astype(int).clip(0, W - 1); y = (uv[order, 1] + dv).astype(int).clip(0, H - 1)
            img[y, x] = col[order]; zb[y, x] = np.minimum(zb[y, x], zz[order])
    ph = ImageOps.exif_transpose(Image.open(os.path.join(a.photo_dir, f))).convert("RGB").resize((W, H))
    pts = Image.fromarray(img)
    mask = Image.fromarray(((img.sum(2) > 0) * 160).astype(np.uint8))
    blend = ph.copy(); blend.paste(pts, (0, 0), mask)
    tri = Image.new("RGB", (3 * W, H + 18), (20, 20, 20))
    for i, im in enumerate((ph, pts, blend)): tri.paste(im, (i * W, 18))
    ImageDraw.Draw(tri).text((4, 2), f"{f}  inliers {r['inliers']}  ratio {r['inlier_ratio']:.2f}  rms {r['rms_px']:.1f}px"
                             f"  f/f0 {r['f'] / r['f0']:.3f}", fill=(255, 255, 0))
    tri.save(os.path.join(a.out, f[:-4].replace("/", "_") + "_chk.jpg"), quality=85); tiles.append(tri)
if a.sheet and tiles:
    tw = 900; th = int(tiles[0].height * tw / tiles[0].width)
    sh = Image.new("RGB", (2 * tw, ((len(tiles) + 1) // 2) * th), (20, 20, 20))
    for i, t_ in enumerate(tiles): sh.paste(t_.resize((tw, th)), ((i % 2) * tw, (i // 2) * th))
    sh.save(a.sheet, quality=80)
print(f"{len(tiles)} checks in {a.out}")
