#!/usr/bin/env python3
"""Elevation images of a facade wall from each part's Gaussians (CPU): what the wall looks like, in colour, on a common
u-z grid (u along the wall, z up; merged frame, building axes), so that parts can be compared window by window.

For each part, the Gaussians in a slab around the wall face it saw (interior parts: the inner face; the exterior: the
outer face) are splatted orthographically onto the grid with their projected 2D footprint (u-z block of the 3D
covariance), weight = opacity x footprint, colour = SH band 0. Pixel colour = weighted mean; coverage = 1 - exp(-sum w).
Large Gaussians (> --max_size) are left out (fog and underlays, not the wall).
Writes OUT/<tag>.png (colour) and <tag>.npz (rgb, weight, edge), plus OUT/stack.png with all parts' rows on one u axis.
Usage: m2_facade.py CONFIG OUT --rows "f1d:10.25,11.0:-3.3,0.2" "x1sky2:9.85,10.7:-3.6,4.2" ... [--u -92,-8 --px 0.02]
       a row: PART[@PLY]:v0,v1:z0,z1  (PLY: an already moved copy of the part, merged frame, sim3 ignored)
"""
import argparse, json, os, sys
import numpy as np
from scipy.ndimage import sobel, gaussian_filter
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, transform_gaussians  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("out"); ap.add_argument("--rows", nargs="+", required=True)
ap.add_argument("--u", default="-92,-8"); ap.add_argument("--px", type=float, default=0.02); ap.add_argument("--angle", type=float, default=24.0)
ap.add_argument("--max_size", type=float, default=0.3)
ap.add_argument("--side", type=int, default=0, help="-1/+1: the slab is seen from smaller/larger v and composited front to back "
                "in layers (a thick slab: the wall in front, what lies behind the glass behind it); 0: weighted mean (thin slab)")
ap.add_argument("--layer", type=float, default=0.1); ap.add_argument("--r", type=int, default=4, help="footprint radius in pixels")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
P = {p["name"]: p for p in json.load(open(a.config))["parts"]}
th = np.radians(a.angle); R2 = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
RB = np.eye(3); RB[:2, :2] = R2  # merged -> building axes (u, v, z)
u0, u1 = map(float, a.u.split(",")); W = int(round((u1 - u0) / a.px)); cache = {}; rows = []


def quat_mat(q):
    q = q / np.linalg.norm(q, axis=1, keepdims=True); w, x, y, z = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                     2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


for spec in a.rows:
    name, vr, zr = spec.split(":"); v0, v1 = map(float, vr.split(",")); z0, z1 = map(float, zr.split(","))
    part, _, ply = name.partition("@"); key = ply or part
    if key not in cache:
        A = read_ply(ply or P[part]["ply"])[2]; cache.clear(); cache[key] = A if ply else transform_gaussians(A, P[part]["sim3"])
    A = cache[key]; U = A[:, :3] @ RB.T
    sc = np.exp(A[:, 52:55]); op = 1 / (1 + np.exp(-A[:, 51]))
    m = (U[:, 0] > u0) & (U[:, 0] < u1) & (U[:, 1] > v0) & (U[:, 1] < v1) & (U[:, 2] > z0) & (U[:, 2] < z1) & (sc.max(1) < a.max_size) & (op > 0.05)
    U, sc, op, q = U[m], sc[m], op[m], A[m, 55:59]; col = np.clip(0.5 + 0.28209479 * A[m, 3:6], 0, 1)
    Rm = RB @ quat_mat(q); Cov = Rm @ (sc[:, :, None] ** 2 * np.transpose(Rm, (0, 2, 1)))  # building-axes covariance
    S2 = Cov[:, [0, 2]][:, :, [0, 2]] / a.px ** 2 + np.eye(2) * 0.3  # u-z block in pixels, plus a little blur
    Si = np.linalg.inv(S2); H = int(round((z1 - z0) / a.px))
    x = (U[:, 0] - u0) / a.px; y = (z1 - U[:, 2]) / a.px; xi, yi = np.round(x).astype(int), np.round(y).astype(int)
    def splat(sel):
        acc = np.zeros((H, W, 3)); wsum = np.zeros((H, W))
        for dy in range(-a.r, a.r + 1):
            for dx in range(-a.r, a.r + 1):
                px_, py_ = xi[sel] + dx, yi[sel] + dy; d = np.stack([px_ - x[sel], py_ - y[sel]], 1)
                w = op[sel] * np.exp(-0.5 * np.einsum("ni,nij,nj->n", d, Si[sel], d)); k = (px_ >= 0) & (px_ < W) & (py_ >= 0) & (py_ < H) & (w > 1e-3)
                np.add.at(wsum, (py_[k], px_[k]), w[k]); np.add.at(acc, (py_[k], px_[k]), w[k, None] * col[sel][k])
        return acc / np.maximum(wsum, 1e-6)[..., None], wsum
    if a.side == 0:  # thin slab: weighted mean, no order
        rgb, wsum = splat(np.ones(len(U), bool)); cov = 1 - np.exp(-wsum)
    else:  # thick slab seen from one side: layers of --layer m across the wall, composited front to back
        order = np.arange(v0, v1, a.layer) if a.side < 0 else np.arange(v1, v0, -a.layer)
        rgb = np.zeros((H, W, 3)); T_ = np.ones((H, W))
        for lv in order:
            sel = ((U[:, 1] >= lv) & (U[:, 1] < lv + a.layer)) if a.side < 0 else ((U[:, 1] <= lv) & (U[:, 1] > lv - a.layer))
            if not sel.any(): continue
            c_l, w_l = splat(sel); al = 1 - np.exp(-w_l); rgb += (T_ * al)[..., None] * c_l; T_ *= 1 - al
        cov = 1 - T_; rgb = rgb / np.maximum(cov, 1e-6)[..., None]; wsum = -np.log(np.maximum(T_, 1e-9))
    img = rgb * cov[..., None] + 0.15 * (1 - cov[..., None])  # empty = dark grey
    g = gaussian_filter(rgb.mean(2) * cov, 1.0); edge = np.hypot(sobel(g, 0), sobel(g, 1))
    tag = f"{part}{'_' + os.path.basename(ply).rsplit('.', 1)[0] if ply else ''}_z{z0:+.1f}"
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(os.path.join(a.out, tag + ".png"))
    np.savez_compressed(os.path.join(a.out, tag + ".npz"), rgb=rgb.astype(np.float16), w=wsum.astype(np.float32), edge=edge.astype(np.float32),
                        u0=u0, z1=z1, px=a.px)
    rows.append((tag, img)); print(tag, "Gaussians", int(m.sum()), "image", img.shape, flush=True)
# stack: rows on one u axis with a metre ruler every 5 m
Wd = W // 2; out = []
for tag, img in rows:
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((Wd, img.shape[0] // 2))
    out.append(np.asarray(im)); out.append(np.full((4, Wd, 3), 255, np.uint8))
st = np.concatenate(out, 0).copy()
for um in np.arange(np.ceil(u0 / 5) * 5, u1, 5):
    c = int((um - u0) / a.px / 2); st[:, c] = (st[:, c] * 0.5 + np.array([255, 0, 0]) * 0.5).astype(np.uint8)
Image.fromarray(st).save(os.path.join(a.out, "stack.png")); print("rows:", [t for t, _ in rows])
