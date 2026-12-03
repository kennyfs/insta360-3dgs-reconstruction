#!/usr/bin/env python3
"""Does a part draw its floor (or ceiling) with Gaussians that sit in the storey below (above)?

Trained alone, a corridor's floor only has to look right from that corridor, so nothing stops it being drawn by Gaussians
floating in the corridor underneath; merged, the other storey's views see them as floaters and the merge removes them,
and the floor turns see-through. For one part's holdout views (e.g. the down-looking ones), each pixel's opacity is split
by where the Gaussians that make it sit: above/below a height threshold. The threshold is a slab face found from the
part's own Gaussians in a footprint (densest horizontal layer = the floor or ceiling surface).
Usage: m2_support.py CONFIG OUT --part g2d --side below --view D --box u0,u1,v0,v1 [--angle 24 --margin 0.15 --n 12]
Prints, over pixels with alpha > 0.5: mean share of opacity from beyond the slab, and the fraction of pixels where that
share is over 0.5. Writes per-view images: render | share (red) .
"""
import argparse, json, os, sys
import numpy as np, torch
from PIL import Image
from gsplat import rasterization
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, transform_gaussians, transform_w2c  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("out")
ap.add_argument("--part", default="g2d"); ap.add_argument("--side", default="below", choices=["below", "above"])
ap.add_argument("--view", default="D"); ap.add_argument("--box", default="-56,-18,10.6,13.0")
ap.add_argument("--angle", type=float, default=24.0); ap.add_argument("--margin", type=float, default=0.15)
ap.add_argument("--thr", type=float, default=None, help="fixed threshold height instead of surface -/+ margin")
ap.add_argument("--n", type=int, default=12); ap.add_argument("--tag", default="")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"
t = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
P = {p["name"]: p for p in json.load(open(a.config))["parts"]}; p = P[a.part]
A = transform_gaussians(read_ply(p["ply"])[2], p["sim3"])
th = np.radians(a.angle); R2 = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]); U = np.c_[A[:, :2] @ R2.T, A[:, 2]]
u0, u1, v0, v1 = map(float, a.box.split(","))
Cs = np.array([(lambda W: -W[:3, :3].T @ W[:3, 3])(transform_w2c(f["w2c"], p["sim3"])) for f in json.load(open(os.path.join(p["data"], "scene.json")))["frames"]])
zc = float(np.median(Cs[:, 2]))
inb = (U[:, 0] > u0) & (U[:, 0] < u1) & (U[:, 1] > v0) & (U[:, 1] < v1)
srf = inb & (1 / (1 + np.exp(-A[:, 51])) > 0.3) & (np.exp(A[:, 52:55]).max(1) < 0.15)
z = U[srf, 2]; z = z[z < zc] if a.side == "below" else z[z > zc]
e = np.arange(z.min(), z.max() + 0.02, 0.02); h = np.histogram(z, bins=e)[0]; zs = float(e[np.argmax(h)] + 0.01)
thr = zs - a.margin if a.side == "below" else zs + a.margin
if a.thr is not None: thr = a.thr  # a fixed height, e.g. the other storey's floor surface
beyond = (U[:, 2] < thr) if a.side == "below" else (U[:, 2] > thr)
print(f"{a.part}{a.tag}: camera z {zc:.2f}, {'floor' if a.side == 'below' else 'ceiling'} surface z {zs:.2f}, threshold {thr:.2f}; "
      f"Gaussians beyond: {beyond.sum()} of {len(A)} ({beyond.mean():.1%}), in the footprint {(beyond & inb).sum()}", flush=True)
g = (t(A[:, 0:3]), t(A[:, 55:59]), torch.exp(t(A[:, 52:55])), torch.sigmoid(t(A[:, 51])))
sh = torch.cat([t(A[:, 3:6])[:, None], t(A[:, 6:51]).reshape(-1, 3, 15).transpose(1, 2)], 1)
ind = torch.zeros(len(A), 3, device=dev); ind[:, 0] = t(beyond.astype(np.float32))
def in_box(f):  # views taken inside the footprint (a hall next door has another ceiling height)
    c = (lambda W: -W[:3, :3].T @ W[:3, 3])(transform_w2c(f["w2c"], p["sim3"])); uv = c[:2] @ R2.T
    return u0 < uv[0] < u1 and v0 < uv[1] < v1
fr = [f for f in json.load(open(os.path.join(p["data"], "scene.json")))["frames"] if f.get("holdout") and f["view"].endswith(a.view) and in_box(f)]
fr = [fr[i] for i in np.random.default_rng(7).choice(len(fr), min(a.n, len(fr)), replace=False)]
shares, fracs = [], []
for i, f in enumerate(fr):
    w, hh = f["w"] // 2, f["h"] // 2; fx, fy, cx, cy = (v / 2 for v in f["K"])
    Km = t([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])[None]; W = t(transform_w2c(f["w2c"], p["sim3"]))[None]
    with torch.no_grad():
        im, al, _ = rasterization(*g, sh, W, Km, w, hh, sh_degree=3)
        sv, _, _ = rasterization(*g, ind, W, Km, w, hh, sh_degree=None)
    al = al[0, ..., 0]; s = (sv[0, ..., 0] / al.clamp_min(1e-6)).clamp(0, 1); m = al > 0.5
    shares.append(float(s[m].mean())); fracs.append(float((s[m] > 0.5).float().mean()))
    vis = torch.stack([s, torch.zeros_like(s), torch.zeros_like(s)], -1) * m[..., None]
    Image.fromarray((torch.cat([im[0].clamp(0, 1), 0.4 * im[0].clamp(0, 1) + 0.6 * vis], 1).cpu().numpy() * 255).astype(np.uint8)).save(
        os.path.join(a.out, f"sup_{a.part}{a.tag}_{a.view}_{i}.jpg"), quality=85)
res = {"part": a.part, "tag": a.tag, "side": a.side, "view": a.view, "surface_z": zs, "threshold": thr, "n_views": len(fr),
       "share_mean": round(float(np.mean(shares)), 4), "frac_pixels_mostly_beyond": round(float(np.mean(fracs)), 4),
       "per_view": [round(x, 3) for x in shares]}
print(json.dumps(res), flush=True); json.dump(res, open(os.path.join(a.out, f"sup_{a.part}{a.tag}_{a.view}.json"), "w"))
