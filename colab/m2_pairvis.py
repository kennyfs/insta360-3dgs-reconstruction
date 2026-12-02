#!/usr/bin/env python3
"""Side-by-side renders of two parts from the same view (merged frame), plus their depth difference, for eyeballing
alignment.  Usage: m2_pairvis.py CONFIG.json OUTDIR VIEWPART OTHERPART [n views]"""
import json, os, sys
import numpy as np, torch
from PIL import Image
from gsplat import rasterization
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, transform_gaussians, transform_w2c  # noqa: E402
cfg = json.load(open(sys.argv[1])); out = sys.argv[2]; P = {p["name"]: p for p in cfg["parts"]}
k, j = P[sys.argv[3]], P[sys.argv[4]]; nv = int(sys.argv[5]) if len(sys.argv) > 5 else 6; dev = "cuda"
t = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
def load(p):
    A = transform_gaussians(read_ply(p["ply"])[2], p["sim3"])
    return {"means": t(A[:, 0:3]), "quats": t(A[:, 55:59]), "scales": torch.exp(t(A[:, 52:55])), "opac": torch.sigmoid(t(A[:, 51])),
            "sh": torch.cat([t(A[:, 3:6])[:, None], t(A[:, 6:51]).reshape(-1, 3, 15).transpose(1, 2)], 1),
            "rgb": torch.clamp(0.5 + 0.28209479 * t(A[:, 3:6]), 0, 1)}
Gk, Gj = load(k), load(j)
def rend(g, W, Km, n):
    im, al, _ = rasterization(g["means"], g["quats"], g["scales"], g["opac"], g["sh"], t(W)[None], t(Km)[None], n, n, sh_degree=3)
    d, _, _ = rasterization(g["means"], g["quats"], g["scales"], g["opac"], g["rgb"], t(W)[None], t(Km)[None], n, n, render_mode="RGB+ED")
    return im[0].clamp(0, 1), d[0, ..., 3], al[0, ..., 0]
fr = [f for f in json.load(open(os.path.join(k["data"], "scene.json")))["frames"] if f.get("holdout") and f["view"].endswith("C")]
rng = np.random.default_rng(1); best = []
n = 480; s = n / 1440
for f in rng.choice(fr, min(60, len(fr)), replace=False):
    W = transform_w2c(f["w2c"], k["sim3"]); fx, fy, cx, cy = (v * s for v in f["K"]); Km = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    with torch.no_grad():
        ik, dk, ak = rend(Gk, W, Km, n); ij, dj, aj = rend(Gj, W, Km, n)
    both = (ak > 0.95) & (aj > 0.95)
    if both.float().mean() < 0.3: continue
    r = (dj - dk); diff = torch.clamp(r / 0.3, -1, 1)
    dv = torch.stack([diff.clamp(min=0), torch.zeros_like(diff), (-diff).clamp(min=0)], -1) * both[..., None]
    gt = t(np.asarray(Image.open(os.path.join(k["data"], "images", f["image"])).convert("RGB").resize((n, n)), np.float32) / 255)
    best.append((float(both.float().mean()), f["image"], torch.cat([gt, ik, ij, dv], 1).cpu().numpy(),
                 float(((r.abs() < 0.05) & both).sum() / both.sum())))
best.sort(key=lambda x: -x[0])
for i, (cov, nm, im, w5) in enumerate(best[:nv]):
    Image.fromarray((im * 255).astype(np.uint8)).save(os.path.join(out, f"pair_{sys.argv[3]}_{sys.argv[4]}_{i}.jpg"), quality=85)
    print(i, nm, round(cov, 2), "within5cm", round(w5, 3))
