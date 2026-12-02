#!/usr/bin/env python3
"""Holdout views of one part: ground truth | the part alone (moved) | a merged model, at half size, for eyeballing.
Usage: m2_cmp.py CONFIG.json MERGED.ply PART OUTDIR [n views] [seed]"""
import json, os, sys
import numpy as np, torch
from PIL import Image
from gsplat import rasterization
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, transform_gaussians, transform_w2c  # noqa: E402
cfg = json.load(open(sys.argv[1])); P = {p["name"]: p for p in cfg["parts"]}; p = P[sys.argv[3]]; out = sys.argv[4]
nv = int(sys.argv[5]) if len(sys.argv) > 5 else 4; seed = int(sys.argv[6]) if len(sys.argv) > 6 else 0; dev = "cuda"
t = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
def G(A): return {"means": t(A[:, 0:3]), "quats": t(A[:, 55:59]), "scales": torch.exp(t(A[:, 52:55])), "opac": torch.sigmoid(t(A[:, 51])),
                  "sh": torch.cat([t(A[:, 3:6])[:, None], t(A[:, 6:51]).reshape(-1, 3, 15).transpose(1, 2)], 1)}
Ga = G(transform_gaussians(read_ply(p["ply"])[2], p["sim3"])); Gm = G(read_ply(sys.argv[2])[2])
fr = [f for f in json.load(open(os.path.join(p["data"], "scene.json")))["frames"] if f.get("holdout")]
rng = np.random.default_rng(seed); os.makedirs(out, exist_ok=True)
for i, f in enumerate(rng.choice(fr, nv, replace=False)):
    W = transform_w2c(f["w2c"], p["sim3"]); fx, fy, cx, cy = (v / 2 for v in f["K"]); Km = t([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])[None]
    ims = [t(np.asarray(Image.open(os.path.join(p["data"], "images", f["image"])).convert("RGB").resize((720, 720)), np.float32) / 255)]
    with torch.no_grad():
        for g in (Ga, Gm):
            im, _, _ = rasterization(g["means"], g["quats"], g["scales"], g["opac"], g["sh"], t(W)[None], Km, 720, 720, sh_degree=3)
            ims.append(im[0].clamp(0, 1))
    Image.fromarray((torch.cat(ims, 1).cpu().numpy() * 255).astype(np.uint8)).save(os.path.join(out, f"cmp_{p['name']}_{i}.jpg"), quality=85)
    print(i, f["image"])
