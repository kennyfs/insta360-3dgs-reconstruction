#!/usr/bin/env python3
"""Render a few training views from ckpt and save GT|render|render+affine side by side. Usage: diag_render.py DATA CKPT OUT.jpg"""
import json, math, math, os, sys
import cv2, numpy as np, torch, torch.nn.functional as F
from gsplat import rasterization
D, CK, OUT = sys.argv[1:4]
sc = json.load(open(os.path.join(D, "scene.json")))
ck = torch.load(CK, map_location="cuda")
sp = dict(ck["splats"])
if "norm" in ck:  # trained in normalized coords -> back to scene coords
    _s = float(ck["norm"]["s"]); _c = torch.tensor(ck["norm"]["c"], dtype=torch.float32, device=sp["means"].device)
    sp["means"] = sp["means"] / _s + _c
    sp["scales"] = sp["scales"] - math.log(_s); A, b = ck["app_A"], ck["app_b"]
print("step", ck["step"], "n", len(sp["means"]), "opac mean", torch.sigmoid(sp["opacities"]).mean().item(),
      "scale median", torch.exp(sp["scales"]).median().item(), "app_A dev", (A - torch.eye(3, device="cuda")).abs().mean().item())
fr = [f for f in sc["frames"] if not f["holdout"]]
rng = np.random.default_rng(0)
rows = []
for i in rng.choice(len(fr), 6, replace=False):
    f = fr[i]
    gt = cv2.imread(os.path.join(D, "images", f["image"]))
    gt = cv2.resize(gt, (720, 720), interpolation=cv2.INTER_AREA)
    fx, fy, cx, cy = [v / 2 for v in f["K"]]
    K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device="cuda")[None]
    w2c = torch.tensor(f["w2c"], dtype=torch.float32, device="cuda")[None]
    with torch.no_grad():
        img, _, _ = rasterization(sp["means"], F.normalize(sp["quats"], dim=-1), torch.exp(sp["scales"]), torch.sigmoid(sp["opacities"]),
                                  torch.cat([sp["sh0"], sp["shN"]], 1), w2c, K, 720, 720, sh_degree=3, packed=False, rasterize_mode="antialiased", near_plane=0.01)
        o = img[0].clamp(0, 1)
        oa = (o @ A[f["app"]].T + b[f["app"]]).clamp(0, 1)
    r = lambda x: (x.cpu().numpy()[..., ::-1] * 255).astype(np.uint8)
    row = np.hstack([gt, r(o), r(oa)])
    cv2.putText(row, f["image"], (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    rows.append(cv2.resize(row, (1080, 360)))
cv2.imwrite(OUT, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
print("wrote", OUT)
