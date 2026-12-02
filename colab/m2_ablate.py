#!/usr/bin/env python3
"""How much each carve rule costs a part in its own holdout views (part alone, merged frame).

Usage: m2_ablate.py CONFIG.json OUT [carve args as in merge2.py: --dup_ratio]  (OUT holds stats.pt; writes ablate.json)
"""
import json, os, sys
import numpy as np, torch
from PIL import Image
from gsplat import rasterization

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, transform_gaussians, transform_w2c  # noqa: E402

cfg = json.load(open(sys.argv[1])); out = sys.argv[2]; P = cfg["parts"]; K = len(P); dev = "cuda"
S = torch.load(os.path.join(out, "stats.pt")); n_k = S["n_k"]; N = sum(n_k); off = np.cumsum([0] + n_k)
pid = np.concatenate([np.full(n, k) for k, n in enumerate(n_k)])
vis, pas, agr, sky = (S[x].numpy() for x in ("vis", "pass", "agree", "sky"))
dpas, dagr, dvis = (S[x].numpy() for x in ("d_pass", "d_agree", "d_vis"))
own = lambda X: X[np.arange(N), pid]
own_vis, own_d = own(vis), own(dvis)
other = np.ones((N, K), bool); other[np.arange(N), pid] = False
R = {"unseen": own_vis == 0,
     "sky": ((sky >= 2) & (sky >= 0.25 * np.maximum(vis, 1))).any(1),
     "through": (other & (pas >= 2) & (pas >= 0.5 * (pas + agr)) & (dpas < own_d[:, None])).any(1),
     "dup": (other & (agr >= 2) & (agr >= 0.5 * (pas + agr)) & (dagr < 0.7 * own_d[:, None])).any(1)}
R["all"] = R["unseen"] | R["sky"] | R["through"] | R["dup"]
t = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
res = {}
for k, p in enumerate(P):
    A = transform_gaussians(read_ply(p["ply"])[2], p["sim3"])
    assert len(A) == n_k[k]
    G = {"means": t(A[:, 0:3]), "quats": t(A[:, 55:59]), "scales": torch.exp(t(A[:, 52:55])), "opac": torch.sigmoid(t(A[:, 51])),
         "sh": torch.cat([t(A[:, 3:6])[:, None], t(A[:, 6:51]).reshape(-1, 3, 15).transpose(1, 2)], 1)}
    sl = slice(off[k], off[k + 1])
    sets = [("full", torch.ones(len(A), dtype=torch.bool, device=dev))] + \
           [(f"-{r}", torch.tensor(~R[r][sl], device=dev)) for r in ("unseen", "sky", "through", "dup", "all")]
    info = {f"n-{r}": int(R[r][sl].sum()) for r in R}
    for r in R:  # what the dropped Gaussians look like: summed visual weight (opacity * area) share
        m = R[r][sl]; sc = np.exp(A[:, 52:55]); area = np.sort(sc, 1)[:, 1:].prod(1); op = 1 / (1 + np.exp(-A[:, 51]))
        info[f"w-{r}"] = round(float((op * area)[m].sum() / (op * area).sum()), 4)
    frames = json.load(open(os.path.join(p["data"], "scene.json")))["frames"]
    ho = [f for f in frames if f.get("holdout")][::4]
    acc = {n: [] for n, _ in sets}
    for fr in ho:
        gt = t(np.asarray(Image.open(os.path.join(p["data"], "images", fr["image"])).convert("RGB"), np.float32) / 255)
        m = np.asarray(Image.open(os.path.join(p["data"], p.get("mask_dir", "masks_train"), fr["mask"])).convert("L"))
        valid = t(m) > 127
        W = transform_w2c(fr["w2c"], p["sim3"]); fx, fy, cx, cy = fr["K"]
        Km = t(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]))[None]
        with torch.no_grad():
            for n, sel in sets:
                img, _, _ = rasterization(G["means"][sel], G["quats"][sel], G["scales"][sel], G["opac"][sel], G["sh"][sel],
                                          t(W)[None], Km, fr["w"], fr["h"], sh_degree=3)
                acc[n].append(float(-10 * torch.log10(((img[0].clamp(0, 1) - gt) ** 2)[valid].mean())))
    res[p["name"]] = {n: round(float(np.mean(v)), 3) for n, v in acc.items()} | info
    print(p["name"], res[p["name"]], flush=True)
    del G; torch.cuda.empty_cache()
json.dump(res, open(os.path.join(out, "ablate.json"), "w"), indent=1)
