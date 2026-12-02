#!/usr/bin/env python3
"""Which part spoils which: holdout PSNR of each part in its own carved Gaussians alone, then with each other part added.

Usage: m2_attrib.py CONFIG.json OUT  (OUT holds merge2's scene.ply and carve.json; writes attrib.json and attrib_*.jpg)
"""
import json, os, sys
import numpy as np, torch
from PIL import Image
from gsplat import rasterization

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, transform_w2c  # noqa: E402

cfg = json.load(open(sys.argv[1])); out = sys.argv[2]; P = cfg["parts"]; K = len(P); dev = "cuda"
carve = json.load(open(os.path.join(out, "carve.json")))["parts"]
n_k = [carve[p["name"]]["kept"] for p in P]; off = np.cumsum([0] + n_k)
A = read_ply(os.path.join(out, "scene.ply"))[2]
assert len(A) == off[-1], (len(A), off[-1])
t = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
G = {"means": t(A[:, 0:3]), "quats": t(A[:, 55:59]), "scales": torch.exp(t(A[:, 52:55])), "opac": torch.sigmoid(t(A[:, 51])),
     "sh": torch.cat([t(A[:, 3:6])[:, None], t(A[:, 6:51]).reshape(-1, 3, 15).transpose(1, 2)], 1)}
del A
pid = torch.cat([torch.full((n,), k, device=dev) for k, n in enumerate(n_k)])


def render(sel, W, Km, w, h):
    img, al, _ = rasterization(G["means"][sel], G["quats"][sel], G["scales"][sel], G["opac"][sel], G["sh"][sel],
                               torch.tensor(W, dtype=torch.float32, device=dev)[None], t(Km)[None], w, h, sh_degree=3)
    return img[0].clamp(0, 1)


res = {}
for k, p in enumerate(P):
    frames = json.load(open(os.path.join(p["data"], "scene.json")))["frames"]
    ho = [f for f in frames if f.get("holdout")][::4]
    sets = [("own", pid == k)] + [(f"+{P[j]['name']}", (pid == k) | (pid == j)) for j in range(K) if j != k] + [("all", pid >= 0)]
    acc = {n: [] for n, _ in sets}; worst = []
    for fr in ho:
        gt = t(np.asarray(Image.open(os.path.join(p["data"], "images", fr["image"])).convert("RGB"), np.float32) / 255)
        m = np.asarray(Image.open(os.path.join(p["data"], p.get("mask_dir", "masks_train"), fr["mask"])).convert("L"))
        valid = t(m) > 127
        W = transform_w2c(fr["w2c"], p["sim3"]); fx, fy, cx, cy = fr["K"]
        Km = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        imgs = {}
        with torch.no_grad():
            for n, sel in sets:
                pr = render(sel, W, Km, fr["w"], fr["h"]); imgs[n] = pr
                acc[n].append(float(-10 * torch.log10(((pr - gt) ** 2)[valid].mean())))
        worst.append((acc["own"][-1] - acc["all"][-1], fr["image"], torch.cat([gt, imgs["own"], imgs["all"]], 1).cpu().numpy()))
        worst.sort(key=lambda x: -x[0]); worst = worst[:4]
    res[p["name"]] = {n: round(float(np.mean(v)), 3) for n, v in acc.items()} | {"n": len(ho)}
    print(p["name"], res[p["name"]], flush=True)
    for i, (dl, nm, im) in enumerate(worst):
        Image.fromarray((im[::2, ::2] * 255).astype(np.uint8)).save(os.path.join(out, f"attrib_{p['name']}_{i}.jpg"), quality=85)
        res[p["name"]][f"worst{i}"] = [nm, round(dl, 2)]
json.dump(res, open(os.path.join(out, "attrib.json"), "w"), indent=1)
