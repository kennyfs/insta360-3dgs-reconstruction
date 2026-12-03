#!/usr/bin/env python3
"""Which part draws what in a merged model's view: GT | merged | the viewed part's own Gaussians only | every other
part's Gaussians only (on black) | other parts' share of the merged pixels, split into huge (> 1 m) Gaussians (red) and compact ones (green).
Merged Gaussians are traced to their part by position (works for merges that kept means fixed: carve, opacity-only tune).
Usage: m2_decomp.py CONFIG.json MERGED.ply PART OUTDIR [n views] [seed] [view suffix]  -> OUTDIR/dec_PART*.jpg, stats on stdout
"""
import json, os, sys
import numpy as np, torch
from PIL import Image
from gsplat import rasterization
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, transform_gaussians, transform_w2c  # noqa: E402
cfg = json.load(open(sys.argv[1])); P = cfg["parts"]; names = [p["name"] for p in P]
k0 = names.index(sys.argv[3]); out = sys.argv[4]; os.makedirs(out, exist_ok=True)
nv = int(sys.argv[5]) if len(sys.argv) > 5 else 3; seed = int(sys.argv[6]) if len(sys.argv) > 6 else 7
vs = sys.argv[7] if len(sys.argv) > 7 else ""; dev = "cuda"
key = lambda M: np.round(M.astype(np.float64) * 1e4).astype(np.int64) @ np.array([1, 1 << 21, 1 << 42], np.int64)
src_k, src_p = [], []
for k, p in enumerate(P):
    src_k.append(key(transform_gaussians(read_ply(p["ply"])[2], p["sim3"])[:, 0:3])); src_p.append(np.full(len(src_k[-1]), k))
src_k = np.concatenate(src_k); src_p = np.concatenate(src_p); o = np.argsort(src_k); src_k, src_p = src_k[o], src_p[o]
A = read_ply(sys.argv[2])[2]; km = key(A[:, 0:3]); i = np.clip(np.searchsorted(src_k, km), 0, len(src_k) - 1)
ok = src_k[i] == km; pid = np.where(ok, src_p[i], -1)
print("traced", float(ok.mean()), {names[k]: int((pid == k).sum()) for k in range(len(P))}, flush=True)
t = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
G = {"means": t(A[:, 0:3]), "quats": t(A[:, 55:59]), "scales": torch.exp(t(A[:, 52:55])), "opac": torch.sigmoid(t(A[:, 51])),
     "sh": torch.cat([t(A[:, 3:6])[:, None], t(A[:, 6:51]).reshape(-1, 3, 15).transpose(1, 2)], 1)}
PID = torch.tensor(pid, device=dev); big = G["scales"].max(1).values > 1.0
p = P[k0]
fr = [f for f in json.load(open(os.path.join(p["data"], "scene.json")))["frames"] if f.get("holdout") and f["view"].endswith(vs)]
rng = np.random.default_rng(seed)


def R(sel, W, Km, col=None):
    c = G["sh"][sel] if col is None else col[sel]
    im, al, _ = rasterization(G["means"][sel], G["quats"][sel], G["scales"][sel], G["opac"][sel], c, t(W)[None], Km, 720, 720,
                              sh_degree=3 if col is None else None)
    return im[0].clamp(0, 1), al[0, ..., 0]


for n, f in enumerate(rng.choice(fr, nv, replace=False)):
    W = transform_w2c(f["w2c"], p["sim3"]); fx, fy, cx, cy = (v / 2 for v in f["K"]); Km = t([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])[None]
    gt = t(np.asarray(Image.open(os.path.join(p["data"], "images", f["image"])).convert("RGB").resize((720, 720)), np.float32) / 255)
    with torch.no_grad():
        full, _ = R(PID >= -1, W, Km); own, a_own = R(PID == k0, W, Km); oth, a_oth = R(PID != k0, W, Km)
        # other parts' coverage drawn in front of / behind the own part: render other parts with colour = (big, compact, 0)
        oth_m = (PID != k0).float()
        col = torch.stack([big.float() * oth_m, (~big).float() * oth_m, torch.zeros_like(oth_m)], 1)
        bc, _ = R(PID >= -1, W, Km, col)  # how much of the merged pixel other parts' Gaussians make up (red huge, green compact)
        st = {"own_alpha": round(float(a_own.mean()), 3), "other_alpha": round(float(a_oth.mean()), 3),
              "other_visible": round(float(bc.sum(-1).mean()), 3)}
        for j in range(len(P)):
            if j == k0: continue
            _, aj = R(PID == j, W, Km); st[names[j]] = round(float(aj.mean()), 3)
            cj = torch.stack([big.float() * (PID == j).float(), (~big).float() * (PID == j).float(), torch.zeros_like(oth_m)], 1)
            bj, _ = R(PID >= -1, W, Km, cj); st[names[j] + "_vis_big"] = round(float(bj[..., 0].mean()), 3)
            st[names[j] + "_vis_small"] = round(float(bj[..., 1].mean()), 3)
    print(n, f["image"], json.dumps(st), flush=True)
    Image.fromarray((torch.cat([gt, full, own, oth, bc], 1).cpu().numpy() * 255).astype(np.uint8)).save(
        os.path.join(out, f"dec_{p['name']}{vs}_{n}.jpg"), quality=85)
