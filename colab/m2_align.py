#!/usr/bin/env python3
"""Alignment check between parts: depth map against depth map in the same views (merged frame).

For every part k, every n-th training frame (all 10 views, low resolution): render k's depth and every other part j's depth.
Where both are opaque surfaces and agree within 0.3 m, r = depth_j - depth_k is the misalignment along the ray. A sharp
peak at 0 means aligned; an offset or a slope of r over position (fit r ~ a + b.x + c.y + d.z on the 3D points, in the
direction of the viewing ray) means a shift or a rotation between the parts.
Usage: m2_align.py CONFIG.json OUT [--stride 20] [--res 360]  -> OUT/align.json
"""
import argparse, json, os, sys
import numpy as np, torch
from PIL import Image
from gsplat import rasterization

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, transform_gaussians, transform_w2c  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("out")
ap.add_argument("--stride", type=int, default=20); ap.add_argument("--res", type=int, default=360)
ap.add_argument("--near", type=float, default=1.5, help="use a view for pair (j, k) only if a j camera is this close (m)")
a = ap.parse_args()
cfg = json.load(open(a.config)); P = cfg["parts"]; K = len(P); dev = "cuda"
t = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
G = []
for p in P:
    A = transform_gaussians(read_ply(p["ply"])[2], p["sim3"])
    G.append({"means": t(A[:, 0:3]), "quats": t(A[:, 55:59]), "scales": torch.exp(t(A[:, 52:55])),
              "opac": torch.sigmoid(t(A[:, 51])), "rgb": torch.clamp(0.5 + 0.28209479 * t(A[:, 3:6]), 0, 1)})


def depth(g, W, Km, n):
    img, al, _ = rasterization(g["means"], g["quats"], g["scales"], g["opac"], g["rgb"], t(W)[None], t(Km)[None], n, n,
                               render_mode="RGB+ED", near_plane=0.05)
    return img[0, ..., 3], al[0, ..., 0]


# camera centres per part (merged frame): only views taken near another part's cameras show what both parts saw.
# (Every part is opaque everywhere through its large background Gaussians, so "both opaque" alone selects nothing.)
from scipy.spatial import cKDTree
cams = []
for p in P:
    C = []
    for f in json.load(open(os.path.join(p["data"], "scene.json")))["frames"]:
        W = transform_w2c(f["w2c"], p["sim3"]); C.append(-W[:3, :3].T @ W[:3, 3])
    cams.append(cKDTree(np.array(C)))
samples = {}
for k, p in enumerate(P):
    fr = [f for f in json.load(open(os.path.join(p["data"], "scene.json")))["frames"] if not f.get("holdout")]
    keys = sorted({f["frame_key"] for f in fr})[::a.stride]; ks = set(keys)
    for f in fr:
        if f["frame_key"] not in ks: continue
        s = a.res / f["w"]; W = transform_w2c(f["w2c"], p["sim3"]); fx, fy, cx, cy = (v * s for v in f["K"])
        Km = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        m = np.asarray(Image.open(os.path.join(p["data"], "masks_train", f["mask"])).convert("L").resize((a.res, a.res), Image.NEAREST))
        with torch.no_grad():
            Dk, Ak = depth(G[k], W, Km, a.res)
            ok = (Ak > 0.95) & (t(m) > 127)
            vv, uu = torch.meshgrid(torch.arange(a.res, device=dev), torch.arange(a.res, device=dev), indexing="ij")
            Wt = t(W); Rcw, tcw = Wt[:3, :3], Wt[:3, 3]
            rc = torch.stack([(uu - cx) / fx, (vv - cy) / fy, torch.ones_like(Dk)], -1)       # camera ray with z = 1
            Xw = ((rc * Dk[..., None]) - tcw) @ Rcw                                            # world points of k's surface
            du = torch.zeros_like(Xw); dv = torch.zeros_like(Xw)
            du[:, 1:-1] = Xw[:, 2:] - Xw[:, :-2]; dv[1:-1] = Xw[2:] - Xw[:-2]
            nrm = torch.nn.functional.normalize(torch.cross(du, dv, dim=-1), dim=-1)
            dw = torch.nn.functional.normalize(rc, dim=-1) @ Rcw                               # unit world ray per pixel
            cosz = 1 / rc.norm(dim=-1)                                                         # range -> z factor
            dn = (dw * nrm).sum(-1)
            # smooth surfaces only: neighbouring points closer than 10 % of the depth, not seen at a grazing angle
            smooth = (du.norm(dim=-1) < 0.1 * Dk) & (dv.norm(dim=-1) < 0.1 * Dk) & (dn.abs() > 0.3)
            ck = -W[:3, :3].T @ W[:3, 3]
            for j in range(K):
                if j == k or cams[j].query(ck)[0] > a.near: continue
                Dj, Aj = depth(G[j], W, Km, a.res)
                sel = ok & smooth & (Aj > 0.95) & ((Dj - Dk).abs() < 0.3)
                if sel.sum() < 50: continue
                r = (Dj - Dk)[sel]
                pick = torch.randperm(len(r), device=dev)[:400]
                # r = (delta . n) / (dw . n) * cosz for a small motion delta(X) of j relative to k
                samples.setdefault((j, k), []).append(torch.cat([Xw[sel][pick], r[pick, None], nrm[sel][pick],
                                                                 (cosz[sel] / dn[sel])[pick, None]], 1).cpu())
    print(p["name"], "done", flush=True)

names = [p["name"] for p in P]; res = {}
for (j, k), L in samples.items():
    S = torch.cat(L).numpy(); r = S[:, 3]
    e = {"n": int(len(r)), "within_2cm": float(np.mean(np.abs(r) < 0.02)), "within_5cm": float(np.mean(np.abs(r) < 0.05)),
         "median": float(np.median(r)), "p25": float(np.percentile(r, 25)), "p75": float(np.percentile(r, 75))}
    # rigid misalignment of j relative to k, small motion delta(X) = dt + dw x X:  r = g * n . delta(X),  g = cosz / (ray . n)
    c = S[np.abs(r) < 0.1]
    if len(c) > 500:
        X0 = c[:, :3].mean(0); X, rr, n, g = c[:, :3] - X0, c[:, 3], c[:, 4:7], c[:, 7]
        M = g[:, None] * np.c_[n, np.cross(X, n)]                   # n . (dw x X) = dw . (X x n)
        sol, *_ = np.linalg.lstsq(M, rr, rcond=None)
        e["shift_m"] = [round(float(v), 4) for v in sol[:3]]; e["rot_deg"] = [round(float(np.degrees(v)), 3) for v in sol[3:]]
        e["centre"] = [round(float(v), 2) for v in X0]
        e["resid_med_before"] = float(np.median(np.abs(rr))); e["resid_med_after"] = float(np.median(np.abs(rr - M @ sol)))
    res[f"{names[j]} vs {names[k]}"] = e
    print(f"{names[j]} vs {names[k]}", json.dumps(e), flush=True)
json.dump(res, open(os.path.join(a.out, "align.json"), "w"), indent=1)
