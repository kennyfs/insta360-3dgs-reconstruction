#!/usr/bin/env python3
"""Library benchmark: how much of the library's interior other parts draw, in merged models.

The library (m0c08) stands apart from every other part, so a good merge draws its interior from its own Gaussians only.
Volume: the two-storey block with the spiral stairs, one box per storey (--boxes), aligned with the building's walls.
Measures: other parts' Gaussians with their centre in the boxes (count, opacity, opacity x area shares), and view_other:
in the library's holdout views, on pixels whose surface (library alone, small Gaussians only) lies in the boxes, the share
of the merged picture drawn by other parts. Writes box.png (top view and two elevations in building axes) to check the boxes.
Usage: m2_box.py CONFIG.json OUT_DIR [NAME=MERGED.ply ...] [--part m0c08]
"""
import argparse, json, os, sys
import numpy as np
from scipy.spatial import cKDTree
import torch
from PIL import Image
from gsplat import rasterization
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, transform_gaussians, transform_w2c  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("out"); ap.add_argument("models", nargs="*")
ap.add_argument("--part", default="m0c08"); ap.add_argument("--region", default="-102,-92,-68,-58")
ap.add_argument("--boxes", default="1F:-117.9,-112.0,-15.8,-12.0,-3.1,-1.0;2F:-117.9,-112.0,-15.8,-12.0,-0.3,1.3",
                help="boxes in building axes (u, v along the walls, z up): 'name:u0,u1,v0,v1,z0,z1;...'. The default, checked "
                "by eye on box.png, is the spiral-stair block, one box per storey, 0.3-0.5 m inside its walls and floors. "
                "An empty value derives boxes from the library cameras in --region (split at --split in height) instead")
ap.add_argument("--plot_only", action="store_true")
ap.add_argument("--split", type=float, default=-1.0); ap.add_argument("--every", type=int, default=4, help="holdout views: every n-th")
ap.add_argument("--below", type=float, default=1.0); ap.add_argument("--above", type=float, default=0.3)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
P = json.load(open(a.config))["parts"]; names = [p["name"] for p in P]; k0 = names.index(a.part)
cams = []
for p in P:
    C = [(lambda W: -W[:3, :3].T @ W[:3, 3])(transform_w2c(f["w2c"], p["sim3"]))
         for f in json.load(open(os.path.join(p["data"], "scene.json")))["frames"]]
    cams.append(np.array(C))
src = [transform_gaussians(read_ply(p["ply"])[2], p["sim3"]) for p in P]
# building orientation: the horizontal angle at which the library's opaque, small Gaussians (walls) pile up into the
# sharpest peaks along both axes
Wp = src[k0][(1 / (1 + np.exp(-src[k0][:, 51])) > 0.5) & (np.exp(src[k0][:, 52:55]).max(1) < 0.1), :2]
def peakiness(th):
    c, s_ = np.cos(th), np.sin(th); e = 0
    for v in (Wp @ [c, s_], Wp @ [-s_, c]):
        h = np.histogram(v, bins=np.arange(v.min(), v.max() + 0.1, 0.1))[0] + 1e-9; h = h / h.sum(); e += (h * np.log(h)).sum()
    return e
TH = max(np.radians(np.arange(0, 90, 0.25)), key=peakiness)
R2 = np.array([[np.cos(TH), np.sin(TH)], [-np.sin(TH), np.cos(TH)]])  # merged xy -> building axes (u, v)
rot = lambda X: np.c_[X[:, :2] @ R2.T, X[:, 2]]
# the block: library cameras inside --region (merged x0,x1,y0,y1), split into storeys at --split (z); per storey a box in
# building axes over its cameras (2nd-98th percentile), --below under and --above over them
x0, x1, y0, y1 = map(float, a.region.split(","))
Ck = cams[k0]; blk = Ck[(Ck[:, 0] > x0) & (Ck[:, 0] < x1) & (Ck[:, 1] > y0) & (Ck[:, 1] < y1)]
BOX = []
for name, sel in (("1F", blk[:, 2] < a.split), ("2F", blk[:, 2] >= a.split)):
    U = rot(blk[sel]); lo_ = np.percentile(U, 2, 0); hi_ = np.percentile(U, 98, 0)
    lo_[2] = U[:, 2].min() - a.below; hi_[2] = U[:, 2].max() + a.above; BOX.append((name, lo_, hi_, int(sel.sum())))
if a.boxes:
    BOX = []
    for b in a.boxes.split(";"):
        nm, v = b.split(":"); u0, u1, v0, v1, z0, z1 = map(float, v.split(","))
        BOX.append((nm, np.array([u0, v0, z0]), np.array([u1, v1, z1]), 0))
inbox = lambda X: np.any([np.all((rot(X) >= lo_) & (rot(X) <= hi_), 1) for _, lo_, hi_, _ in BOX], 0)
lo = np.min([b[1] for b in BOX], 0); hi = np.max([b[2] for b in BOX], 0)
print("building angle", round(float(np.degrees(TH)), 2), "deg", flush=True)
for name, lo_, hi_, n in BOX: print(f"box {name}: {n} cameras, size (u, v, z) {(hi_ - lo_).round(2).tolist()}, z {lo_[2]:.2f}..{hi_[2]:.2f}", flush=True)
for k, n in enumerate(names):
    print(f"  {n}: cameras in box {int(inbox(cams[k]).sum())}/{len(cams[k])}, own Gaussians in box {int(inbox(src[k][:, :3]).sum())}", flush=True)
# three projections in building axes (u, v horizontal along the walls)
fig, ax = plt.subplots(1, 3, figsize=(24, 8)); cmap = plt.get_cmap("tab10")
M = rot(src[k0][:, :3]); near = np.all((M >= lo - 6) & (M <= hi + 6), 1); M = M[near][::10]
for i, (u, v) in enumerate(((0, 1), (0, 2), (1, 2))):
    ax[i].scatter(M[:, u], M[:, v], s=0.2, c="0.6", label=f"{a.part} Gaussians")
    for k, n in enumerate(names):
        C = rot(cams[k]); c_near = np.all((C >= lo - 6) & (C <= hi + 6), 1)
        if c_near.any(): ax[i].scatter(C[c_near][::3, u], C[c_near][::3, v], s=2, color=cmap(k), label=f"{n} cameras")
    for j, (name, lo_, hi_, _) in enumerate(BOX):
        ax[i].plot([lo_[u], hi_[u], hi_[u], lo_[u], lo_[u]], [lo_[v], lo_[v], hi_[v], hi_[v], lo_[v]], "-", color=("k", "m")[j], lw=2, label=f"box {name}")
    ax[i].set_xlabel("uvz"[u]); ax[i].set_ylabel("uvz"[v]); ax[i].set_aspect("equal"); ax[i].set_title(("top view", "elevation u-z", "elevation v-z")[i])
ax[0].legend(markerscale=6, fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(a.out, "box.png"), dpi=80)
if a.plot_only: sys.exit(0)
# view measure: in the library's holdout views, pixels whose surface (library alone, compact Gaussians only, so the huge
# background ones do not pull the depth back) lies inside the volume; there, the share of the merged picture that other
# parts' Gaussians draw. Pixels looking out of the windows do not count.
dev = "cuda"; tt = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
pk = P[k0]; Ak = src[k0]; small = np.exp(Ak[:, 52:55]).max(1) < 1.0
Gk = [tt(Ak[small, 0:3]), tt(Ak[small, 55:59]), torch.exp(tt(Ak[small, 52:55])), torch.sigmoid(tt(Ak[small, 51]))]
VIEWS = []
for f in [f for f in json.load(open(os.path.join(pk["data"], "scene.json")))["frames"] if f.get("holdout")][::a.every]:
    W = transform_w2c(f["w2c"], pk["sim3"]); s_ = 720 / f["w"]; fx, fy, cx, cy = (v * s_ for v in f["K"])
    Km = tt([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])[None]
    with torch.no_grad():
        im, al, _ = rasterization(*Gk, torch.ones(len(Gk[0]), 3, device=dev), tt(W)[None], Km, 720, 720, render_mode="RGB+ED", far_plane=60)
    D = im[0, ..., 3]; vv, uu = torch.meshgrid(torch.arange(720, device=dev), torch.arange(720, device=dev), indexing="ij")
    rc = torch.stack([(uu - cx) / fx, (vv - cy) / fy, torch.ones_like(D)], -1)
    Xw = ((rc * D[..., None]) - tt(W)[:3, 3]) @ tt(W)[:3, :3]
    ok = (al[0, ..., 0] > 0.9).cpu().numpy().ravel() & inbox(Xw.reshape(-1, 3).cpu().numpy())
    VIEWS.append((W, Km, torch.tensor(ok.reshape(720, 720), device=dev)))
print("view measure:", len(VIEWS), "views, inside-volume pixels", round(float(np.mean([v[2].float().mean().item() for v in VIEWS])), 3), flush=True)


def view_share(A, pid):
    G = [tt(A[:, 0:3]), tt(A[:, 55:59]), torch.exp(tt(A[:, 52:55])), torch.sigmoid(tt(A[:, 51]))]
    oth = torch.tensor(pid != k0, device=dev, dtype=torch.float32); col = torch.stack([oth, torch.ones_like(oth), torch.zeros_like(oth)], 1)
    num = den = 0.0
    for W, Km, ok in VIEWS:
        with torch.no_grad(): im, _, _ = rasterization(*G, col, tt(W)[None], Km, 720, 720)
        num += float(im[0, ..., 0][ok].sum()); den += float(im[0, ..., 1][ok].sum())
    del G; torch.cuda.empty_cache(); return round(num / max(den, 1e-9), 4)


# benchmark
key = np.concatenate([s[:, :3] for s in src]); spid = np.concatenate([np.full(len(s), k) for k, s in enumerate(src)])
tree = cKDTree(key); res = {"box": [lo.tolist(), hi.tolist()]}
w_of = lambda A: 1 / (1 + np.exp(-A[:, 51])) * np.sort(np.exp(A[:, 52:55]), 1)[:, 1:].prod(1)  # opacity x area
for spec in [f"alone={a.part}"] + a.models:
    name, path = spec.split("=", 1)
    if path == a.part: A = src[k0]; pid = np.full(len(A), k0)  # (alone: view share 0 by construction)
    else:
        A = read_ply(path)[2]; d, i = tree.query(A[:, :3], workers=8); pid = np.where(d < 1e-3, spid[i], -1)
    # a Gaussian counts when its centre is in the volume
    m = inbox(A[:, :3])
    oth = m & (pid != k0); w = w_of(A)
    r = {"n_in": int(m.sum()), "other_n": int(oth.sum()), "other_n_frac": round(float(oth.sum() / max(m.sum(), 1)), 4),
         "other_opac_frac": round(float((1 / (1 + np.exp(-A[oth, 51]))).sum() / max((1 / (1 + np.exp(-A[m, 51]))).sum(), 1e-9)), 4),
         "other_w_frac": round(float(w[oth].sum() / max(w[m].sum(), 1e-9)), 4),
         "by_part": {names[k]: int((m & (pid == k)).sum()) for k in range(len(P)) if k != k0}}
    r["view_other"] = view_share(A, pid)
    res[name] = r; print(name, json.dumps(r), flush=True)
json.dump(res, open(os.path.join(a.out, "box.json"), "w"), indent=1)
