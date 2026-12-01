"""Remove static people from a trained splat by multi-view voting, plus floater pruning, on the GPU.

Problem: a visitor who sits still is seen in hundreds of training views. Masks cover them only where the 2D detector
found them; every view that missed them (far away, half hidden, low CLIP score) teaches the splat a person.
Voting in 3D: for each training view, backprop a constant 2-channel render through
  channel 0 x keep-pixels  (vote png == 255: unmasked training pixels)
  channel 1 x person-pixels (vote png == 128: dilated real-person instances)
so grad[:, 0] / grad[:, 1] = how much each gaussian is seen on clean vs person pixels in that view.
A gaussian whose total person share P / (P + U) is high was a person in most views that saw it: delete it.
U's per-view maximum is the floater importance of prune_splats.py (same convention, every --every-th view).

usage: python person_vote.py DATA CKPT OUT [--every 2] [--frac 0.3,0.4,0.5,0.6] [--imp_thr 2]
                             [--probe "x,y,z,r;..." (scene coords, metres)]
  DATA needs scene.json, images/, masks_train/ and masks_vote/ (scripts/person_masks2.py --mode compose --vote_dir).
  --rule count (default): each view casts one vote (person if the gaussian's weight there is mostly on person pixels),
  so near views, where the photographer hides the floor, do not dominate. --rule weight: summed weights.
  Writes OUT/vote.pt, OUT/vote_eval.json, OUT/probe_views.json, OUT/keep_<frac>.pt (bool, len N).
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref"))
os.environ.setdefault("TOYO_NORM", "scale")
from datasets.colmap import Dataset, Parser  # noqa: E402
from gsplat import rasterization  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("ckpt")
ap.add_argument("out")
ap.add_argument("--factor", type=int, default=2)
ap.add_argument("--every", type=int, default=2)
ap.add_argument("--frac", default="0.3,0.4,0.5,0.6")
ap.add_argument("--min_p", type=float, default=1.0, help="min summed person weight for a person label")
ap.add_argument("--imp_thr", type=float, default=2.0, help="floater threshold on max single-view clean weight (0=off)")
ap.add_argument("--probe", default="")
ap.add_argument("--rule", default="count", choices=["count", "weight"])
ap.add_argument("--min_view_w", type=float, default=0.5, help="count rule: min weight for a view to vote")
ap.add_argument("--min_votes", type=float, default=3, help="count rule: min person votes")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda"
parser = Parser(a.data, factor=a.factor, normalize=True)
train = Dataset(parser, split="train")
val = Dataset(parser, split="val")
sp = {k: v.to(dev) for k, v in torch.load(a.ckpt, map_location=dev, weights_only=False)["splats"].items()}
N = len(sp["means"])
means, quats = sp["means"], torch.nn.functional.normalize(sp["quats"], dim=-1)
scales, opac = torch.exp(sp["scales"]), torch.sigmoid(sp["opacities"])
colors_sh = torch.cat([sp["sh0"], sp["shN"]], 1)
sh_deg = int(math.isqrt(colors_sh.shape[1]) - 1)
T = np.array(parser.transform)
s_norm = float(np.cbrt(np.linalg.det(T[:3, :3])))

probes = []
for q in [x for x in a.probe.split(";") if x.strip()]:
    x, y, z, r = [float(t) for t in q.split(",")]
    pt = torch.tensor((T @ np.array([x, y, z, 1.0]))[:3], dtype=torch.float32, device=dev)
    sel = (means - pt).norm(dim=1) < r * s_norm
    probes.append({"xyz": [x, y, z], "r": r, "sel": sel, "n": int(sel.sum()), "views": []})
    print(f"probe {x},{y},{z} r{r}: {int(sel.sum())} gaussians", flush=True)


def cam(d):
    return torch.linalg.inv(d["camtoworld"].to(dev))[None], d["K"].to(dev)[None], d["image"].shape[1], d["image"].shape[0]


U = torch.zeros(N, device=dev)
P = torch.zeros(N, device=dev)
Vu = torch.zeros(N, device=dev)  # one vote per view: which pixel class dominates this gaussian's weight in that view
Vp = torch.zeros(N, device=dev)
Umax = torch.zeros(N, device=dev)
idx = list(range(0, len(train), a.every))
for n, i in enumerate(idx):
    d = train[i]
    vm, K, W, H = cam(d)
    f = parser.frames[train.indices[i]]
    vote = cv2.imread(os.path.join(a.data, "masks_vote", f["mask"]), 0)
    vote = cv2.resize(vote, (W, H), interpolation=cv2.INTER_NEAREST)
    keep = torch.from_numpy(vote == 255).to(dev).float()
    pers = torch.from_numpy(vote == 128).to(dev).float()
    feat = torch.ones(N, 2, device=dev, requires_grad=True)
    out, _, _ = rasterization(means, quats, scales, opac, feat, vm, K, W, H, sh_degree=None, rasterize_mode="antialiased",
                              near_plane=0.01, packed=False)
    ((out[0, ..., 0] * keep).sum() + (out[0, ..., 1] * pers).sum()).backward()
    g = feat.grad.detach()
    U += g[:, 0]
    P += g[:, 1]
    seen = (g[:, 0] + g[:, 1]) > a.min_view_w
    Vp += (seen & (g[:, 1] > g[:, 0])).float()
    Vu += (seen & (g[:, 1] <= g[:, 0])).float()
    Umax = torch.maximum(Umax, g[:, 0])
    for pr in probes:
        u, p = float(g[pr["sel"], 0].sum()), float(g[pr["sel"], 1].sum())
        if u + p > 1:
            pr["views"].append({"image": f["image"], "u": round(u, 1), "p": round(p, 1)})
    if n % 200 == 0:
        print(f"vote {n}/{len(idx)}", flush=True)
torch.save({"U": U.cpu(), "P": P.cpu(), "Umax": Umax.cpu(), "Vu": Vu.cpu(), "Vp": Vp.cpu(), "every": a.every},
           os.path.join(a.out, "vote.pt"))
if a.rule == "weight":
    frac, enough = P / (P + U + 1e-6), P >= a.min_p
else:  # "count": share of views (each view one vote) in which the gaussian is mostly on person pixels
    frac, enough = Vp / (Vp + Vu + 1e-6), Vp >= a.min_votes


@torch.no_grad()
def psnr_val(keep):
    ps = []
    for i in range(len(val)):
        d = val[i]
        vm, K, W, H = cam(d)
        out, _, _ = rasterization(means[keep], quats[keep], scales[keep], opac[keep], colors_sh[keep], vm, K, W, H,
                                  sh_degree=sh_deg, rasterize_mode="antialiased", near_plane=0.01, packed=False)
        m = d["mask"].to(dev)
        r = out[0].clamp(0, 1) * m[..., None]
        ps.append(float(-10 * torch.log10(((r - d["image"].to(dev) / 255.0) ** 2).mean())))
    return float(np.mean(ps))


flo = Umax >= a.imp_thr if a.imp_thr > 0 else torch.ones(N, dtype=torch.bool, device=dev)
res = {"N": N, "views_used": len(idx), "base_psnr": psnr_val(torch.ones(N, dtype=torch.bool, device=dev)),
       "floater_only": {"kept": int(flo.sum())}, "frac": {}}
res["floater_only"]["psnr"] = psnr_val(flo)
print("base", res["base_psnr"], "floater-pruned", res["floater_only"], flush=True)
for t in [float(x) for x in a.frac.split(",")]:
    person = (frac >= t) & enough
    keep = flo & ~person
    r = {"person": int(person.sum()), "person_and_kept_by_floater_rule": int((person & flo).sum()), "kept": int(keep.sum()),
         "psnr": psnr_val(keep), "probes": [float((person[pr["sel"]]).float().mean()) if pr["n"] else None for pr in probes]}
    res["frac"][str(t)] = r
    torch.save(keep.cpu(), os.path.join(a.out, f"keep_{t}.pt"))
    print(f"frac {t}: {r}", flush=True)
json.dump(res, open(os.path.join(a.out, "vote_eval.json"), "w"), indent=1)
json.dump([{k: v for k, v in pr.items() if k != "sel"} | {"views": sorted(pr["views"], key=lambda x: -x["u"])[:80]}
           for pr in probes], open(os.path.join(a.out, "probe_views.json"), "w"), indent=1)
print("VOTE_DONE")
