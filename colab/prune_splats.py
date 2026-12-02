"""Floater pruning by training-view contribution (LightGaussian-style importance), on the GPU.

For every (subsampled) training view, render a constant 1-channel feature and backprop the masked image sum:
d(sum_p mask_p * render_p) / d(feature_i) = sum over unmasked pixels of gaussian i's blending weight (alpha * T).
Gaussians whose best single-view contribution stays below a threshold are not supported by any training image:
floaters, junk behind masks (where people were), or invisible clutter. Pruning thresholds are chosen on holdout PSNR.

usage: python prune_splats.py DATA CKPT OUT_DIR [--every 3] [--thr 0.5,1,2,4,8]
  DATA: scene dir (scene.json, images/, masks_train/); CKPT: official simple_trainer ckpt (training coords,
  TOYO_NORM=scale must match training). Writes OUT_DIR/importance.pt, prune_eval.json, pruned_<thr>.ply.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref"))
os.environ.setdefault("TOYO_NORM", "scale")
from datasets.colmap import Dataset, Parser  # noqa: E402
from gsplat import rasterization  # noqa: E402
from gsplat import export_splats  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("ckpt")
ap.add_argument("out")
ap.add_argument("--factor", type=int, default=2)
ap.add_argument("--every", type=int, default=3)
ap.add_argument("--thr", default="0.25,0.5,1,2,4,8")
ap.add_argument("--keep_n", default="", help="also keep the top N by importance (max and sum), e.g. 1200000,900000; writes keep_<rank>_<N>.pt")
ap.add_argument("--no_ply", action="store_true", help="skip pruned_<thr>.ply exports")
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


def cam(d):
    return torch.linalg.inv(d["camtoworld"].to(dev))[None], d["K"].to(dev)[None], d["image"].shape[1], d["image"].shape[0]


imp_max = torch.zeros(N, device=dev)
imp_sum = torch.zeros(N, device=dev)
idx = list(range(0, len(train), a.every))
for n, i in enumerate(idx):
    d = train[i]
    vm, K, W, H = cam(d)
    feat = torch.ones(N, 1, device=dev, requires_grad=True)
    out, _, _ = rasterization(means, quats, scales, opac, feat, vm, K, W, H, sh_degree=None, rasterize_mode="antialiased",
                              near_plane=0.01, packed=False)
    m = d["mask"].to(dev).float()
    (out[0, ..., 0] * m).sum().backward()
    g = feat.grad[:, 0].detach()
    imp_max = torch.maximum(imp_max, g)
    imp_sum += g
    if n % 200 == 0:
        print(f"importance {n}/{len(idx)}", flush=True)
torch.save({"max": imp_max.cpu(), "sum": imp_sum.cpu(), "every": a.every}, os.path.join(a.out, "importance.pt"))


@torch.no_grad()
def psnr_val(keep):
    ps = []
    for i in range(len(val)):
        d = val[i]
        vm, K, W, H = cam(d)
        out, _, _ = rasterization(means[keep], quats[keep], scales[keep], opac[keep], colors_sh[keep], vm, K, W, H,
                                  sh_degree=sh_deg, rasterize_mode="antialiased", near_plane=0.01, packed=False)
        m = d["mask"].to(dev)
        gt = d["image"].to(dev) / 255.0
        r = out[0].clamp(0, 1) * m[..., None]
        mse = ((r - gt) ** 2).mean()  # masked pixels are 0 in both (same convention as the official eval)
        ps.append(float(-10 * torch.log10(mse)))
    return float(np.mean(ps))


res = {"N": N, "views_used": len(idx), "base_psnr": psnr_val(torch.ones(N, dtype=torch.bool, device=dev))}
print("base", res["base_psnr"], flush=True)
res["thr"] = {}
if a.keep_n:
    res["keep_n"] = {}
    for rank, imp in (("max", imp_max), ("sum", imp_sum)):
        order = torch.argsort(imp, descending=True)
        for k in [int(x) for x in a.keep_n.split(",")]:
            keep = torch.zeros(N, dtype=torch.bool, device=dev); keep[order[:k]] = True
            p = psnr_val(keep); res["keep_n"][f"{rank}_{k}"] = {"kept": k, "psnr": p}
            torch.save(keep.cpu(), os.path.join(a.out, f"keep_{rank}_{k}.pt"))
            print(f"top {k} by {rank}: psnr {p:.3f}", flush=True)
for t in [float(x) for x in a.thr.split(",") if x]:
    keep = imp_max >= t
    p = psnr_val(keep)
    res["thr"][str(t)] = {"kept": int(keep.sum()), "frac_pruned": float(1 - keep.float().mean()), "psnr": p}
    print(f"thr {t}: keep {int(keep.sum())} ({float(keep.float().mean())*100:.1f}%) psnr {p:.3f}", flush=True)
    if a.no_ply:
        continue
    export_splats(means[keep], scales=sp["scales"][keep], quats=sp["quats"][keep], opacities=sp["opacities"][keep],
                  sh0=sp["sh0"][keep], shN=sp["shN"][keep], format="ply", save_to=os.path.join(a.out, f"pruned_{t}.ply"))
json.dump(res, open(os.path.join(a.out, "prune_eval.json"), "w"), indent=1)
print("PRUNE_DONE")
