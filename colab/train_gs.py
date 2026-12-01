#!/usr/bin/env python3
"""3DGS trainer on gsplat (core API only): masked loss, per-(frame,lens) affine colour, MCMC budget, antialiased.

Data dir: scene.json + images/ + masks/ (+ points.npy). scene.json:
  {"frames": [{"image": "L1C/086_001349.jpg", "mask": "L1C/086_001349.jpg.png", "w": 1440, "h": 1440,
               "K": [fx, fy, cx, cy], "w2c": [[4x4]], "app": int, "holdout": bool}, ...],
   "points": "points.npy"}   points.npy: float32 [N, 6] xyz rgb(0..1)
Usage: train_gs.py DATA OUT [--steps 30000] [--cap 1500000] [--down 2] [--bench 0] [--resume]
"""
import argparse
import json
import math
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from gsplat.exporter import export_splats
from gsplat.strategy import MCMCStrategy

cv2.setNumThreads(1)
ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("out")
ap.add_argument("--steps", type=int, default=30000)
ap.add_argument("--cap", type=int, default=1_500_000)
ap.add_argument("--down", type=int, default=2)
ap.add_argument("--sh", type=int, default=3)
ap.add_argument("--ssim", type=float, default=0.2)
ap.add_argument("--workers", type=int, default=0)
ap.add_argument("--bench", type=int, default=0, help="only time this many steps at full budget, then exit")
ap.add_argument("--ckpt_every", type=int, default=5000)
ap.add_argument("--log_every", type=int, default=100)
ap.add_argument("--resume", action="store_true")
ap.add_argument("--app_reg", type=float, default=1e-2)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--mask_dir", default="masks_train")
ap.add_argument("--image_dir", default="images")
ap.add_argument("--pts_max_knn", type=float, default=0.5, help="drop init points whose 3-NN rms distance exceeds this (scene units)")
ap.add_argument("--pts_max_dist", type=float, default=2.0, help="drop init points farther than this x max camera radius from the camera centroid")
ap.add_argument("--init_scale_max", type=float, default=0.05, help="clamp initial gaussian scale (scene units)")
ap.add_argument("--normalize", type=int, default=1, help="train in normalized coords (camera centroid at 0, median camera radius 1)")
ap.add_argument("--only", default="", help="comma list of substrings; train only on frames whose image matches (debug)")
ap.add_argument("--strategy", default="mcmc", choices=["mcmc", "default"])
ap.add_argument("--max_scale", type=float, default=0.0, help="clamp gaussian scales to this (normalized scene units; 0 = off)")
ap.add_argument("--max_scale_m", type=float, default=0.0, help="clamp gaussian scales to this many metres (overrides --max_scale)")
ap.add_argument("--diag_every", type=int, default=0, help="save a GT|render strip of 3 fixed train views every N steps")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.manual_seed(a.seed)
np.random.seed(a.seed)
dev = "cuda"
LOG = open(os.path.join(a.out, "train.log"), "a")


def log(*x):
    s = " ".join(str(v) for v in x)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


scene = json.load(open(os.path.join(a.data, "scene.json")))
frames = scene["frames"]
train_ids = [i for i, f in enumerate(frames) if not f.get("holdout")]
test_ids = [i for i, f in enumerate(frames) if f.get("holdout")]
if a.only:
    train_ids = [i for i in train_ids if any(o in frames[i]["image"] for o in a.only.split(","))]
    test_ids = [i for i in test_ids if any(o in frames[i]["image"] for o in a.only.split(","))]
n_app = max(f["app"] for f in frames) + 1
log(f"frames {len(frames)} train {len(train_ids)} test {len(test_ids)} app groups {n_app} down {a.down}")


class DS(torch.utils.data.Dataset):
    def __init__(self, ids):
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        i = self.ids[k]
        f = frames[i]
        im = cv2.imread(os.path.join(a.data, a.image_dir, f["image"]))[..., ::-1]
        m = cv2.imread(os.path.join(a.data, a.mask_dir, f["mask"]), 0)
        if a.down > 1:
            im = cv2.resize(im, (f["w"] // a.down, f["h"] // a.down), interpolation=cv2.INTER_AREA)
            m = cv2.resize(m, (f["w"] // a.down, f["h"] // a.down), interpolation=cv2.INTER_NEAREST)
        fx, fy, cx, cy = [v / a.down for v in f["K"]]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32)
        return {"img": torch.from_numpy(np.ascontiguousarray(im)), "mask": torch.from_numpy(m > 127),
                "K": torch.from_numpy(K), "w2c": torch.tensor(f["w2c"], dtype=torch.float32),
                "app": f["app"], "idx": i}


def loader(ids, shuffle):
    nw = a.workers or min(8, max(1, (os.cpu_count() or 2) - 1))
    return torch.utils.data.DataLoader(DS(ids), batch_size=1, shuffle=shuffle, num_workers=nw,
                                       persistent_workers=shuffle, pin_memory=True, drop_last=False)


# ---------------- init ----------------
C0 = 0.28209479177387814
pts = np.load(os.path.join(a.data, scene.get("points", "points.npy"))).astype(np.float32)
centres = np.array([-np.array(f["w2c"])[:3, :3].T @ np.array(f["w2c"])[:3, 3] for f in frames])
NORM_C = centres.mean(0)
cam_r = np.linalg.norm(centres - NORM_C, axis=1)
NORM_S = float(1.0 / np.median(cam_r)) if a.normalize else 1.0
if not a.normalize:
    NORM_C = np.zeros(3)
# drop far outliers (distance) before KNN filtering
keep = np.linalg.norm(pts[:, :3] - centres.mean(0), axis=1) < a.pts_max_dist * cam_r.max() + 1e-6
pts = pts[keep]
for f in frames:  # world -> normalized: x' = s (x - c);  t' = s (t + R c)
    W = np.array(f["w2c"], dtype=np.float64)
    W[:3, 3] = NORM_S * (W[:3, 3] + W[:3, :3] @ NORM_C)
    f["w2c"] = W.tolist()
pts[:, :3] = NORM_S * (pts[:, :3] - NORM_C)
centres = NORM_S * (centres - NORM_C)
scene_scale = float(np.linalg.norm(centres - centres.mean(0), axis=1).max() * 1.1)
log(f"points {len(pts)} (dist-filtered from {len(keep)}) scene_scale {scene_scale:.3f} norm_s {NORM_S:.4f}")


def knn_dist(x, k=4):
    x = torch.from_numpy(x).to(dev)
    chunk = max(1, int(4e8 // len(x)))  # cdist block <= ~1.6 GB
    out = torch.empty(len(x), device=dev)
    for s in range(0, len(x), chunk):
        d = torch.cdist(x[s:s + chunk], x)
        out[s:s + chunk] = d.topk(k, largest=False).values[:, 1:].pow(2).mean(1).sqrt()
    return out


def init_params(xyz, rgb, d=None):
    N = len(xyz)
    if d is None:
        d = knn_dist(xyz).clamp_min(1e-4)
    d = d.clamp_max(a.init_scale_max * NORM_S / 0.1)
    params = {
        "means": torch.from_numpy(xyz).to(dev),
        "scales": torch.log(d * 0.1)[:, None].repeat(1, 3),  # MCMC preset init_scale 0.1
        "quats": F.normalize(torch.randn(N, 4, device=dev), dim=-1),
        "opacities": torch.logit(torch.full((N,), 0.5, device=dev)),
        "sh0": ((torch.from_numpy(rgb).to(dev) - 0.5) / C0)[:, None, :],
        "shN": torch.zeros(N, (a.sh + 1) ** 2 - 1, 3, device=dev),
    }
    return torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in params.items()})


xyz, rgb = pts[:, :3], pts[:, 3:6]
dk = knn_dist(xyz)
ok = (dk < a.pts_max_knn * NORM_S).cpu().numpy()
xyz, rgb = xyz[ok], rgb[ok]
log(f"init points after knn filter {ok.sum()} / {len(ok)}")
if a.bench:
    reps = int(math.ceil(a.cap / len(xyz)))
    xyz = np.concatenate([xyz + np.random.randn(*xyz.shape).astype(np.float32) * 0.01 * (r > 0) for r in range(reps)])[:a.cap]
    rgb = np.concatenate([rgb] * reps)[:a.cap]
splats = init_params(xyz, rgb, None if a.bench else dk[torch.from_numpy(ok).to(dev)].clamp_min(1e-4))
lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
optim = {k: torch.optim.Adam([{"params": splats[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in splats}
sched = torch.optim.lr_scheduler.ExponentialLR(optim["means"], gamma=0.01 ** (1.0 / a.steps))
app_A = torch.nn.Parameter(torch.eye(3, device=dev)[None].repeat(n_app, 1, 1))
app_b = torch.nn.Parameter(torch.zeros(n_app, 3, device=dev))
app_opt = torch.optim.Adam([app_A, app_b], lr=1e-3)
if a.strategy == "mcmc":
    strategy = MCMCStrategy(cap_max=a.cap, refine_stop_iter=int(a.steps * 0.83), verbose=False)
else:
    from gsplat.strategy import DefaultStrategy
    strategy = DefaultStrategy(verbose=False, refine_stop_iter=int(a.steps * 0.5))
if a.bench:
    strategy.refine_start_iter = 10 ** 9
strategy.check_sanity(splats, optim)
sstate = strategy.initialize_state()
step0 = 0
ck = os.path.join(a.out, "ckpt.pt")
if a.resume and os.path.exists(ck):
    d = torch.load(ck, map_location=dev)
    for k in splats:
        splats[k] = torch.nn.Parameter(d["splats"][k])
    optim = {k: torch.optim.Adam([{"params": splats[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in splats}
    for k in optim:
        optim[k].load_state_dict(d["optim"][k])
    sched = torch.optim.lr_scheduler.ExponentialLR(optim["means"], gamma=0.01 ** (1.0 / a.steps))
    sched.load_state_dict(d["sched"])
    app_A.data.copy_(d["app_A"])
    app_b.data.copy_(d["app_b"])
    app_opt = torch.optim.Adam([app_A, app_b], lr=1e-3)
    app_opt.load_state_dict(d["app_opt"])
    step0 = d["step"] + 1
    log(f"resumed at step {step0} with {len(splats['means'])} gaussians")


def gauss_win(sz=11, sigma=1.5):
    g = torch.exp(-((torch.arange(sz) - sz // 2) ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).to(dev)
    return (g[:, None] @ g[None, :])[None, None].repeat(3, 1, 1, 1)


WIN = gauss_win()


def ssim(x, y):  # x,y [1,3,H,W] in 0..1
    mu_x = F.conv2d(x, WIN, padding=5, groups=3)
    mu_y = F.conv2d(y, WIN, padding=5, groups=3)
    sxx = F.conv2d(x * x, WIN, padding=5, groups=3) - mu_x ** 2
    syy = F.conv2d(y * y, WIN, padding=5, groups=3) - mu_y ** 2
    sxy = F.conv2d(x * y, WIN, padding=5, groups=3) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mu_x * mu_y + c1) * (2 * sxy + c2) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))).mean()


def render(w2c, K, W, H, sh_deg):
    colors = torch.cat([splats["sh0"], splats["shN"]], 1)
    img, alpha, info = rasterization(
        splats["means"], F.normalize(splats["quats"], dim=-1), torch.exp(splats["scales"]),
        torch.sigmoid(splats["opacities"]), colors, w2c[None], K[None], W, H, sh_degree=sh_deg,
        packed=False, rasterize_mode="antialiased", near_plane=0.01 * NORM_S)
    return img[0], info


def save_ckpt(step):
    torch.save({"step": step, "splats": {k: v.detach() for k, v in splats.items()},
                "optim": {k: o.state_dict() for k, o in optim.items()}, "sched": sched.state_dict(),
                "app_A": app_A.detach(), "app_b": app_b.detach(), "app_opt": app_opt.state_dict(),
                "norm": {"c": NORM_C.tolist(), "s": NORM_S}}, ck + ".tmp")
    os.replace(ck + ".tmp", ck)


DIAG_IDS = [train_ids[i] for i in np.linspace(0, len(train_ids) - 1, 3).astype(int)]


@torch.no_grad()
def diag_strip(step):
    rows = []
    for i in DIAG_IDS:
        b = DS([i])[0]
        gt = b["img"].numpy()
        H, W = gt.shape[:2]
        o, _ = render(b["w2c"].to(dev), b["K"].to(dev), W, H, min(a.sh, step // 1000))
        o = (o.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        rows.append(np.hstack([gt, o]))
    cv2.imwrite(os.path.join(a.out, f"diag_{step:06d}.jpg"), np.vstack(rows)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])


# ---------------- train ----------------
torch.cuda.reset_peak_memory_stats()
dl = loader(train_ids, True)
it = iter(dl)
t0 = time.time()
tlast, slast = t0, step0
n_steps = a.bench if a.bench else a.steps
for step in range(step0, n_steps):
    try:
        b = next(it)
    except StopIteration:
        it = iter(dl)
        b = next(it)
    gt = b["img"][0].to(dev, non_blocking=True).float() / 255.0
    m = b["mask"][0].to(dev, non_blocking=True)
    H, W = gt.shape[:2]
    sh_deg = min(a.sh, step // 1000)
    out, info = render(b["w2c"][0].to(dev), b["K"][0].to(dev), W, H, sh_deg)
    ai = int(b["app"][0])
    out = out @ app_A[ai].T + app_b[ai]
    mf = m[..., None].float()
    blended = out * mf + gt * (1 - mf)  # masked pixels contribute no loss / gradient
    l1 = (torch.abs(blended - gt).sum() / (mf.sum() * 3 + 1))
    ss = 1 - ssim(blended.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
    loss = (1 - a.ssim) * l1 + a.ssim * ss
    if a.strategy == "mcmc":
        loss = loss + 0.01 * torch.sigmoid(splats["opacities"]).mean() + 0.01 * torch.exp(splats["scales"]).mean()
    loss = loss + a.app_reg * ((app_A[ai] - torch.eye(3, device=dev)).pow(2).mean() + app_b[ai].pow(2).mean())
    strategy.step_pre_backward(splats, optim, sstate, step, info)
    loss.backward()
    for o in optim.values():
        o.step()
        o.zero_grad(set_to_none=True)
    app_opt.step()
    app_opt.zero_grad(set_to_none=True)
    if a.max_scale_m > 0 and step == step0:
        a.max_scale = a.max_scale_m * NORM_S
    if a.max_scale > 0:
        with torch.no_grad():
            splats["scales"].data.clamp_(max=math.log(a.max_scale))
    sched.step()
    if a.strategy == "mcmc":
        strategy.step_post_backward(splats, optim, sstate, step, info, lr=sched.get_last_lr()[0])
    else:
        strategy.step_post_backward(splats, optim, sstate, step, info, packed=False)
    if (step + 1) % a.log_every == 0 or step == n_steps - 1:
        torch.cuda.synchronize()
        now = time.time()
        with torch.no_grad():
            mse = ((out.clamp(0, 1) - gt) ** 2 * mf).sum() / (mf.sum() * 3 + 1)
            psnr = -10 * math.log10(max(float(mse), 1e-10))
            smax = torch.exp(splats["scales"]).max(1).values
            sq = torch.quantile(smax[torch.randperm(len(smax), device=dev)[:200000]], torch.tensor([0.5, 0.99], device=dev)).tolist()
            sbig = int((smax > 0.1).sum())
        log(f"step {step + 1} loss {loss.item():.4f} psnr {psnr:.2f} n_gs {len(splats['means'])} "
            f"scale q50 {sq[0]:.4f} q99 {sq[1]:.3f} n>0.1 {sbig} "
            f"it/s {(step + 1 - slast) / (now - tlast):.2f} mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G "
            f"elapsed {now - t0:.0f}s")
        tlast, slast = now, step + 1
    if a.diag_every and ((step + 1) % a.diag_every == 0 or step == 0):
        diag_strip(step + 1)
    if not a.bench and ((step + 1) % a.ckpt_every == 0 or step == n_steps - 1):
        save_ckpt(step)

if a.bench:
    log("BENCH_DONE")
    raise SystemExit

# ---------------- export + eval ----------------
with torch.no_grad():
    c_t = torch.tensor(NORM_C, dtype=torch.float32, device=dev)
    export_splats(splats["means"] / NORM_S + c_t, splats["scales"] - math.log(NORM_S), F.normalize(splats["quats"], dim=-1),
                  splats["opacities"], splats["sh0"], splats["shN"], format="ply", save_to=os.path.join(a.out, "splat.ply"))
    log("exported splat.ply")
    res = []
    try:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        lp = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(dev)
    except Exception as e:  # noqa: BLE001
        lp = None
        log("no LPIPS:", e)
    for b in loader(test_ids, False):
        gt = b["img"][0].to(dev).float() / 255.0
        m = b["mask"][0].to(dev)
        H, W = gt.shape[:2]
        out, _ = render(b["w2c"][0].to(dev), b["K"][0].to(dev), W, H, a.sh)
        out = out.clamp(0, 1)
        mf = m[..., None].float()
        mse = ((out - gt) ** 2 * mf).sum() / (mf.sum() * 3 + 1)
        bl = out * mf + gt * (1 - mf)
        mse0 = (((out - gt) * mf) ** 2).mean()  # official-trainer style: masked pixels zero in both, full-image mean
        r = {"idx": int(b["idx"][0]), "psnr": -10 * math.log10(max(float(mse), 1e-10)),
             "psnr0": -10 * math.log10(max(float(mse0), 1e-10)),
             "ssim": float(ssim(bl.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))}
        if lp is not None:
            r["lpips"] = float(lp(bl.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
        res.append(r)
    summ = {k: float(np.mean([r[k] for r in res])) for k in ("psnr", "psnr0", "ssim", "lpips") if res and k in res[0]}
    json.dump({"summary": summ, "per_image": res, "n_gs": len(splats["means"]), "steps": a.steps,
               "train_time_s": time.time() - t0}, open(os.path.join(a.out, "eval.json"), "w"), indent=1)
    log("EVAL", json.dumps(summ))
log("TRAIN_DONE")
