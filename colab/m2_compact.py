#!/usr/bin/env python3
"""Retrain one part without huge Gaussians, so that it can be merged (GPU, gsplat).

Each part fills its large plain surfaces (ceilings, floors) with a few thousand huge, metres-wide Gaussians behind a thin
layer of small ones. In a merge those volumes fog every other part's space, and no choice of opacities fixes both: a
huge Gaussian kept fogs the others, one removed leaves dark holes in its own ceiling (m2_surgery nobig: f1d 25.6 -> 18.9
dB). Here the part drops every Gaussian larger than --cap and trains on its own views with densification, all scales
capped, until its small Gaussians carry those surfaces themselves.
  - Merged frame (metres); the result is written back in the part's own coordinates (same sim3 as before).
  - Loss as in m2_tune: 0.8 L1 + 0.2 D-SSIM on kept pixels, random background, alpha -> 0 on sky pixels,
    interior views ignore blown-out pixels. --batch views per step (single-view Adam steps random-walk opacities).
  - gsplat DefaultStrategy (clone/split by view-space gradient, prune by opacity), no opacity resets.
  - Region rules (building axes u, v, z at --angle): Gaussians centred in a --drop box (space another part owns, e.g. the
    exterior inside the 3F rooms) or outside every --keep box are removed at the start and after every refinement.
Usage: m2_compact.py CONFIG.json PART OUT_DIR [--steps 12000] [--cap 1.0] [--ply START.ply] [--drop=u0,u1,v0,v1,z0,z1 ...]
       -> OUT_DIR/PART.ply, compact.json
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy
from gsplat.strategy.ops import remove as gs_remove

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, write_ply, transform_gaussians, transform_w2c  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config"); ap.add_argument("part"); ap.add_argument("out")
ap.add_argument("--steps", type=int, default=12000)
ap.add_argument("--cap", type=float, default=1.0, help="largest Gaussian axis (m), dropped at the start and clamped after")
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--refine_until", type=float, default=0.7, help="densify during this fraction of the run")
ap.add_argument("--grow_grad2d", type=float, default=0.0002)
ap.add_argument("--lr_means", type=float, default=1e-4, help="metres; decays x0.01")
ap.add_argument("--sat", type=float, default=0.96)
ap.add_argument("--lam_sky", type=float, default=0.1)
ap.add_argument("--eval_every", type=int, default=3000)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--ply", default="", help="start from this PLY (the part's own coordinates, as the config's ply)")
ap.add_argument("--drop", action="append", default=[], help="u0,u1,v0,v1,z0,z1 box (building axes) the part may not fill; repeat per box, written --drop=BOX (boxes start with a minus sign)")
ap.add_argument("--keep", action="append", default=[], help="if given, the part may only fill these boxes (--keep=BOX, repeat)")
ap.add_argument("--angle", type=float, default=24.0)
a = ap.parse_args()
dev = "cuda"; os.makedirs(a.out, exist_ok=True); torch.manual_seed(0)
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
P = {p["name"]: p for p in json.load(open(a.config))["parts"]}; p = P[a.part]; S3 = np.array(p["sim3"], np.float64)
interior = not p.get("exterior")
hd, _, A = read_ply(a.ply or p["ply"]); A = transform_gaussians(A, S3)
_th = math.radians(a.angle); RB = np.array([[math.cos(_th), math.sin(_th), 0], [-math.sin(_th), math.cos(_th), 0], [0, 0, 1]])
DROP = [np.array(list(map(float, b.split(",")))) for b in a.drop]; KEEP = [np.array(list(map(float, b.split(",")))) for b in a.keep]


def outside_rules(X):  # merged-frame centres (N,3) -> bool: not allowed for this part
    U = X @ RB.T; inb = lambda B: np.all((U >= B[0::2]) & (U <= B[1::2]), 1); bad = np.zeros(len(X), bool)
    for B in DROP: bad |= inb(B)
    if KEEP: bad |= ~np.any([inb(B) for B in KEEP], 0)
    return bad


if DROP or KEEP:
    bad = outside_rules(A[:, :3]); log("region rules: removed at start", int(bad.sum())); A = A[~bad]
big = np.exp(A[:, 52:55]).max(1) > a.cap
log(a.part, "Gaussians", len(A), "dropped larger than", a.cap, "m:", int(big.sum())); A = A[~big]
T = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
params = torch.nn.ParameterDict({
    "means": T(A[:, 0:3]), "scales": T(A[:, 52:55]), "quats": T(A[:, 55:59]), "opacities": T(A[:, 51]),
    "sh0": T(A[:, 3:6])[:, None], "shN": T(A[:, 6:51]).reshape(-1, 3, 15).transpose(1, 2).contiguous()})
LR = {"means": a.lr_means, "scales": 5e-3, "quats": 1e-3, "opacities": 2.5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
opt = {n: torch.optim.Adam([params[n]], lr=LR[n] * math.sqrt(a.batch), eps=1e-15) for n in params}
strategy = DefaultStrategy(refine_start_iter=200, refine_stop_iter=int(a.refine_until * a.steps), refine_every=100,
                           reset_every=10 ** 9, grow_grad2d=a.grow_grad2d, prune_opa=0.005)
strategy.check_sanity(params, opt); state = strategy.initialize_state(scene_scale=1.0)
CAP = math.log(a.cap)

md = "masks_seg" if os.path.exists(os.path.join(p["data"], "masks_seg", "_sheet.jpg")) else "masks_train"
train, hold = [], []
for f in json.load(open(os.path.join(p["data"], "scene.json")))["frames"]:
    e = (os.path.join(p["data"], "images", f["image"]), os.path.join(p["data"], md, f["mask"]), transform_w2c(f["w2c"], S3),
         f["K"], f["w"], f["h"])
    (hold if f.get("holdout") else train).append(e)
log("train views", len(train), "holdout", len(hold), "mask dir", md)


class DS(torch.utils.data.Dataset):
    def __len__(self): return 10 ** 9
    def __getitem__(self, i):
        j = np.random.randint(len(train)); ip, mp = train[j][:2]
        return j, torch.from_numpy(np.asarray(Image.open(ip).convert("RGB")).copy()), \
            torch.from_numpy(np.asarray(Image.open(mp).convert("L")).copy())


dl = iter(torch.utils.data.DataLoader(DS(), batch_size=None, num_workers=a.workers, prefetch_factor=4, persistent_workers=True,
                                      worker_init_fn=lambda i: np.random.seed(2000 + i + int(time.time()) % 1000)))
g = torch.exp(-(torch.arange(11, device=dev) - 5) ** 2 / 4.5); g = g / g.sum(); WIN = (g[:, None] * g[None]).expand(3, 1, 11, 11).contiguous()


def ssim_map(x, y):
    x, y = x[None], y[None]; c = lambda z: F.conv2d(z, WIN, padding=5, groups=3)
    mx, my = c(x), c(y); sxx = c(x * x) - mx ** 2; syy = c(y * y) - my ** 2; sxy = c(x * y) - mx * my
    return ((2 * mx * my + 1e-4) * (2 * sxy + 9e-4) / ((mx ** 2 + my ** 2 + 1e-4) * (sxx + syy + 9e-4)))[0].mean(0)


def split_mask(m, gt):  # as m2_tune.split_mask
    sky = (m > 127) & (m <= 250); keep = m > 250 if sky.any() else m > 127
    if sky.any(): keep = keep & ~(F.max_pool2d(sky[None, None].float(), 33, 1, 16)[0, 0] > 0)
    if interior and a.sat > 0:
        keep = keep & ~(F.max_pool2d((gt.min(-1).values > a.sat)[None, None].float(), 11, 1, 5)[0, 0] > 0)
    return keep, sky


def render(W, Kp, w, h):
    fx, fy, cx, cy = Kp; Km = T([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])[None]
    img, al, info = rasterization(params["means"], F.normalize(params["quats"], dim=1), torch.exp(params["scales"]),
                                  torch.sigmoid(params["opacities"]), torch.cat([params["sh0"], params["shN"]], 1),
                                  T(W)[None], Km, w, h, sh_degree=3, packed=False, absgrad=strategy.absgrad)
    return img[0], al[0, ..., 0], info


def evaluate(tag):
    ps, pc = [], []
    for ip, mp, W, Kp, w, h in hold[::4]:
        gt = T(np.asarray(Image.open(ip).convert("RGB"), np.float32) / 255)
        valid, _ = split_mask(torch.tensor(np.asarray(Image.open(mp).convert("L")), device=dev), gt)
        with torch.no_grad(): pr = render(W, Kp, w, h)[0].clamp(0, 1)
        ps.append(float(-10 * torch.log10(((pr - gt) ** 2)[valid].mean())))
        X = torch.cat([pr[valid], torch.ones_like(pr[valid][:, :1])], 1); Wc = torch.linalg.lstsq(X, gt[valid]).solution
        pc.append(float(-10 * torch.log10(((torch.clamp(X @ Wc, 0, 1) - gt[valid]) ** 2).mean())))
    r = {"n": len(ps), "psnr": round(float(np.mean(ps)), 3), "psnr_cc": round(float(np.mean(pc)), 3), "gaussians": len(params["means"]),
         "max_scale": round(float(torch.exp(params["scales"]).max()), 3)}
    log("EVAL", tag, json.dumps(r)); return r


def save():
    with torch.no_grad():
        X = torch.cat([params["means"], params["sh0"][:, 0], params["shN"].transpose(1, 2).reshape(-1, 45), params["opacities"][:, None],
                       params["scales"], F.normalize(params["quats"], dim=1)], 1).cpu().numpy()
    X = transform_gaussians(X, np.linalg.inv(S3))  # back to the part's own coordinates
    f = os.path.join(a.out, a.part + ".ply"); write_ply(f + ".tmp", hd, X); os.replace(f + ".tmp", f)


hist = {"start": evaluate("start")}; t0 = time.time(); run = {"l1": 0.0, "n": 0}
for step in range(a.steps):
    fr = step / a.steps
    for gr in opt["means"].param_groups: gr["lr"] = a.lr_means * math.sqrt(a.batch) * 0.01 ** fr
    infos = []
    for _ in range(a.batch):
        j, im, m = next(dl); ip, mp, W, Kp, w, h = train[j]
        gt = im.to(dev).float() / 255; keep, sky = split_mask(m.to(dev), gt)
        img, al, info = render(W, Kp, w, h)
        strategy.step_pre_backward(params, opt, state, step, info)
        pr = img + (1 - al[..., None]) * torch.rand(3, device=dev)
        kf = keep.float()[..., None]; nk = kf.sum().clamp(min=1)
        l1 = ((pr - gt).abs() * kf).sum() / (3 * nk)
        loss = 0.8 * l1 + 0.2 * (1 - (ssim_map(pr.permute(2, 0, 1), gt.permute(2, 0, 1)) * kf[..., 0]).sum() / nk)
        if sky.any(): loss = loss + a.lam_sky * al[sky].mean()
        (loss / a.batch).backward(); infos.append(info); run["l1"] += float(l1); run["n"] += 1
    for o in opt.values(): o.step(); o.zero_grad(set_to_none=True)
    for info in infos[:-1]:  # densification statistics from every view of the step; refine (once) with the last
        strategy._update_state(params, state, info, packed=False)
    strategy.step_post_backward(params, opt, state, step, infos[-1], packed=False)
    with torch.no_grad(): params["scales"].clamp_(max=CAP)
    if (DROP or KEEP) and (step + 1) % 100 == 0:  # new Gaussians from clone/split may land in forbidden space
        bad = outside_rules(params["means"].detach().cpu().numpy())
        if bad.any(): gs_remove(params=params, optimizers=opt, state=state, mask=torch.from_numpy(bad).to(dev))
    if (step + 1) % 500 == 0:
        el = time.time() - t0
        log(f"step {step + 1}/{a.steps} l1 {run['l1'] / run['n']:.4f} n {len(params['means'])} eta {el / (step + 1) * (a.steps - step - 1) / 60:.0f} min")
        run = {"l1": 0.0, "n": 0}
    if (step + 1) % a.eval_every == 0 and step + 1 < a.steps:
        hist[str(step + 1)] = evaluate(step + 1); save()
hist["final"] = evaluate("final"); save(); hist["args"] = vars(a)
json.dump(hist, open(os.path.join(a.out, "compact_" + a.part + ".json"), "w"), indent=1)
log("COMPACT_DONE", a.part)
