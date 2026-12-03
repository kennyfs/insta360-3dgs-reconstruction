#!/usr/bin/env python3
"""Merge 3DGS parts by fine-tuning their union on every part's training views (GPU, gsplat).

Rules that pick Gaussians from evidence (merge2.py carve) cannot tell a floater from a surface seen at a grazing angle,
and each part alone leaves holes that only its own views never showed. Training the union on all views at once fixes
exactly what is wrong in the merged scene: a Gaussian that spoils another part's view gets a gradient from that view.
  - Start: all parts moved into the merged frame, minus the carve rules given in --drop (merge2.py sweep's stats.pt).
  - Loss: 0.8 L1 + 0.2 D-SSIM on mask-kept pixels (masks_seg 255 / masks_train >127), random background so holes
    cannot hide behind a lucky background colour, and alpha -> 0 on sky pixels (masks_seg 192), which the viewer's sky
    sphere draws instead.
  - Holdout views are evaluated as rendered (psnr) and after a fitted colour affine (psnr_cc). (A per-image colour
    affine was left out: with ~84k training images each is seen less than once, so it could not learn.)
  - No densification; Gaussians whose opacity falls below --prune are dropped every --prune_every steps and at the end.
Usage: m2_tune.py CONFIG.json STATS_DIR OUT [--steps 30000] [--drop unseen,sky] [--scale 1]
"""
import argparse, json, os, sys, time, math
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, write_ply, transform_gaussians, transform_w2c  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config"); ap.add_argument("stats"); ap.add_argument("out")
ap.add_argument("--steps", type=int, default=30000)
ap.add_argument("--drop", default="unseen", help="carve rules applied to the start (comma list; '' keeps everything)")
ap.add_argument("--scale", type=int, default=1, help="train at 1/scale resolution")
ap.add_argument("--lr_means", type=float, default=2e-5, help="metres; decays x0.01 over the run")
ap.add_argument("--lr_geo", type=float, default=0.2, help="scale and rotation rates, x 3DGS defaults")
ap.add_argument("--lr_col", type=float, default=0.4, help="colour rates, x 3DGS defaults")
ap.add_argument("--lr_opac", type=float, default=5e-2)
ap.add_argument("--opac_decay", type=float, default=1.0, help="opacity rate falls to this fraction over the run")
ap.add_argument("--batch", type=int, default=1, help="views per optimizer step")
ap.add_argument("--lam_sky", type=float, default=0.1)
ap.add_argument("--sat", type=float, default=0.96, help="interior views: ignore pixels brighter than this in all channels "
                "(blown-out windows say nothing about what is outside; the exterior part shows it); 0 = off")
ap.add_argument("--prune", type=float, default=0.005)
ap.add_argument("--prune_every", type=int, default=3000)
ap.add_argument("--eval_every", type=int, default=10000)
ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--zones", type=int, default=1, help="exterior views ignore pixels that look into the building (see ZONE)")
ap.add_argument("--freeze", type=int, default=0, help="also give exterior views no gradient on interior Gaussians (this also "
                "stops their sky loss from clearing interior parts' floaters just outside the windows, hence off)")
ap.add_argument("--asym", type=int, default=0)
ap.add_argument("--teacher", type=float, default=0.0, help="weight of: in each view, the viewed part's own Gaussians alone "
                "must still render as they did at the start (all pixels, windows included), so the tune removes other parts' "
                "Gaussians instead of thinning a part's own surfaces")
ap.add_argument("--binarize", type=float, default=0.0, help="at the end, Gaussians whose opacity fell below this fraction of "
                "their start opacity are dropped and all others get their start opacity back (no half-faded layers); "
                "writes scene_bin.ply next to scene.ply")
ap.add_argument("--parts", default="", help="merge only these parts (comma list of names; default all): the others are "
                "left out entirely and never carve the kept ones")
ap.add_argument("--densify", type=float, default=0.0, help="grow new Gaussians (gsplat DefaultStrategy: clone/split by view-space "
                "gradient) during this fraction of the run; 0 = off (opacity/colour/geometry tune of the start only)")
ap.add_argument("--grow_grad2d", type=float, default=0.0002)
ap.add_argument("--cap", type=float, default=0.0, help="largest Gaussian axis (m) after every step; 0 = off")
ap.add_argument("--init_ply", default="", help="start from this merged-frame PLY instead of the parts")
a = ap.parse_args()
dev = "cuda"; os.makedirs(a.out, exist_ok=True)
cfg = json.load(open(a.config)); P = cfg["parts"]; K = len(P)
USE = [k for k, p in enumerate(P) if not a.parts or p["name"] in a.parts.split(",")]
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
torch.manual_seed(0)

# ------------------------------------------------------------------------------------------------------------ start
hd = None
if a.init_ply:
    hd, _, A = read_ply(a.init_ply); pid0 = np.zeros(len(A), int); zone0 = np.zeros(len(A), bool)
    if os.path.exists(a.init_ply + ".zone.npy"): zone0 = np.load(a.init_ply + ".zone.npy")
else:
    parts = []
    for p in P:
        hd, _, A = read_ply(p["ply"]); parts.append(transform_gaussians(A, p["sim3"]))
    n_k = [len(A) for A in parts]; N = sum(n_k); pid0 = np.concatenate([np.full(n, k) for k, n in enumerate(n_k)])
    A = np.concatenate(parts); del parts
    drop = np.zeros(N, bool)
    # ZONE: glass looks dark from outside and bright from inside, which no set of Gaussians can show. Exterior views would
    # keep dark blobs inside the corridors, so exterior views leave out pixels that look mostly at interior Gaussians
    # (their sky loss still applies everywhere).
    zone0 = np.zeros(N, bool)
    if a.zones:
        S = torch.load(os.path.join(a.stats, "stats.pt")); assert S["n_k"] == n_k
        vis, dvis = S["vis"].numpy(), S["d_vis"].numpy()
        pas_, agr_ = S["pass"].numpy(), S["agree"].numpy()
        ii = [k for k, p in enumerate(P) if not p.get("exterior")]; ee = [k for k, p in enumerate(P) if p.get("exterior")]
        # inside the building: interior cameras saw it and exterior cameras never did (it lies behind their surfaces).
        # (Closer-to-interior-cameras also took the interior parts' clutter just outside the windows, which only the
        # exterior views can clear.)
        if a.zones == 2:  # in the free space interior cameras looked through (corridor air), not merely seen by them
            zone0 = ((pas_[:, ii] >= 2) & (pas_[:, ii] >= 0.5 * (pas_[:, ii] + agr_[:, ii]))).any(1)
        else:
            zone0 = (vis[:, ii].sum(1) >= 2) & ((vis[:, ee].sum(1) == 0) if ee else True)
        log("interior zone", int(zone0.sum()), "of", N); del S, vis, dvis, pas_, agr_
    rules = [r for r in a.drop.split(",") if r]
    if rules:
        S = torch.load(os.path.join(a.stats, "stats.pt")); assert S["n_k"] == n_k
        vis, pas, agr, sky = (S[x].numpy() for x in ("vis", "pass", "agree", "sky"))
        dpas, dagr, dvis = (S[x].numpy() for x in ("d_pass", "d_agree", "d_vis"))
        own = lambda X: X[np.arange(N), pid0]
        own_vis, own_d = own(vis), own(dvis)
        other = np.ones((N, K), bool); other[np.arange(N), pid0] = False
        other[:, [k for k in range(K) if k not in USE]] = False
        # --asym: interior cameras never remove an exterior part's Gaussians (tried: it also kept the exterior part's
        # clutter inside the corridors; merge2.py sweep --sat, which ignores blown-out windows, is the better fix).
        if a.asym:
            ext = np.array([bool(p.get("exterior")) for p in P])
            other &= ~(ext[pid0][:, None] & ~ext[None, :])
        R = {"unseen": lambda: own_vis == 0,
             "sky": lambda: ((sky >= 2) & (sky >= 0.25 * np.maximum(vis, 1))).any(1),
             "through": lambda: (other & (pas >= 2) & (pas >= 0.5 * (pas + agr)) & (dpas < own_d[:, None])).any(1),
             "dup": lambda: (other & (agr >= 2) & (agr >= 0.5 * (pas + agr)) & (dagr < 0.7 * own_d[:, None])).any(1)}
        for r in rules:
            m = R[r](); log("drop", r, int((m & ~drop).sum())); drop |= m
        del S, vis, pas, agr, sky, dpas, dagr, dvis
    drop |= ~np.isin(pid0, USE)
    A = A[~drop]; pid0 = pid0[~drop]; zone0 = zone0[~drop]
log("start Gaussians", len(A))
T = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
params = torch.nn.ParameterDict({
    "means": T(A[:, 0:3]), "scales": T(A[:, 52:55]), "quats": T(A[:, 55:59]), "opacities": T(A[:, 51]),
    "sh0": T(A[:, 3:6])[:, None], "shN": T(A[:, 6:51]).reshape(-1, 3, 15).transpose(1, 2).contiguous()})
del A
PID = torch.tensor(pid0, device=dev); ZONE = torch.tensor(zone0, device=dev)
OPAC0 = params["opacities"].detach().clone()  # start opacities (teacher, binarize)
strategy = None
if a.densify > 0:  # per-Gaussian bookkeeping rides along in params (no optimizer) so clone/split/prune keep it aligned
    from gsplat.strategy import DefaultStrategy
    params["pid"] = torch.nn.Parameter(PID.float(), requires_grad=False)
    params["zone"] = torch.nn.Parameter(ZONE.float(), requires_grad=False)
    params["opac0"] = torch.nn.Parameter(OPAC0.clone(), requires_grad=False)
    strategy = DefaultStrategy(refine_start_iter=200, refine_stop_iter=int(a.densify * a.steps), refine_every=100,
                               reset_every=10 ** 9, grow_grad2d=a.grow_grad2d, prune_opa=a.prune)


def sync():  # globals from the bookkept copies after the strategy changed the set of Gaussians
    global PID, ZONE, OPAC0
    if strategy is not None:
        PID = params["pid"].detach().long(); ZONE = params["zone"].detach() > 0.5; OPAC0 = params["opac0"].detach()
# Fine-tuning rates: geometry and colour move little (the parts are already sharp; larger rates blurred them by 2 dB in
# 5000 steps), opacity moves fast so floaters and the clutter in other parts' space can fade.
LR = {"means": a.lr_means, "scales": a.lr_geo * 5e-3, "quats": a.lr_geo * 1e-3, "opacities": a.lr_opac,
      "sh0": a.lr_col * 2.5e-3, "shN": a.lr_col * 2.5e-3 / 20}
make_opt = lambda: {n: torch.optim.Adam([params[n]], lr=LR[n], eps=1e-15) for n in params if params[n].requires_grad}
opt = make_opt()
if strategy is not None:
    strategy.check_sanity(params, opt); sstate = strategy.initialize_state(scene_scale=1.0)
LAST_INFO = None

# ------------------------------------------------------------------------------------------------------------- data
train, hold = [], []
for k, p in enumerate(P):
    if k not in USE: continue
    md = "masks_seg" if os.path.exists(os.path.join(p["data"], "masks_seg", "_sheet.jpg")) else "masks_train"  # sheet = finished
    for f in json.load(open(os.path.join(p["data"], "scene.json")))["frames"]:
        W = transform_w2c(f["w2c"], p["sim3"])
        e = (k, os.path.join(p["data"], "images", f["image"]), os.path.join(p["data"], md, f["mask"]), W, f["K"], f["w"], f["h"])
        (hold if f.get("holdout") else train).append(e)
    log(p["name"], "mask dir", md)
log("train views", len(train), "holdout", len(hold))


class DS(torch.utils.data.Dataset):
    def __len__(self): return 10 ** 9
    def __getitem__(self, i):
        j = np.random.randint(len(train)); k, ip, mp, W, Kp, w, h = train[j]
        im = Image.open(ip).convert("RGB"); m = Image.open(mp).convert("L")
        if a.scale > 1:
            im = im.resize((w // a.scale, h // a.scale), Image.BILINEAR); m = m.resize((w // a.scale, h // a.scale), Image.NEAREST)
        return j, torch.from_numpy(np.asarray(im).copy()), torch.from_numpy(np.asarray(m).copy())


def worker_init(i): np.random.seed(1000 + i + int(time.time()) % 1000)


dl = iter(torch.utils.data.DataLoader(DS(), batch_size=None, num_workers=a.workers, worker_init_fn=worker_init,
                                      prefetch_factor=4, persistent_workers=True))


def gauss_win(s=11, sig=1.5):
    g = torch.exp(-(torch.arange(s, device=dev) - s // 2) ** 2 / (2 * sig ** 2)); g = g / g.sum()
    return (g[:, None] * g[None]).expand(3, 1, s, s).contiguous()


WIN = gauss_win()


def ssim_map(x, y):  # x, y: (3, H, W)
    x, y = x[None], y[None]; c = lambda z: F.conv2d(z, WIN, padding=5, groups=3)
    mx, my = c(x), c(y); sxx = c(x * x) - mx ** 2; syy = c(y * y) - my ** 2; sxy = c(x * y) - mx * my
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mx * my + C1) * (2 * sxy + C2) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2)))[0].mean(0)


def render(W, Kp, w, h, bg=None, scale=1, sel=None, frozen=None):
    fx, fy, cx, cy = (v / scale for v in Kp)
    Km = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
    g = {n: (v if sel is None else v[sel]) for n, v in params.items()}
    if frozen is not None:  # these Gaussians are drawn but get no gradient from this view
        g = {n: torch.where(frozen.view(-1, *[1] * (v.dim() - 1)), v.detach(), v) for n, v in g.items()}
    global LAST_INFO
    img, al, info = rasterization(g["means"], F.normalize(g["quats"], dim=1), torch.exp(g["scales"]), torch.sigmoid(g["opacities"]),
                                  torch.cat([g["sh0"], g["shN"]], 1), torch.tensor(W, dtype=torch.float32, device=dev)[None],
                                  Km, w // scale, h // scale, sh_degree=3, packed=False)
    if sel is None and frozen is None: LAST_INFO = info
    img, al = img[0], al[0]
    if bg is not None: img = img + (1 - al) * bg
    return img, al[..., 0]


BAND = 16  # masks_seg leaves a 12 px "keep" band of real sky along roof lines (sky_masks --erode 12): no evidence either way


def split_mask(m, gt=None, interior=False):
    """keep (photometric loss), sky (alpha -> 0), from a masks_seg / masks_train image tensor (uint8, H x W)."""
    sky = (m > 127) & (m <= 250)
    keep = m > 250 if sky.any() else m > 127
    if sky.any():
        near = F.max_pool2d(sky[None, None].float(), 2 * BAND + 1, 1, BAND)[0, 0] > 0
        keep = keep & ~near
    if interior and a.sat > 0 and gt is not None:
        blown = F.max_pool2d((gt.min(-1).values > a.sat)[None, None].float(), 11, 1, 5)[0, 0] > 0
        keep = keep & ~blown
    return keep, sky


def evaluate(tag, alone=False):
    """Holdout PSNR per part on kept pixels; sky_alpha = mean alpha over sky pixels (splats in the sky are floaters)."""
    res = {}
    for k, p in enumerate(P):
        if k not in USE: continue
        hs = [e for e in hold if e[0] == k][::4]; ps, pc, sa = [], [], []
        for _, ip, mp, W, Kp, w, h in hs:
            gt = T(np.asarray(Image.open(ip).convert("RGB"), np.float32) / 255)
            valid, sky = split_mask(torch.tensor(np.asarray(Image.open(mp).convert("L")), device=dev), gt, not P[k].get("exterior"))
            with torch.no_grad():
                pr, al = render(W, Kp, w, h, sel=(PID == k) if alone else None); pr = pr.clamp(0, 1)
            ps.append(float(-10 * torch.log10(((pr - gt) ** 2)[valid].mean())))
            X = torch.cat([pr[valid], torch.ones_like(pr[valid][:, :1])], 1); Wc = torch.linalg.lstsq(X, gt[valid]).solution
            pc.append(float(-10 * torch.log10(((torch.clamp(X @ Wc, 0, 1) - gt[valid]) ** 2).mean())))
            if sky.sum() > 1000: sa.append(float(al[sky].mean()))
        res[p["name"]] = {"n": len(ps), "psnr": round(float(np.mean(ps)), 3), "psnr_cc": round(float(np.mean(pc)), 3)}
        if sa: res[p["name"]]["sky_alpha"] = round(float(np.mean(sa)), 4)
    log("EVAL", tag, json.dumps(res))
    return res


def prune(th):
    global opt
    keep = torch.sigmoid(params["opacities"]).detach() > th
    if keep.all(): return
    global PID
    for n in list(params.keys()):
        params[n] = torch.nn.Parameter(params[n].detach()[keep], requires_grad=params[n].requires_grad)
    global ZONE, OPAC0
    PID = PID[keep]; ZONE = ZONE[keep]; OPAC0 = OPAC0[keep]
    st = {n: opt[n].state_dict() for n in opt}; opt = make_opt()
    for n in opt:  # carry Adam moments over for the kept Gaussians
        s = st[n]["state"].get(0)
        if s is not None:
            s = {kk: (v[keep] if torch.is_tensor(v) and v.dim() > 0 else v) for kk, v in s.items()}
            st[n]["state"][0] = s; opt[n].load_state_dict(st[n])
    log("pruned to", int(keep.sum()))


# per-part colour affine used only in training (exposure differs between captures); f1d (the reference frame) stays fixed
col = torch.nn.Parameter(torch.zeros(K, 3, 4, device=dev)); opt_col = torch.optim.Adam([col], lr=5e-4)
EYE = torch.eye(3, 4, device=dev)
def save(name):
    """Write the current Gaussians as a PLY (merged frame); also used as a checkpoint to restart from (--init_ply)."""
    with torch.no_grad():
        q = F.normalize(params["quats"], dim=1)
        X = torch.cat([params["means"], params["sh0"][:, 0], params["shN"].transpose(1, 2).reshape(-1, 45), params["opacities"][:, None],
                       params["scales"], q], 1).cpu().numpy()
    write_ply(os.path.join(a.out, name + ".tmp"), hd, X); os.replace(os.path.join(a.out, name + ".tmp"), os.path.join(a.out, name))
    np.save(os.path.join(a.out, name + ".zone.npy"), ZONE.cpu().numpy())
    return X


hist = {"alone": evaluate("alone", alone=True)} if not a.init_ply else {}
hist["start"] = evaluate("start")
if a.steps == 0:  # evaluate a start only (and keep it as start.ply, e.g. for m2_decomp / m2_cmp)
    save("start.ply")
    json.dump(hist, open(os.path.join(a.out, "tune_eval.json"), "w"), indent=1); sys.exit(0)
t0 = time.time(); run = {"l1": 0.0, "sky": 0.0, "n": 0}
for step in range(1, a.steps + 1):
    fr = step / a.steps
    for g in opt["means"].param_groups: g["lr"] = a.lr_means * 0.01 ** fr
    for g in opt["opacities"].param_groups: g["lr"] = a.lr_opac * a.opac_decay ** fr
    infos = []
    for _b in range(a.batch):  # views per optimizer step (single-view Adam steps random-walk the opacities)
        j, im, m = next(dl)
        k, ip, mp, W, Kp, w, h = train[j]
        gt = im.to(dev, non_blocking=True).float() / 255; m = m.to(dev)
        keep, skym = split_mask(m, gt, not P[k].get("exterior"))
        bg = torch.rand(3, device=dev)
        ext = bool(P[k].get("exterior")) and bool(ZONE.any())
        pr, al = render(W, Kp, w, h, bg=bg, scale=a.scale, frozen=ZONE if ext and a.freeze else None)
        if strategy is not None:
            strategy.step_pre_backward(params, opt, sstate, step, LAST_INFO); infos.append(LAST_INFO)
        if ext:  # leave out pixels that look into the building
            with torch.no_grad():
                fx, fy, cx, cy = (v / a.scale for v in Kp)
                Km = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
                zc = torch.zeros(len(ZONE), 3, device=dev); zc[:, 0] = ZONE.float()
                zi, _, _ = rasterization(params["means"], F.normalize(params["quats"], dim=1), torch.exp(params["scales"]),
                                         torch.sigmoid(params["opacities"]), zc, torch.tensor(W, dtype=torch.float32, device=dev)[None],
                                         Km, w // a.scale, h // a.scale)
                keep = keep & (zi[0, ..., 0] < 0.5 * al.detach().clamp(min=1e-3))
                run["ext_px"] = run.get("ext_px", 0.0) + float((zi[0, ..., 0] >= 0.5 * al.detach().clamp(min=1e-3)).float().mean())
        if a.teacher > 0:  # the viewed part alone, now vs at the start
            own = PID == k; mt = torch.ones_like(keep)
            if ext: mt = zi[0, ..., 0] < 0.5 * al.detach().clamp(min=1e-3)
            po, ao = render(W, Kp, w, h, scale=a.scale, sel=own)
            with torch.no_grad():
                o_now = params["opacities"].data[own].clone(); params["opacities"].data[own] = OPAC0[own]
                pt, at = render(W, Kp, w, h, scale=a.scale, sel=own); params["opacities"].data[own] = o_now
            lt = ((po - pt).abs().mean(-1) + (ao - at).abs())[mt].mean()
            run["teach"] = run.get("teach", 0.0) + float(lt)
        if k > 0:
            M = EYE + col[k]; pr = pr @ M[:, :3].T + M[:, 3]
        kf = keep.float()[..., None]; nk = kf.sum().clamp(min=1)
        l1 = ((pr - gt).abs() * kf).sum() / (3 * nk)
        ss = 1 - (ssim_map(pr.permute(2, 0, 1), gt.permute(2, 0, 1)) * kf[..., 0]).sum() / nk
        loss = 0.8 * l1 + 0.2 * ss
        if a.teacher > 0: loss = loss + a.teacher * lt
        if skym.any():
            ls = al[skym].mean(); loss = loss + a.lam_sky * ls; run["sky"] += float(ls)
        (loss / a.batch).backward()
        run["l1"] += float(l1); run["n"] += 1
    for o in list(opt.values()) + [opt_col]: o.step(); o.zero_grad(set_to_none=True)
    if strategy is not None:
        for info in infos[:-1]: strategy._update_state(params, sstate, info, packed=False)
        strategy.step_post_backward(params, opt, sstate, step, infos[-1], packed=False); sync()
    if a.cap > 0:
        with torch.no_grad(): params["scales"].clamp_(max=math.log(a.cap))
    if step % 500 == 0:
        el = time.time() - t0
        log(f"step {step}/{a.steps} l1 {run['l1'] / run['n']:.4f} sky {run['sky'] / run['n']:.4f} "
            f"n {len(params['means'])} {step / el:.2f} it/s eta {el / step * (a.steps - step) / 60:.0f} min")
        if "teach" in run: log(f"  teacher {run['teach'] / run['n']:.4f}")
        if "ext_px" in run: log(f"  exterior pixels looking inside: {run['ext_px'] / run['n']:.3f} per step")
        run = {"l1": 0.0, "sky": 0.0, "n": 0}
    if step % a.prune_every == 0 and step < a.steps and (strategy is None or step > a.densify * a.steps): prune(a.prune)
    if step % a.eval_every == 0 or step == a.steps:
        hist[str(step)] = evaluate(step); json.dump(hist, open(os.path.join(a.out, "tune_eval.json"), "w"), indent=1)
        if step < a.steps: save("ckpt.ply"); log("saved ckpt.ply at step", step)
prune(a.prune)
X = save("scene.ply")
hist["final"] = evaluate("final"); hist["n"] = len(X)
if a.binarize > 0:
    with torch.no_grad():
        r = torch.sigmoid(params["opacities"]) / torch.sigmoid(OPAC0); kb = r >= a.binarize
        log("binarize: drop", int((~kb).sum()), "restore", int(kb.sum()))
        params["opacities"].data = OPAC0.clone(); prune_mask = kb
        for n in list(params.keys()): params[n] = torch.nn.Parameter(params[n].detach()[prune_mask])
        PID = PID[prune_mask]; ZONE = ZONE[prune_mask]; OPAC0 = OPAC0[prune_mask]
    Xb = save("scene_bin.ply"); hist["bin"] = evaluate("bin"); hist["n_bin"] = len(Xb); hist["args"] = vars(a); hist["colour"] = col.detach().cpu().tolist()
json.dump(hist, open(os.path.join(a.out, "tune_eval.json"), "w"), indent=1)
log("TUNE_DONE", len(X))
