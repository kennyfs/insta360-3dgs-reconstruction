#!/usr/bin/env python3
"""Merge separately trained 3DGS parts by line-of-sight evidence (GPU, gsplat).

Every part was trained from its own cameras, so its cameras tell what that part actually saw: a surface at the rendered
depth, empty space in front of it, and (for parts trained with sky segments) empty space all the way along sky pixels.
Each part renders depth and alpha from its own Gaussians in its own training views, and every Gaussian of every part is
projected into those views. A Gaussian of part j is dropped when:
  unseen   j's own views never see it (always behind j's own surfaces or outside them): it was never constrained.
  sky      another part saw sky through it (pixels its sky mask marks as sky): a floater in the air.
  through  another part k saw through it to a surface behind, and k's cameras were closer to it than j's ever were.
  dup      another part k has the same surface (depth agrees) and saw it from much closer: keep the sharper copy.
A slab's top (seen from above) and bottom (seen from below) are different surfaces, each behind the other's, so neither
part touches the other's side. Holes in a part (low alpha) give no evidence, and neither do person-masked pixels.

Modes (run in this order; each saves its results in OUT):
  eval   holdout PSNR of each part: standalone (a), moved by its sim3 (b), and inside --other_ply models (c...)
  sweep  per-Gaussian evidence (stats.pt) and depth residuals between parts (resid.npz, resid.json)
  carve  apply the rules -> OUT/scene.ply (merged frame), OUT/scene.json (L1C frames, merged frame), OUT/carve.json
Usage: merge2.py CONFIG.json OUT MODE [--other_ply NAME=PLY ...] [--stride 2] [--res 480] [--hstride 2]
CONFIG: {"parts": [{"name", "ply" (scene coords), "data" (scene dir: scene.json, images/, masks), "sim3" (merged <- scene),
                    "mask_dir": "masks_train" | "masks_seg" (0 ignore, 192 sky, 255 keep; colab/sky_masks.py)}, ...]}
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, write_ply, transform_gaussians, transform_w2c  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config"); ap.add_argument("out"); ap.add_argument("mode", choices=["eval", "sweep", "carve"])
ap.add_argument("--other_ply", nargs="*", default=[], help="NAME=PLY models in the merged frame to evaluate each part in")
ap.add_argument("--stride", type=int, default=2, help="use every n-th capture frame (all 10 views) in the sweep")
ap.add_argument("--hstride", type=int, default=2, help="use every n-th holdout frame in eval")
ap.add_argument("--skip_ab", action="store_true", help="eval: only the --other_ply models (a and b are already in eval.json)")
ap.add_argument("--res", type=int, default=480, help="sweep render size (square views)")
ap.add_argument("--a_surf", type=float, default=0.9, help="alpha above which a pixel is a surface")
ap.add_argument("--m_agree", default="0.04,0.02", help="same-surface tolerance: a + b * depth (m)")
ap.add_argument("--m_pass", default="0.08,0.03", help="see-through margin: a + b * depth (m), plus half the Gaussian's size")
ap.add_argument("--sat", type=float, default=0.96, help="sweep: interior parts ignore pixels brighter than this in all "
                "channels (blown-out windows: no evidence of what is outside); 0 = off")
ap.add_argument("--ev_maxscale", type=float, default=1.0, help="sweep: the evidence render (depth, alpha) uses only "
                "Gaussians smaller than this (m): each part's few huge background Gaussians otherwise pull a wall's expected "
                "depth metres back, and everything just behind the wall counts as seen through")
ap.add_argument("--ev_far", type=float, default=60.0, help="sweep: evidence render far plane (m)")
ap.add_argument("--dup_ratio", type=float, default=0.7, help="dup: the other part must have seen it this much closer")
a = ap.parse_args()
dev = "cuda"; os.makedirs(a.out, exist_ok=True)
cfg = json.load(open(a.config)); P = cfg["parts"]; K = len(P)
MA = [float(x) for x in a.m_agree.split(",")]; MP = [float(x) for x in a.m_pass.split(",")]
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)


def load_parts(moved=True):
    """numpy arrays (scene coords, or merged frame when moved) and the PLY header."""
    out = []
    for p in P:
        hd, names, A = read_ply(p["ply"])
        out.append(transform_gaussians(A, p["sim3"]) if moved else A)
    return hd, out


def to_gpu(A, sh=True):
    t = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
    g = {"means": t(A[:, 0:3]), "quats": t(A[:, 55:59]), "scales": torch.exp(t(A[:, 52:55])),
         "opac": torch.sigmoid(t(A[:, 51]))}
    if sh:
        dc = t(A[:, 3:6])[:, None, :]; rest = t(A[:, 6:51]).reshape(-1, 3, 15).transpose(1, 2)
        g["sh"] = torch.cat([dc, rest], 1)
    else:
        g["rgb"] = torch.clamp(0.5 + 0.28209479 * t(A[:, 3:6]), 0, 1)
    return g


def frames_of(p):
    return json.load(open(os.path.join(p["data"], "scene.json")))["frames"]


def cam(fr, S, scale=1.0):
    W = transform_w2c(fr["w2c"], S) if S is not None else np.asarray(fr["w2c"], float)
    fx, fy, cx, cy = fr["K"]
    Km = np.array([[fx * scale, 0, cx * scale], [0, fy * scale, cy * scale], [0, 0, 1]])
    return W, Km


def render(g, W, Km, w, h, mode, far=1e10):
    vm = torch.tensor(W, dtype=torch.float32, device=dev)[None]; Kt = torch.tensor(Km, dtype=torch.float32, device=dev)[None]
    if mode == "rgb":
        img, alpha, _ = rasterization(g["means"], g["quats"], g["scales"], g["opac"], g["sh"], vm, Kt, w, h, sh_degree=3,
                                      render_mode="RGB")
        return img[0].clamp(0, 1), alpha[0, ..., 0]
    img, alpha, _ = rasterization(g["means"], g["quats"], g["scales"], g["opac"], g["rgb"], vm, Kt, w, h,
                                  render_mode="RGB+ED", near_plane=0.02, far_plane=far)
    return img[0, ..., 3], alpha[0, ..., 0]


def read_mask(p, fr, step=1):
    m = np.asarray(Image.open(os.path.join(p["data"], p.get("mask_dir", "masks_train"), fr["mask"])).convert("L"))
    return m[step // 2::step, step // 2::step] if step > 1 else m


# ---------------------------------------------------------------------------------------------------------------- eval
def eval_mode():
    hd, parts0 = load_parts(moved=False) if not a.skip_ab else (None, [None] * K)
    others = [(s.split("=", 1)[0], to_gpu(read_ply(s.split("=", 1)[1])[2])) for s in a.other_ply]
    res = json.load(open(os.path.join(a.out, "eval.json"))) if os.path.exists(os.path.join(a.out, "eval.json")) else {}
    pool = ThreadPoolExecutor(8)
    for k, p in enumerate(P):
        ho = [f for f in frames_of(p) if f.get("holdout")][::a.hstride]
        models = [] if a.skip_ab else [("a_standalone", to_gpu(parts0[k]), None),
                                       ("b_moved", to_gpu(transform_gaussians(parts0[k], p["sim3"])), p["sim3"])]
        models += [(f"c_{n}", g, p["sim3"]) for n, g in others]
        load = lambda fr: (np.asarray(Image.open(os.path.join(p["data"], "images", fr["image"])).convert("RGB"), np.float32) / 255,
                           read_mask(p, fr))
        data = list(pool.map(load, ho))
        for tag, g, S in models:
            ps, pc, pn, sa = [], [], [], []
            for fr, (gt, m) in zip(ho, data):
                W, Km = cam(fr, S)
                with torch.no_grad():
                    pr, al = render(g, W, Km, fr["w"], fr["h"], "rgb")
                gt_t = torch.tensor(gt, device=dev); mt = torch.tensor(m, device=dev)
                valid = mt > 127; nosky = mt > 250; sky = valid & ~nosky
                e = ((pr - gt_t) ** 2)
                ps.append(float(-10 * torch.log10(e[valid].mean())))
                if nosky.any() and sky.any():
                    pn.append(float(-10 * torch.log10(e[nosky].mean()))); sa.append(float(al[sky].mean()))
                X = torch.cat([pr[valid], torch.ones_like(pr[valid][:, :1])], 1)
                Wc = torch.linalg.lstsq(X, gt_t[valid]).solution
                pc.append(float(-10 * torch.log10(((torch.clamp(X @ Wc, 0, 1) - gt_t[valid]) ** 2).mean())))
            r = {"n": len(ps), "psnr": float(np.mean(ps)), "psnr_cc": float(np.mean(pc))}
            if pn: r.update(psnr_nosky=float(np.mean(pn)), sky_alpha=float(np.mean(sa)))
            res.setdefault(p["name"], {})[tag] = r
            log(p["name"], tag, {k2: round(v, 3) for k2, v in r.items()})
            json.dump(res, open(os.path.join(a.out, "eval.json"), "w"), indent=1)
        del models; torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------------------------------- sweep
def sweep_mode():
    hd, parts = load_parts(moved=True)
    n_k = [len(A) for A in parts]; N = sum(n_k); off = np.cumsum([0] + n_k)
    allA = np.concatenate(parts); del parts
    G = to_gpu(allA, sh=False); means = G["means"]
    part_id = torch.cat([torch.full((n,), k, dtype=torch.int64, device=dev) for k, n in enumerate(n_k)])
    half = torch.clamp(0.5 * G["scales"].max(1).values, max=0.25)
    Z = lambda v: torch.full((N, K), v, dtype=torch.float32, device=dev)
    st = {"vis": Z(0), "pass": Z(0), "agree": Z(0), "sky": Z(0), "d_pass": Z(np.inf), "d_agree": Z(np.inf), "d_vis": Z(np.inf)}
    rs = []  # residual samples: (j, k, view kind, x, y, z, r)
    pool = ThreadPoolExecutor(8); rng = np.random.default_rng(0)
    step = None
    for k, p in enumerate(P):
        fr_all = [f for f in frames_of(p) if not f.get("holdout")]
        keys = sorted({f["frame_key"] for f in fr_all})[::a.stride]; ks = set(keys)
        views = [f for f in fr_all if f["frame_key"] in ks]
        step = views[0]["w"] // a.res
        gk = {n: v[off[k]:off[k + 1]] for n, v in G.items()}
        small = gk["scales"].max(1).values < a.ev_maxscale
        gk = {n: v[small] for n, v in gk.items()}
        log(p["name"], "evidence render uses", int(small.sum()), "of", n_k[k], "Gaussians")
        log(p["name"], len(views), "views,", n_k[k], "Gaussians")
        def load(f, step=step, p=p):
            m = read_mask(p, f, step)
            if a.sat > 0 and not p.get("exterior"):
                im = np.asarray(Image.open(os.path.join(p["data"], "images", f["image"])).convert("RGB"))[step // 2::step, step // 2::step]
                m = np.where(im.min(2) > a.sat * 255, 0, m).astype(np.uint8)
            return m
        masks = pool.map(load, views)
        for i, (fr, m) in enumerate(zip(views, masks)):
            W, Km = cam(fr, p["sim3"], 1.0 / step); w = h = a.res
            with torch.no_grad():
                D, A_ = render(gk, W, Km, w, h, "depth", far=a.ev_far)
                surf_px = A_ > a.a_surf
                Dm = torch.where(surf_px, D, torch.full_like(D, np.inf))
                Dmin = -F.max_pool2d(-Dm[None, None], 3, 1, 1)[0, 0]       # nearest surface around the pixel
                mt = torch.tensor(np.ascontiguousarray(m), device=dev)
                valid = mt > 127; skypx = valid & (mt <= 250)
                valid &= -F.max_pool2d(-valid[None, None].float(), 3, 1, 1)[0, 0] > 0.5   # also the rim of ignored areas
                R = torch.tensor(W[:3, :3], dtype=torch.float32, device=dev); t = torch.tensor(W[:3, 3], dtype=torch.float32, device=dev)
                c = -R.T @ t
                pc = means @ R.T + t; z = pc[:, 2]
                u = Km[0, 0] * pc[:, 0] / z + Km[0, 2]; v = Km[1, 1] * pc[:, 1] / z + Km[1, 2]
                inb = (z > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
                idx = inb.nonzero()[:, 0]
                ui = u[idx].long(); vi = v[idx].long(); zz = z[idx]
                val = valid[vi, ui]; idx, ui, vi, zz = idx[val], ui[val], vi[val], zz[val]
                d = D[vi, ui]; dmin = Dmin[vi, ui]; sp = surf_px[vi, ui]; sk = skypx[vi, ui]
                dist = torch.linalg.norm(means[idx] - c, dim=1)
                ma = MA[0] + MA[1] * d; mp = MP[0] + MP[1] * dmin + half[idx]
                agree = sp & ~sk & ((zz - d).abs() <= ma)
                behind = sp & ~sk & (zz > d + ma)
                thru = sp & ~sk & (zz < dmin - mp)
                vis = ~behind
                for name, sel in (("vis", vis), ("pass", thru), ("agree", agree), ("sky", sk & vis)):
                    st[name][idx[sel], k] += 1
                for name, sel in (("d_pass", thru), ("d_agree", agree), ("d_vis", vis)):
                    j = idx[sel]; st[name][j, k] = torch.minimum(st[name][j, k], dist[sel])
                # depth residuals of other parts' Gaussians on this part's surfaces (alignment check)
                near = sp & ~sk & ((zz - d).abs() < 0.6) & (part_id[idx] != k) & (G["opac"][idx] > 0.5)
                if near.any():
                    j = idx[near]
                    keep = torch.rand(len(j), device=dev) < 0.05
                    if keep.any():
                        j = j[keep]; r = (zz[near] - d[near])[keep]
                        kind = {"U": 1, "D": 2}.get(fr["view"][-1], 0)
                        rs.append(torch.cat([part_id[j, None].float(), torch.full_like(r[:, None], k), torch.full_like(r[:, None], kind),
                                             means[j], r[:, None]], 1).cpu())
            if i % 500 == 0: log(p["name"], i, "/", len(views))
        del gk; torch.cuda.empty_cache()
    torch.save({k2: v.cpu() for k2, v in st.items()} | {"n_k": n_k}, os.path.join(a.out, "stats.pt"))
    R_ = torch.cat(rs).numpy() if rs else np.zeros((0, 7), np.float32)
    np.savez_compressed(os.path.join(a.out, "resid.npz"), r=R_)
    names = [p["name"] for p in P]; summ = {}
    for j in range(K):
        for k in range(K):
            s = R_[(R_[:, 0] == j) & (R_[:, 1] == k)]
            if len(s) < 200: continue
            e = {"n": int(len(s))}
            for kind, lab in ((0, "horizontal"), (1, "up"), (2, "down")):
                q = s[s[:, 2] == kind][:, 6]
                if len(q) < 100: continue
                core = q[np.abs(q) < 0.3]
                e[lab] = {"n": int(len(q)), "median": float(np.median(core)) if len(core) else None,
                          "within_10cm": float(np.mean(np.abs(q) < 0.1)), "within_30cm": float(np.mean(np.abs(q) < 0.3))}
            # vertical offset of j relative to k's floors/ceilings (point above surface = +), fit over position -> tilt
            v = s[(s[:, 2] > 0) & (np.abs(s[:, 6]) < 0.3)]
            if len(v) > 300:
                dz = np.where(v[:, 2] == 1, v[:, 6], -v[:, 6])
                X = np.c_[v[:, 3], v[:, 4], np.ones(len(v))]
                coef = np.linalg.lstsq(X, dz, rcond=None)[0]
                e["vertical_fit"] = {"slope_x_mm_per_m": float(coef[0] * 1e3), "slope_y_mm_per_m": float(coef[1] * 1e3),
                                     "tilt_deg": float(np.degrees(np.arctan(np.hypot(coef[0], coef[1])))),
                                     "offset_at_centre_m": float(np.median(dz)), "n": int(len(v))}
            summ[f"{names[j]} on {names[k]}"] = e
    json.dump(summ, open(os.path.join(a.out, "resid.json"), "w"), indent=1)
    for kk, e in summ.items(): log(kk, json.dumps(e))


# --------------------------------------------------------------------------------------------------------------- carve
def carve_mode():
    hd, parts = load_parts(moved=True)
    S = torch.load(os.path.join(a.out, "stats.pt")); n_k = S["n_k"]; N = sum(n_k)
    pid = np.concatenate([np.full(n, k) for k, n in enumerate(n_k)])
    vis, pas, agr, sky = (S[x].numpy() for x in ("vis", "pass", "agree", "sky"))
    dpas, dagr, dvis = (S[x].numpy() for x in ("d_pass", "d_agree", "d_vis"))
    own = lambda X: X[np.arange(N), pid]
    own_vis, own_d = own(vis), own(dvis)
    other = np.ones((N, K), bool); other[np.arange(N), pid] = False
    unseen = own_vis == 0
    r_sky = ((sky >= 2) & (sky >= 0.25 * np.maximum(vis, 1))).any(1)
    r_thru = (other & (pas >= 2) & (pas >= 0.5 * (pas + agr)) & (dpas < own_d[:, None])).any(1)
    r_dup = (other & (agr >= 2) & (agr >= 0.5 * (pas + agr)) & (dagr < a.dup_ratio * own_d[:, None])).any(1)
    drop = unseen | r_sky | r_thru | r_dup
    rep = {}
    for k, p in enumerate(P):
        s = pid == k
        rep[p["name"]] = {"in": int(s.sum()), "unseen": int((s & unseen).sum()), "sky": int((s & r_sky & ~unseen).sum()),
                          "through": int((s & r_thru & ~unseen & ~r_sky).sum()), "dup": int((s & r_dup & ~unseen & ~r_sky & ~r_thru).sum()),
                          "kept": int((s & ~drop).sum())}
        log(p["name"], rep[p["name"]])
    keep = ~drop
    X = np.concatenate([A[keep[pid == k]] for k, A in enumerate(parts)])
    write_ply(os.path.join(a.out, "scene.ply"), hd, X)
    frames = []
    for p in P:
        for f in frames_of(p):
            if f["view"] == "L1C": frames.append(dict(f, w2c=transform_w2c(f["w2c"], p["sim3"]).tolist(), scene=p["name"]))
    seen = {}
    for f in frames: seen.setdefault(f["frame_key"], f)
    json.dump({"frames": sorted(seen.values(), key=lambda f: f["frame_key"]), "points": None}, open(os.path.join(a.out, "scene.json"), "w"))
    json.dump({"parts": rep, "total": int(len(X)), "args": vars(a)}, open(os.path.join(a.out, "carve.json"), "w"), indent=1)
    log("total", len(X))


{"eval": eval_mode, "sweep": sweep_mode, "carve": carve_mode}[a.mode]()
