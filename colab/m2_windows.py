#!/usr/bin/env python3
"""Do two parts agree in scale and position along a corridor? Window spacing on the same facade, per part (merged frame).

Floors of one facade repeat the same window bays, so the period of the pier/window pattern along a corridor is the same on
every storey and on the exterior. Each part's period (in metres of the merged frame) gives its scale error relative to the
others, the phase its shift along the corridor.
Modes:
  plot     top view of the parts' Gaussians and cameras in building axes (u, v along the walls): find the corridor
  profile  --box u0,u1,v0,v1 (the window wall: a thin slab along it) and --z per part (window height band, z0,z1):
           density profile along the corridor axis, its period (autocorrelation) and phase, per part -> windows.json, .png
Usage: m2_windows.py CONFIG.json OUT plot --parts f1d,g2d,x1sky2
       m2_windows.py CONFIG.json OUT profile --parts f1d,g2d --box u0,u1,v0,v1 --axis u --z f1d=z0,z1 g2d=z0,z1
"""
import argparse, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, transform_gaussians, transform_w2c  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("out"); ap.add_argument("mode", choices=["plot", "profile"])
ap.add_argument("--parts", default="f1d,g2d,x1sky2"); ap.add_argument("--angle", type=float, default=None, help="building angle (deg)")
ap.add_argument("--box", default=""); ap.add_argument("--axis", default="u"); ap.add_argument("--z", nargs="*", default=[])
ap.add_argument("--bin", type=float, default=0.05)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
P = {p["name"]: p for p in json.load(open(a.config))["parts"]}; use = a.parts.split(",")
G, C = {}, {}
for n in use:
    A = transform_gaussians(read_ply(P[n]["ply"])[2], P[n]["sim3"])
    keep = (1 / (1 + np.exp(-A[:, 51])) > 0.3) & (np.exp(A[:, 52:55]).max(1) < 0.15)  # opaque, small: surfaces
    G[n] = A[keep, :3]
    C[n] = np.array([(lambda W: -W[:3, :3].T @ W[:3, 3])(transform_w2c(f["w2c"], P[n]["sim3"]))
                     for f in json.load(open(os.path.join(P[n]["data"], "scene.json")))["frames"]])
if a.angle is None:  # walls pile up into the sharpest peaks along both building axes
    Wp = np.concatenate([g[:, :2] for g in G.values()])[::5]
    def peak(th):
        c, s = np.cos(th), np.sin(th); e = 0
        for v in (Wp @ [c, s], Wp @ [-s, c]):
            h = np.histogram(v, bins=np.arange(v.min(), v.max() + 0.1, 0.1))[0] + 1e-9; h = h / h.sum(); e += (h * np.log(h)).sum()
        return e
    a.angle = float(np.degrees(max(np.radians(np.arange(0, 90, 0.25)), key=peak)))
th = np.radians(a.angle); R2 = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
rot = lambda X: np.c_[X[:, :2] @ R2.T, X[:, 2]]
print("building angle", round(a.angle, 2), flush=True)
cmap = plt.get_cmap("tab10")
if a.mode == "plot":
    fig, ax = plt.subplots(1, len(use) + 1, figsize=(12 * (len(use) + 1), 12))
    for i, n in enumerate(use):
        U = rot(G[n])[::8]; Uc = rot(C[n])
        for axx in (ax[i], ax[-1]):
            axx.scatter(U[:, 0], U[:, 1], s=0.1, color=cmap(i), alpha=0.3 if axx is ax[-1] else 0.6)
            axx.scatter(Uc[::5, 0], Uc[::5, 1], s=1, color="k" if axx is not ax[-1] else cmap(i))
        ax[i].set_title(n); print(n, "z of cameras: p5/p50/p95", np.percentile(C[n][:, 2], [5, 50, 95]).round(2).tolist(),
                                   "u range", np.percentile(Uc[:, 0], [1, 99]).round(1).tolist(), "v range", np.percentile(Uc[:, 1], [1, 99]).round(1).tolist())
    for axx in ax: axx.set_aspect("equal"); axx.grid(True, lw=0.3); axx.set_xlabel("u"); axx.set_ylabel("v")
    ax[-1].set_title("all"); fig.tight_layout(); fig.savefig(os.path.join(a.out, "top.png"), dpi=50)
    sys.exit(0)
u0, u1, v0, v1 = map(float, a.box.split(",")); k = 0 if a.axis == "u" else 1
zr = {s.split("=")[0]: tuple(map(float, s.split("=")[1].split(","))) for s in a.z}
lo, hi = (u0, u1) if k == 0 else (v0, v1); edges = np.arange(lo, hi + a.bin, a.bin); res = {"angle": a.angle}
fig, ax = plt.subplots(2, 1, figsize=(24, 10))
prof = {}
for i, n in enumerate(use):
    U = rot(G[n]); z0, z1 = zr.get(n, (-1e9, 1e9))
    m = (U[:, 0] >= u0) & (U[:, 0] <= u1) & (U[:, 1] >= v0) & (U[:, 1] <= v1) & (U[:, 2] >= z0) & (U[:, 2] <= z1)
    h = np.histogram(U[m, k], bins=edges)[0].astype(float)
    hs = np.convolve(h, np.ones(3) / 3, "same"); hn = (hs - hs.mean()) / (hs.std() + 1e-9); prof[n] = hn
    ac = np.correlate(hn, hn, "full")[len(hn) - 1:] / len(hn)
    lags = np.arange(len(ac)) * a.bin; ok = (lags > 1.0) & (lags < 8.0)
    j = np.argmax(np.where(ok, ac, -1e9))
    if 0 < j < len(ac) - 1:  # parabolic peak refinement
        y0, y1, y2 = ac[j - 1:j + 2]; d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)
    else: d = 0.0
    period = (j + d) * a.bin
    res[n] = {"n": int(m.sum()), "period_m": round(float(period), 4), "peak_ac": round(float(ac[j]), 3)}
    print(n, json.dumps(res[n]), flush=True)
    ax[0].plot(edges[:-1], hn + 4 * i, color=cmap(i), label=n); ax[1].plot(lags, ac, color=cmap(i), label=n)
names = list(prof)
for i in range(len(names)):
    for j in range(i + 1, len(names)):  # best shift (and scale) of j onto i: cross-correlation over a small grid
        best = (-1e9, 1.0, 0.0); x = edges[:-1]
        for s in np.arange(0.95, 1.05, 0.0025):
            pj = np.interp(lo + (x - lo) / s, x, prof[names[j]], left=0, right=0)  # j stretched by s about the box start
            cc = np.correlate(prof[names[i]], pj, "full"); sh = np.argmax(cc) - (len(x) - 1)
            if cc.max() > best[0]: best = (float(cc.max()), float(s), float(sh * a.bin))
        res[f"{names[j]}->{names[i]}"] = {"scale": round(best[1], 4), "shift_m": round(best[2], 3), "score": round(best[0] / len(x), 3)}
        print(f"{names[j]} onto {names[i]}", res[f"{names[j]}->{names[i]}"], flush=True)
ax[0].legend(); ax[1].legend(); ax[0].set_xlabel(a.axis + " (m)"); ax[1].set_xlabel("lag (m)"); fig.tight_layout()
fig.savefig(os.path.join(a.out, "profile.png"), dpi=60); json.dump(res, open(os.path.join(a.out, "windows.json"), "w"), indent=1)
