#!/usr/bin/env python3
"""Offset between two facade elevations (m2_facade.py .npz) along the wall: patch-wise edge correlation (CPU).

Interior and exterior see glass with opposite brightness, so the comparison uses edge strength (polarity-free), each patch
normalised, only where both images are covered. A patch of --win metres every --step metres; within ±--su (u) and ±--sz
(z, 0 for two storeys of one wall) the best shift of B onto A. Rows with a weak or ambiguous peak are flagged.
Prints and writes OUT.json and OUT.png: du(u), dz(u), and a straight-line fit du = a + b u (b = scale error of B
relative to A along the wall, a = shift).
Usage: m2_facade_match.py A.npz B.npz OUT [--win 2.4 --step 1.2 --su 0.8 --sz 0.3 --rows z0,z1 (z band of B used, m)]
"""
import argparse, json
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("out")
ap.add_argument("--win", type=float, default=2.4); ap.add_argument("--step", type=float, default=1.2)
ap.add_argument("--su", type=float, default=0.8); ap.add_argument("--sz", type=float, default=0.3)
ap.add_argument("--zshift", type=float, default=0.0, help="B's z band is this much below/above A's (two storeys: 0 with --sz 0)")
ap.add_argument("--min_score", type=float, default=0.3)
ap.add_argument("--track", type=float, default=None, help="u to start from; search follows the offset outwards (use with a small --su)")
ap.add_argument("--cov", type=float, default=0.5, help="covered pixel: 1 - exp(-weight) above this")
a = ap.parse_args()
A, B = np.load(a.a), np.load(a.b); px = float(A["px"]); u0 = float(A["u0"]); assert abs(float(B["px"]) - px) < 1e-9 and abs(float(B["u0"]) - u0) < 1e-9


def prep(D):
    e = D["edge"].astype(float); cov = 1 - np.exp(-D["w"].astype(float))
    e = gaussian_filter(e, 1.5); return e, cov > a.cov


EA, MA = prep(A); EB, MB = prep(B); H, W = EA.shape; w = int(a.win / px); s = int(a.step / px); su = int(a.su / px); sz = int(a.sz / px)
def match_at(c, centre):
    pa = EA[sz:H - sz, c - w // 2:c + w // 2]; ma = MA[sz:H - sz, c - w // 2:c + w // 2]
    if ma.shape[1] < w or ma.mean() < 0.15: return None
    best = []
    for dz in range(-sz, sz + 1, 2):
        for du in range(centre - su, centre + su + 1):
            if c - w // 2 + du < 0 or c + w // 2 + du > W: continue
            pb = EB[sz + dz:H - sz + dz, c - w // 2 + du:c + w // 2 + du]; mb = MB[sz + dz:H - sz + dz, c - w // 2 + du:c + w // 2 + du]
            m = ma & mb
            if m.mean() < 0.1: continue
            x, y = pa[m], pb[m]; x = (x - x.mean()) / (x.std() + 1e-9); y = (y - y.mean()) / (y.std() + 1e-9)
            best.append((float((x * y).mean()), du, dz))
    if not best: return None
    best.sort(reverse=True); sc, du, dz = best[0]
    second = max([b[0] for b in best if abs(b[1] - du) > int(0.6 / px)] or [-1])  # another window position is the usual alias
    return {"u": round(u0 + c * px, 2), "du": round(du * px, 3), "dz": round(dz * px, 3), "score": round(sc, 3), "second": round(second, 3),
            "ok": bool(sc > a.min_score and sc - second > 0.05)}


res = []
cols = list(range(w // 2, W - w // 2, s))
if a.track is None:
    for c in cols:
        r = match_at(c, 0)
        if r: res.append(r)
else:  # walk outwards from --track (u), each search centred on the last good offset: offsets may grow past half a bay
    ca = int((a.track - u0) / px)
    for side in (1, -1):
        seq = [c for c in cols if (c - ca) * side >= 0]; seq = seq if side > 0 else seq[::-1]; centre = 0
        for c in seq:
            r = match_at(c, centre)
            if r:
                res.append(r)
                if r["ok"]: centre = int(round(r["du"] / px))
    res = sorted({r["u"]: r for r in res}.values(), key=lambda r: r["u"])
ok = [r for r in res if r["ok"]]; fit = None
if len(ok) >= 3:
    U = np.array([r["u"] for r in ok]); D = np.array([r["du"] for r in ok]); k = np.ones(len(U), bool)
    for _ in range(3):
        c1 = np.polyfit(U[k], D[k], 1); rr = D - np.polyval(c1, U); k = np.abs(rr) < max(0.04, 3 * np.median(np.abs(rr[k])))
    fit = {"slope": round(float(c1[0]), 5), "du_at_-50": round(float(np.polyval(c1, -50)), 3), "du_at_-20": round(float(np.polyval(c1, -20)), 3),
           "du_at_-80": round(float(np.polyval(c1, -80)), 3), "inliers": int(k.sum()), "rms": round(float(np.sqrt(np.mean(rr[k] ** 2))), 3),
           "dz_median": round(float(np.median([r["dz"] for r in ok])), 3)}
print(json.dumps({"n": len(res), "ok": len(ok), "fit": fit}))
for r in res: print(r)
json.dump({"rows": res, "fit": fit, "args": vars(a)}, open(a.out + ".json", "w"), indent=1)
fig, ax = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
for r in res:
    c = "C0" if r["ok"] else "0.7"; ax[0].scatter(r["u"], r["du"], color=c, s=15); ax[1].scatter(r["u"], r["dz"], color=c, s=15)
if fit:
    uu = np.linspace(min(r["u"] for r in res), max(r["u"] for r in res), 10); ax[0].plot(uu, fit["slope"] * (uu + 50) + fit["du_at_-50"], "r-")
ax[0].set_ylabel("du of B vs A (m)"); ax[1].set_ylabel("dz (m)"); ax[1].set_xlabel("u (m)"); ax[0].grid(True, lw=0.3); ax[1].grid(True, lw=0.3)
ax[0].set_title(f"{a.b} vs {a.a}"); fig.tight_layout(); fig.savefig(a.out + ".png", dpi=60)
