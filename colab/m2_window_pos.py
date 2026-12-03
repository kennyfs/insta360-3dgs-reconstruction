#!/usr/bin/env python3
"""Window positions along a facade elevation (m2_facade / m2_ortho_photo .npz), and window-by-window offsets between parts.

Per column, a window indicator in the window's height band: brightness (seen from inside the glass is bright) or darkness
(--dark: from outside it is dark), normalised along the wall. A window = a run of columns above the midpoint between the
local pier level and window level; its left and right edges are the half-level crossings (sub-pixel), centre and width
follow. Windows of two elevations are paired nearest-first starting at --anchor (a u where both agree within half a bay)
and walking outwards, so offsets larger than half a bay far from the anchor still pair correctly.
Usage: m2_window_pos.py OUT A.npz[:dark][@z0,z1] B.npz[:dark][@z0,z1] [C.npz ...] [--band z0,z1 (m) --anchor -50]
Prints per window: u_A, du of B (and C ...) vs A, width; writes OUT.json and OUT.png (du vs u).
"""
import argparse, json
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("files", nargs="+")
ap.add_argument("--band", default="", help="height band of the window panes (m, absolute z); default: middle 60%% of covered rows")
ap.add_argument("--gap", type=float, default=0.3, help="dark gaps up to this wide inside a window are bridged (mullions)")
ap.add_argument("--anchor", type=float, default=-50.0); ap.add_argument("--min_w", type=float, default=0.6); ap.add_argument("--max_w", type=float, default=1.8)
a = ap.parse_args()


def windows(path):
    path, _, band = path.partition("@"); f, _, mode = path.partition(":"); D = np.load(f); px, u0, z1 = float(D["px"]), float(D["u0"]), float(D["z1"])
    band = band or a.band
    lum = D["rgb"].astype(float).mean(2); cov = 1 - np.exp(-D["w"].astype(float)); H, W = lum.shape
    if band:
        b0, b1 = map(float, band.split(",")); r0, r1 = int((z1 - b1) / px), int((z1 - b0) / px)
    else:
        rows = np.nonzero(cov.mean(1) > 0.3)[0]; r0, r1 = rows[0] + int(0.2 * len(rows)), rows[0] + int(0.8 * len(rows))
    L = lum[r0:r1]; C = cov[r0:r1] > 0.5
    col = np.where(C.sum(0) > 0.2 * (r1 - r0), (L * C).sum(0) / np.maximum(C.sum(0), 1), np.nan)
    if mode == "dark": col = 1 - col
    ok = ~np.isnan(col); x = np.interp(np.arange(W), np.nonzero(ok)[0], col[ok]); x = gaussian_filter1d(x, 2)
    lo = gaussian_filter1d(np.array([x[max(0, i - int(1.5 / px)):i + int(1.5 / px)].min() for i in range(W)]), 20)  # pier level
    hi = gaussian_filter1d(np.array([x[max(0, i - int(1.5 / px)):i + int(1.5 / px)].max() for i in range(W)]), 20)
    mid = (lo + hi) / 2; above = (x > mid) & ok & (hi - lo > 0.08)
    from scipy.ndimage import binary_closing
    above = binary_closing(above, np.ones(int(a.gap / px) + 1, bool))  # bridge mullions and glazing bars inside a window
    out = []; i = 0
    while i < W:
        if not above[i]: i += 1; continue
        j = i
        while j + 1 < W and above[j + 1]: j += 1
        def cross(k0, k1):  # sub-pixel crossing of mid between columns k0 (below) and k1 (above)
            if k0 < 0 or k0 >= W: return float(k1)
            d0, d1 = x[k0] - mid[k0], x[k1] - mid[k1]; return k0 + d0 / (d0 - d1 + 1e-12) * (k1 - k0)
        l, r = cross(i - 1, i), cross(j + 1, j); wdt = (r - l) * px
        if a.min_w < wdt < a.max_w and ok[max(i - 3, 0):min(j + 4, W)].mean() > 0.8:
            out.append({"u": u0 + (l + r) / 2 * px + px / 2, "w": wdt, "l": u0 + l * px, "r": u0 + r * px})
        i = j + 1
    return out


Ws = [windows(f) for f in a.files]; names = [f.split("/")[-1].split(".npz")[0] + ("(dark)" if ":dark" in f else "") for f in a.files]
for n, w in zip(names, Ws): print(n, len(w), "windows, width median", round(float(np.median([x["w"] for x in w])), 3) if w else "-")
A = Ws[0]; res = {"names": names, "windows": [w for w in Ws], "pairs": {}}
fig, ax = plt.subplots(figsize=(16, 6))
for k in range(1, len(Ws)):
    B = Ws[k]; ua = np.array([x["u"] for x in A]); ub = np.array([x["u"] for x in B]); pairs = []
    if len(ua) and len(ub):
        for side in (1, -1):  # walk outwards from the anchor, carrying the current offset
            idx = [i for i in np.argsort(ua) if (ua[i] - a.anchor) * side >= 0]; idx = idx if side > 0 else idx[::-1]
            off = 0.0
            for i in idx:
                j = int(np.argmin(np.abs(ub - (ua[i] + off))))
                d = ub[j] - ua[i]
                if abs(d - off) < 0.6:
                    pairs.append((float(ua[i]), float(d), float(B[j]["w"] - A[i]["w"]))); off = d
        pairs = sorted(set(pairs))
    res["pairs"][names[k]] = pairs
    print(f"{names[k]} vs {names[0]}: {len(pairs)} windows paired")
    print("   " + "  ".join(f"{u:.1f}:{d:+.2f}" for u, d, _ in pairs))
    if pairs: ax.plot([p[0] for p in pairs], [p[1] for p in pairs], "o-", label=f"{names[k]} - {names[0]}")
ax.axhline(0, color="k", lw=0.5); ax.grid(True, lw=0.3); ax.legend(); ax.set_xlabel("u of the window (m)"); ax.set_ylabel("offset along the wall (m)")
fig.tight_layout(); fig.savefig(a.out + ".png", dpi=60); json.dump(res, open(a.out + ".json", "w"), indent=1)
