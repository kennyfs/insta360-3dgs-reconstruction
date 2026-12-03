#!/usr/bin/env python3
"""Straighten a part's scale drift along a corridor with the window bays of a facade (merged frame).

A corridor reconstructed from one walk can drift in scale along the walk: the 2F corridor (g2d) has a window period of
2.43 m in its left half and 2.40 m in its right half, while on the same facade the 1F corridor (f1d, the merged frame's
reference) shows 2.50 m and the exterior 2.47 m. A similarity cannot remove a drift, so this maps the part along the
corridor axis u with a smooth monotone u' = f(u) + du, and shifts it across the corridor by dv:
  - f: stretch per segment = the named part's window period there / this part's (autocorrelation of the density of small
    opaque Gaussians in a slab along the window wall at window height), linear between segment centres, integrated.
  - du: cross-correlation of the warped window profile with --ref's where both have the facade (--overlap).
  - dv: mean offset of the two corridor walls (density peaks across the corridor) against --ref's.
With --iso 1 (default) v and z are scaled by the same local stretch about the part's camera line and Gaussian sizes grow
with it, so each stretch of the corridor is a local similarity and the part still agrees with its own photos; rotations
are kept. Writes the warped part as a merged-frame PLY,
a scene dir (scene.json with warped merged-frame cameras; everything else linked) and a config with that part at sim3 = I.
Usage: m2_warp.py CONFIG.json OUT_DIR [--part g2d --ref f1d --angle 24 --seg U0,U1:PART ... --z PART=z0,z1 ...] [--ply P]
"""
import argparse, json, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, write_ply, transform_gaussians, transform_w2c  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("out")
ap.add_argument("--part", default="g2d"); ap.add_argument("--ref", default="f1d"); ap.add_argument("--angle", type=float, default=24.0)
ap.add_argument("--wall", default="8.8,10.95", help="v range of a slab holding the window wall (both parts', and the exterior's face)")
ap.add_argument("--u", default="-92,-15", help="u range of the corridor")
ap.add_argument("--seg", nargs="+", default=["-90,-58:x1sky2", "-56,-18:f1d"],
                help="U0,U1:PART: over U0..U1 this part's window period is scaled to PART's")
ap.add_argument("--overlap", default="-56,-18", help="u range where the part and --ref share the facade (shift along u)")
ap.add_argument("--across", default="8.5,14.5", help="v range holding both corridor walls (shift across)")
ap.add_argument("--z", nargs="*", default=["g2d=1.0,2.8", "f1d=-2.4,-0.6", "x1sky2=-2.6,3.2"], help="PART=z0,z1 window height band")
ap.add_argument("--iso", type=int, default=1, help="1: scale across the corridor and in height by the same local stretch "
                "(scale drift of a reconstruction is locally isotropic; stretching only along u makes the part disagree with its "
                "own photos), about the part's median camera line; Gaussian sizes grow with it. 0: along u only")
ap.add_argument("--yaw", type=int, default=1, help="1: first turn the part about the vertical through --pivot so that its "
                "window-wall line is parallel to --ref's over --overlap (a part linked to the others at one spot carries any yaw "
                "error of that link along its whole length)")
ap.add_argument("--pivot", default="-50,11.7", help="u,v of the turn: where the part is linked to the rest (the central stair)")
ap.add_argument("--umap", default="", help="JSON {knots, move}: measured along-corridor map u -> u + move(u) (window-by-window "
                "offsets against the neighbours); replaces --seg periods and the profile shift")
ap.add_argument("--ply", default="", help="PLY to warp instead of the config's (same coordinates, e.g. a retrained part)")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
cfg = json.load(open(a.config)); P = {p["name"]: p for p in cfg["parts"]}
th = np.radians(a.angle); R2 = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
rot = lambda X: np.c_[X[:, :2] @ R2.T, X[:, 2]]; unrot = lambda U: np.c_[U[:, :2] @ R2, U[:, 2]]
zr = {s.split("=")[0]: tuple(map(float, s.split("=")[1].split(","))) for s in a.z}
v0, v1 = map(float, a.wall.split(",")); u0, u1 = map(float, a.u.split(",")); ol = tuple(map(float, a.overlap.split(",")))


def surf(A):  # small opaque Gaussians (surfaces), building axes
    keep = (1 / (1 + np.exp(-A[:, 51])) > 0.3) & (np.exp(A[:, 52:55]).max(1) < 0.15)
    return rot(A[keep, :3])


def sel(U, name, lo, hi, vv):
    z0, z1 = zr[name]
    return U[(U[:, 1] > vv[0]) & (U[:, 1] < vv[1]) & (U[:, 2] > z0) & (U[:, 2] < z1) & (U[:, 0] > lo) & (U[:, 0] < hi)]


def zprof(x, lo, hi, b=0.02, sm=2):
    h = gaussian_filter1d(np.histogram(x, bins=np.arange(lo, hi + b, b))[0].astype(float), sm)
    return (h - h.mean()) / (h.std() + 1e-9)


def period(U, name, lo, hi):  # autocorrelation peak between 1.5 and 4 m, parabolic refinement
    h = zprof(sel(U, name, lo, hi, (v0, v1))[:, 0], lo, hi, 0.05, 1); ac = np.correlate(h, h, "full")[len(h) - 1:] / len(h)
    lag = np.arange(len(ac)) * 0.05; j = np.argmax(np.where((lag > 1.5) & (lag < 4), ac, -1e9))
    y0, y1, y2 = ac[j - 1:j + 2]; return (j + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)) * 0.05, float(ac[j])


load = lambda n: transform_gaussians(read_ply(P[n]["ply"])[2], P[n]["sim3"])
hd, _, A = read_ply(a.ply or P[a.part]["ply"]); A = transform_gaussians(A, P[a.part]["sim3"])
Up = surf(A); Ur = surf(load(a.ref)); other = {a.ref: Ur}


def wall_line(U, name, lo, hi):  # v = c0 + c1 u of the window wall: densest v per 2 m of u, robust line fit
    Q = sel(U, name, lo, hi, (v0, v1)); us, vs = [], []
    for b in np.arange(lo, hi, 2.0):
        q = Q[(Q[:, 0] >= b) & (Q[:, 0] < b + 2), 1]
        if len(q) < 30: continue
        h, e = np.histogram(q, bins=np.arange(v0, v1 + 0.02, 0.02)); h = np.convolve(h, np.ones(5) / 5, "same"); us.append(b + 1); vs.append(e[np.argmax(h)] + 0.01)
    us, vs = np.array(us), np.array(vs); k = np.ones(len(us), bool)
    for _ in range(3):
        c = np.polyfit(us[k], vs[k], 1); r = vs - np.polyval(c, us); k = np.abs(r) < max(0.05, 3 * np.median(np.abs(r[k])))
    return c


SY = np.eye(4)
if a.yaw:
    cr = wall_line(Ur, a.ref, *ol); cp = wall_line(Up, a.part, u0, u1)
    dyaw = float(np.arctan(cr[0]) - np.arctan(cp[0])); pu, pv = map(float, a.pivot.split(","))
    pc = unrot(np.array([[pu, pv, 0.0]]))[0]; cz, sz = np.cos(dyaw), np.sin(dyaw); Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    # turning by dyaw in building axes = turning by dyaw in the merged frame (both are about the vertical)
    SY[:3, :3] = Rz; SY[:3, 3] = pc - Rz @ pc
    print(f"yaw: {a.ref} wall slope {np.degrees(np.arctan(cr[0])):+.3f} deg, {a.part} {np.degrees(np.arctan(cp[0])):+.3f} deg -> turn "
          f"{np.degrees(dyaw):+.3f} deg about u,v {pu},{pv}", flush=True)
    A = transform_gaussians(A, SY); Up = surf(A)
if a.umap:  # measured map (window-by-window correspondences): u_target = u + move(u), piecewise linear
    um = json.load(open(a.umap)); kn, mv = np.array(um["knots"]), np.array(um["move"])
    grid = np.arange(u0 - 10, u1 + 10, 0.05); slope_l, slope_r = (mv[1] - mv[0]) / (kn[1] - kn[0]), (mv[-1] - mv[-2]) / (kn[-1] - kn[-2])
    mvg = np.interp(grid, kn, mv) + np.where(grid < kn[0], (grid - kn[0]) * slope_l, 0) + np.where(grid > kn[-1], (grid - kn[-1]) * slope_r, 0)
    F = grid + mvg; st = np.gradient(F, grid); segs = []
    print("umap: stretch", np.round(1 + np.diff(mv) / np.diff(kn), 4).tolist(), flush=True)
else:
    segs = []
    for sg in a.seg:
        rng, tgt = sg.split(":"); lo, hi = map(float, rng.split(","))
        if tgt not in other: other[tgt] = surf(load(tgt))
        pt, qt = period(other[tgt], tgt, lo, hi); pp, qp = period(Up, a.part, lo, hi); segs.append(((lo + hi) / 2, pt / pp))
        print(f"segment {lo:.0f},{hi:.0f}: {tgt} period {pt:.4f} (ac {qt:.2f}), {a.part} {pp:.4f} (ac {qp:.2f}) -> stretch {pt / pp:.4f}", flush=True)
    segs.sort(); cu = np.array([x for x, _ in segs]); cs = np.array([y for _, y in segs])
    grid = np.arange(u0 - 10, u1 + 10, 0.05); st = np.interp(grid, cu, cs)
    F = np.concatenate([[0], np.cumsum((st[1:] + st[:-1]) / 2 * 0.05)]); uc = (u0 + u1) / 2; F += uc - np.interp(uc, grid, F)
fmap = lambda u: u + np.interp(u, grid, F - grid)  # beyond the grid: the end moves carry on (no collapse onto the grid edge)
smap = lambda u: np.interp(u, grid, st) if a.iso else np.ones_like(u)
sj = json.load(open(os.path.join(P[a.part]["data"], "scene.json")))
S0 = SY @ np.array(P[a.part]["sim3"], float)  # part scene -> merged frame, turned
Cm = rot(np.array([(lambda W: -W[:3, :3].T @ W[:3, 3])(transform_w2c(f["w2c"], S0)) for f in sj["frames"]]))
vc, zc = float(np.median(Cm[:, 1])), float(np.median(Cm[:, 2])); print(f"iso {a.iso}: scaling about v {vc:.3f}, z {zc:.3f}", flush=True)
# shift along u: the warped window profile onto the reference's over the overlap
if a.umap:
    du = 0.0  # the map already places the part along u
else:
    hr = zprof(sel(Ur, a.ref, *ol, (v0, v1))[:, 0], *ol)
    Uw = Up.copy(); Uw[:, 0] = fmap(Uw[:, 0]); hw = zprof(sel(Uw, a.part, *ol, (v0, v1))[:, 0], *ol)
    cc = np.correlate(hr, hw, "full") / len(hr); lags = (np.arange(len(cc)) - (len(hr) - 1)) * 0.02
    ok = np.abs(lags) < 1.4; j = np.argmax(np.where(ok, cc, -1e9)); du = float(lags[j])
    far = ok & (np.abs(lags - du) > 0.6)
    print(f"shift along u {du:+.3f} m (corr {cc[j]:.3f}, best other {cc[far].max():.3f})", flush=True)
# shift across: the two corridor walls
vv = tuple(map(float, a.across.split(",")))


def walls(U, name):
    x = sel(U, name, *ol, vv)[:, 1]; e = np.arange(vv[0], vv[1] + 0.02, 0.02)
    h = gaussian_filter1d(np.histogram(x, bins=e)[0].astype(float), 2); pk, _ = find_peaks(h, distance=75, prominence=0.2 * h.max())
    return np.sort(e[pk[np.argsort(h[pk])[-2:]]] + 0.01)


Us = Up.copy(); sU = smap(Us[:, 0]); Us[:, 1] = vc + sU * (Us[:, 1] - vc); Us[:, 2] = zc + sU * (Us[:, 2] - zc)
wr, wp = walls(Ur, a.ref), walls(Us, a.part); dv = float(np.mean(wr - wp))
print(f"walls across: {a.ref} {np.round(wr, 3).tolist()}, {a.part} {np.round(wp, 3).tolist()} -> shift {dv:+.3f} m", flush=True)
for uu in np.linspace(u0, u1, 6): print(f"  u {uu:7.1f} -> {fmap(uu) + du:7.2f} (moved {fmap(uu) + du - uu:+.2f} m)")


def warp(X):  # merged-frame points
    U = rot(X); sU = smap(U[:, 0])
    U[:, 1] = vc + sU * (U[:, 1] - vc) + dv; U[:, 2] = zc + sU * (U[:, 2] - zc); U[:, 0] = fmap(U[:, 0]) + du; return unrot(U)


A[:, 52:55] += np.log(smap(rot(A[:, 0:3])[:, 0]))[:, None]; A[:, 0:3] = warp(A[:, 0:3]).astype(np.float32)
write_ply(os.path.join(a.out, a.part + ".ply"), hd, A)
src = P[a.part]["data"]; dst = os.path.join(a.out, "d_" + a.part); os.makedirs(dst, exist_ok=True)
for sub in os.listdir(src):
    if sub != "scene.json" and not os.path.lexists(os.path.join(dst, sub)): os.symlink(os.path.join(src, sub), os.path.join(dst, sub))
for fr in sj["frames"]:
    W = transform_w2c(fr["w2c"], S0); Rcw = W[:3, :3]; c = warp((-Rcw.T @ W[:3, 3])[None])[0]
    W[:3, 3] = -Rcw @ c; fr["w2c"] = W.tolist()
json.dump(sj, open(os.path.join(dst, "scene.json"), "w"))
new = dict(P[a.part]); new.update(ply=os.path.join(a.out, a.part + ".ply"), data=dst, sim3=np.eye(4).tolist())
cfg["parts"] = [new if p["name"] == a.part else p for p in cfg["parts"]]
json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
json.dump({"yaw_sim3": SY.tolist(), "segments": segs, "du": du, "dv": dv, "iso": a.iso, "vc": vc, "zc": zc, "angle": a.angle, "grid": [float(grid[0]), 0.05], "F": F.tolist()},
          open(os.path.join(a.out, "warp.json"), "w"))
print("WARP_DONE", flush=True)
