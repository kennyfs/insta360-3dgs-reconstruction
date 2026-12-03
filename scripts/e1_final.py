#!/usr/bin/env python3
"""Final e1 cameras and start Gaussians from a re-run SfM placed on its upper anchors (CPU).

The re-run (resfm_align.py output) is right above the stair break (placed on the 2F corridor), while below it the old
poses are right (1F matches the 1F corridor). Per frame of the old scene:
  upper cluster (new model, after the last big jump on the way up)  -> new pose
  registered below the break / not registered                       -> old pose; frames of the climb just before the
      break get a translation ramp up to the new placement's offset at the break, so the stair has no step
  unregistered frames inside the upper cluster                       -> pose interpolated from the nearest neighbours
Then storey corrections (building axes, weight ramps over z), applied to camera centres and Gaussians alike:
  X' = p + (1 + (s - 1) w) (X - p) + w t,  w = clip((z - z0) / (z1 - z0), 0, 1)   (z before any correction)
Start Gaussians: the old model split at --split_z; the upper part moved by the old->new similarity of the upper cameras.
Usage: e1_final.py ALIGNED_DIR OUT --old SCENE.json@CONFIG --ply OLD.ply --corr C.json [C2.json ...] [--split_z 0.95]
  C.json: {"scale", "pivot_uvz", "shift_uvz", "blend_z": [z0, z1]}
"""
import argparse, json, os, sys
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gs_xform import read_ply, write_ply, transform_gaussians, transform_w2c  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("aligned"); ap.add_argument("out")
ap.add_argument("--old", required=True); ap.add_argument("--ply", required=True); ap.add_argument("--corr", nargs="*", default=[])
ap.add_argument("--split_z", type=float, default=0.95); ap.add_argument("--jump", type=float, default=0.8, help="m between frames")
ap.add_argument("--ramp", type=int, default=90, help="frames of the climb before the break that take the ramp")
ap.add_argument("--angle", type=float, default=24.0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
th = np.radians(a.angle); RB = np.array([[np.cos(th), np.sin(th), 0], [-np.sin(th), np.cos(th), 0], [0, 0, 1]])
cen = lambda W: -np.asarray(W)[:3, :3].T @ np.asarray(W)[:3, 3]  # noqa: E731
sp, _, cp = a.old.partition("@"); old = json.load(open(sp)); S0 = np.array({p["name"]: p for p in json.load(open(cp))["parts"]}["e1d"]["sim3"])
new = json.load(open(os.path.join(a.aligned, "scene.json")))
OW = {(f["frame_key"], f["view"]): np.asarray(transform_w2c(f["w2c"], S0)) for f in old["frames"]}
NW = {(f["frame_key"], f["view"]): np.asarray(f["w2c"], float) for f in new["frames"]}
keys = sorted({f["frame_key"] for f in old["frames"]}, key=lambda k: (k[:3], int(k[4:])))
views = sorted({f["view"] for f in old["frames"]})
# break: the lower part of the re-run is mis-scaled but continuous with the upper part, so the two placements cross
# on the stair: the break is the 080 frame of the 1F->2F climb (old z between -1.5 and 1.7) where new and old agree best;
# after it (and every frame of the other segments) the new model is used.
k080 = [k for k in keys if k[:3] == "080"]
cand = [k for k in k080 if (k, "L1C") in NW and -1.5 < (RB @ cen(OW[(k, "L1C")]))[2] < 1.7]
dist = {k: float(np.linalg.norm(cen(NW[(k, "L1C")]) - cen(OW[(k, "L1C")]))) for k in cand}
first_up = min(dist, key=dist.get); ib = k080.index(first_up)
up = {k for k in keys if (k, "L1C") in NW and (k[:3] != "080" or k080.index(k) >= ib)}
print("new-old distance along the climb:", [(k[4:], round(dist[k], 2)) for k in cand[::max(1, len(cand) // 12)]])
# break: first upper frame of 080 (the climb); offset there
off = cen(NW[(first_up, "L1C")]) - cen(OW[(first_up, "L1C")])
print("break at", first_up, "offset new-old (u,v,z)", (RB @ off).round(3), "; upper frames", len(up))


def interp(k):  # unregistered frame inside the upper cluster: slerp/lerp between the nearest registered frames of its segment
    seg = [x for x in keys if x[:3] == k[:3]]; i = seg.index(k); lo = hi = None
    for j in range(i - 1, max(-1, i - 6), -1):
        if seg[j] in up: lo = seg[j]; break
    for j in range(i + 1, min(len(seg), i + 6)):
        if seg[j] in up: hi = seg[j]; break
    if lo is None or hi is None: return None
    t = (int(k[4:]) - int(lo[4:])) / (int(hi[4:]) - int(lo[4:])); out = {}
    for v in views:
        if (lo, v) not in NW or (hi, v) not in NW: return None
        A_, B_ = NW[(lo, v)], NW[(hi, v)]; R = Slerp([0, 1], Rotation.from_matrix([A_[:3, :3], B_[:3, :3]]))(t).as_matrix()
        c = (1 - t) * cen(A_) + t * cen(B_); W = np.eye(4); W[:3, :3] = R; W[:3, 3] = -R @ c; out[v] = W
    return out


corrs = [json.load(open(c)) for c in a.corr]


def corr_pts(X):  # merged-frame points -> corrected points, per-point scale factor
    U = X @ RB.T; z0 = U[:, 2].copy(); sf = np.ones(len(X))
    for c in corrs:
        w = np.clip((z0 - c["blend_z"][0]) / (c["blend_z"][1] - c["blend_z"][0]), 0, 1); s = 1 + (c["scale"] - 1) * w
        p = np.array(c["pivot_uvz"]); U = p + s[:, None] * (U - p) + w[:, None] * np.array(c["shift_uvz"]); sf *= s
    return U @ RB, sf


def set_centre(W, c):
    W = W.copy(); W[:3, 3] = -W[:3, :3] @ c; return W


frames, stat = [], {"new": 0, "interp": 0, "old": 0, "ramp": 0, "dropped": 0}
segkeys = {}
for k in keys:
    if k in up: src = {v: NW[(k, v)] for v in views if (k, v) in NW}; how = "new"
    else:
        in_up_span = any(k[:3] == x[:3] for x in up) and k[:3] != "080" or (k[:3] == "080" and k080.index(k) > ib)
        src = interp(k) if in_up_span else None; how = "interp"
        if src is None:
            if in_up_span: stat["dropped"] += 1; continue
            src = {v: OW[(k, v)] for v in views if (k, v) in OW}; how = "old"
            if k[:3] == "080" and ib - a.ramp <= k080.index(k) < ib:
                w = 1 - (ib - k080.index(k)) / a.ramp; src = {v: set_centre(W, cen(W) + w * off) for v, W in src.items()}; how = "ramp"
    stat[how] += 1; segkeys[k] = how
    for f in old["frames"]:
        pass
    for v, W in src.items():
        c2, _ = corr_pts(cen(W)[None]); frames.append((k, v, set_centre(W, c2[0])))
print("frames:", stat)
byk = {(f["frame_key"], f["view"]): f for f in old["frames"]}
out = []
for k, v, W in frames:
    if (k, v) not in byk: continue
    g = dict(byk[(k, v)]); g["w2c"] = W.tolist(); out.append(g)
sj = dict(old); sj["frames"] = out; json.dump(sj, open(os.path.join(a.out, "scene.json"), "w"))
od = os.path.dirname(sp)
for sub in os.listdir(od):
    if sub not in ("scene.json", "points.npy") and not os.path.lexists(os.path.join(a.out, sub)): os.symlink(os.path.join(od, sub), os.path.join(a.out, sub))
# speed check along 080/081 (L1C, consecutive kept frames)
for seg in ("080", "081"):
    ks = [k for k in keys if k[:3] == seg and k in segkeys]; C = np.array([cen(W) for k, v, W in frames if v == "L1C" and k[:3] == seg])
    d = np.linalg.norm(np.diff(C, axis=0), axis=1); j = np.argsort(d)[-3:]
    print(f"  {seg}: step median {np.median(d):.3f} m, largest {[(ks[i], ks[i + 1], round(float(d[i]), 2)) for i in j]}")
# start Gaussians
ups = [k for k in up if (k, "L1C") in OW and (RB @ cen(OW[(k, "L1C")]))[2] > 0.5]; X = np.array([cen(OW[(k, "L1C")]) for k in ups]); Y = np.array([cen(NW[(k, "L1C")]) for k in ups])
mx, my = X.mean(0), Y.mean(0); U_, D_, Vt = np.linalg.svd((Y - my).T @ (X - mx) / len(X)); E = np.eye(3); E[2, 2] = np.sign(np.linalg.det(U_ @ Vt))
R = U_ @ E @ Vt; s = np.trace(np.diag(D_) @ E) / (X - mx).var(0).sum(); S = np.eye(4); S[:3, :3] = s * R; S[:3, 3] = my - s * R @ mx
r = np.linalg.norm(X @ S[:3, :3].T + S[:3, 3] - Y, axis=1); print(f"old->new upper similarity: scale {s:.4f}, rms {np.sqrt((r ** 2).mean()):.3f} m, max {r.max():.2f}")
hd, _, G = read_ply(a.ply); G = transform_gaussians(G, S0); upm = (G[:, :3] @ RB.T)[:, 2] > a.split_z
G[upm] = transform_gaussians(G[upm], S)
X2, sf = corr_pts(G[:, :3].astype(np.float64)); G[:, :3] = X2; G[:, 52:55] += np.log(sf)[:, None]
write_ply(os.path.join(a.out, "e1d.ply"), hd, G)
json.dump({"stat": stat, "break": first_up, "offset": off.tolist(), "S_old2new_up": S.tolist(), "corr": corrs}, open(os.path.join(a.out, "final.json"), "w"), indent=1)
print("wrote", a.out, len(out), "views,", len(G), "Gaussians")
