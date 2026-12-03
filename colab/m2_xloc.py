#!/usr/bin/env python3
"""Measure the offset between two parts where they saw the same place (CPU: OpenCV SIFT + PnP, merged frame).

For a frame b of part B: two frames a1, a2 of part A looking at the same spot (look-at points within --look metres,
baseline --base) are matched and triangulated with A's poses (merged frame). b's matches to a1 then give 2D-3D
correspondences and PnP + RANSAC gives b's pose as part A sees it. The difference to b's own pose (merged frame) is
B's misplacement relative to A at that spot: a translation (u along the main corridor, v across, z up) and a rotation.
Run with B = A as a control (should give ~0). Writes xloc.json (one row per localized frame) and xloc.png.
Usage: m2_xloc.py CONFIG.json OUT_DIR --a f1d --b e1d [--box u0,u1,v0,v1,z0,z1] [--n 60 --views C,L,R --angle 24]
"""
import argparse, json, os, sys, time
import numpy as np, cv2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import transform_w2c  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("out")
ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
ap.add_argument("--box", default="", help="only B frames with camera centre in this box (building axes)")
ap.add_argument("--n", type=int, default=60, help="B frames to try (spread over the candidates)")
ap.add_argument("--views", default="L1C,L1L,L1R,L0C,L0L,L0R"); ap.add_argument("--angle", type=float, default=24.0)
ap.add_argument("--look", type=float, default=4.0, help="look-at distance (m) and closeness of look-at points")
ap.add_argument("--base", default="0.4,3.0", help="baseline range a1-a2 (m)"); ap.add_argument("--far", type=float, default=12.0)
ap.add_argument("--scale", type=float, default=0.5); ap.add_argument("--min_inl", type=int, default=30)
ap.add_argument("--skip", type=int, default=30, help="control (A = B): a frames at least this many frames from b")
ap.add_argument("--tag", default="")
ap.add_argument("--tries", type=int, default=3)
ap.add_argument("--nfeat", type=int, default=4000)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); cv2.setNumThreads(2)
th = np.radians(a.angle); R2 = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]); bax = lambda X: np.r_[R2 @ X[:2], X[2]]
P = {p["name"]: p for p in json.load(open(a.config))["parts"]}; views = a.views.split(",")


def frames(name):
    p = P[name]; out = []
    for f in json.load(open(os.path.join(p["data"], "scene.json")))["frames"]:
        if f["view"] not in views: continue
        W = transform_w2c(f["w2c"], p["sim3"]); c = -W[:3, :3].T @ W[:3, 3]
        out.append(dict(img=os.path.join(p["data"], "images", f["image"]), W=W, c=c, d=W[2, :3], K=f["K"], key=f["frame_key"], view=f["view"]))
    return out


FA, FB = frames(a.a), frames(a.b)
LA = np.array([f["c"] + a.look * f["d"] for f in FA]); CA = np.array([f["c"] for f in FA]); tree = cKDTree(LA)
cand = list(range(len(FB)))
if a.box:
    bx = list(map(float, a.box.split(","))); lo, hi = np.array(bx[0::2]), np.array(bx[1::2])
    cand = [i for i in cand if np.all((bax(FB[i]["c"]) >= lo) & (bax(FB[i]["c"]) <= hi))]
cand = [i for i in cand if tree.query_ball_point(FB[i]["c"] + a.look * FB[i]["d"], a.look * 0.6)]
print(f"{a.b} frames with an {a.a} view of the same spot: {len(cand)}", flush=True)
cand = [cand[i] for i in np.linspace(0, len(cand) - 1, min(a.n, len(cand))).astype(int)] if cand else []
sift = cv2.SIFT_create(a.nfeat); bf = cv2.BFMatcher(cv2.NORM_L2); cache = {}
b0, b1 = map(float, a.base.split(","))


def feat(f):
    if f["img"] not in cache:
        im = cv2.imread(f["img"], cv2.IMREAD_GRAYSCALE); im = cv2.resize(im, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)
        kp, de = sift.detectAndCompute(im, None); cache[f["img"]] = (np.float32([k.pt for k in kp]), de)
        if len(cache) > 400: cache.pop(next(iter(cache)))
    return cache[f["img"]]


def Kmat(f):
    fx, fy, cx, cy = (v * a.scale for v in f["K"]); return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])


def match(d1, d2):
    if d1 is None or d2 is None or len(d1) < 10 or len(d2) < 10: return np.zeros((0, 2), int)
    mm = bf.knnMatch(d1, d2, k=2); return np.array([(m.queryIdx, m.trainIdx) for m, n in (x for x in mm if len(x) == 2) if m.distance < 0.75 * n.distance], int).reshape(-1, 2)


def attempt(fb, a1, a2):
    (k1, d1), (k2, d2), (kb, db) = feat(FA[a1]), feat(FA[a2]), feat(fb)
    m12 = match(d1, d2)
    if len(m12) < 40: fail("a1a2_matches"); return None
    K1, K2, Kb = Kmat(FA[a1]), Kmat(FA[a2]), Kmat(fb)
    P1 = K1 @ FA[a1]["W"][:3]; P2 = K2 @ FA[a2]["W"][:3]
    X = cv2.triangulatePoints(P1, P2, k1[m12[:, 0]].T.astype(np.float64), k2[m12[:, 1]].T.astype(np.float64)); X = (X[:3] / X[3]).T
    ok = np.ones(len(X), bool)
    for Pm, kk, idx in ((P1, k1, m12[:, 0]), (P2, k2, m12[:, 1])):
        x = (Pm @ np.c_[X, np.ones(len(X))].T).T; ok &= (x[:, 2] > 0.2) & (np.linalg.norm(x[:, :2] / x[:, 2:3] - kk[idx], axis=1) < 1.5)
    ok &= np.linalg.norm(X - CA[a1], axis=1) < 25
    pts = {int(i): X[n] for n, i in enumerate(m12[:, 0]) if ok[n]}
    if len(pts) < a.min_inl: fail("triangulated"); return None
    mb = match(db, d1); mb = mb[[int(j) in pts for j in mb[:, 1]]] if len(mb) else mb
    if len(mb) < a.min_inl: fail("b_matches"); return None
    obj = np.array([pts[int(j)] for j in mb[:, 1]]); img = kb[mb[:, 0]].astype(np.float64)
    okp, rv, tv, inl = cv2.solvePnPRansac(obj, img, Kb, None, reprojectionError=3.0, iterationsCount=3000, confidence=0.999,
                                         flags=cv2.SOLVEPNP_EPNP)
    if not okp or inl is None or len(inl) < a.min_inl: fail("pnp"); return None
    rv, tv = cv2.solvePnPRefineLM(obj[inl[:, 0]], img[inl[:, 0]], Kb, None, rv, tv)
    Rb = cv2.Rodrigues(rv)[0]; cb = -Rb.T @ tv[:, 0]
    dR = Rot.from_matrix(Rb @ fb["W"][:3, :3].T); off = bax(cb) - bax(fb["c"])
    return {"key": fb["key"], "view": fb["view"], "a1": FA[a1]["key"], "a2": FA[a2]["key"], "uvz": bax(fb["c"]).round(3).tolist(),
                 "offset_uvz": off.round(4).tolist(), "rot_deg": round(float(np.degrees(dR.magnitude())), 3),
                 "rotvec_deg": np.degrees(dR.as_rotvec()).round(3).tolist(), "n_3d": len(pts), "n_pnp": int(len(inl)),
                 "depth_med": round(float(np.median(np.linalg.norm(obj[inl[:, 0]] - cb, axis=1))), 2)}


rows = []; t0 = time.time(); why = {}
fail = lambda r: why.__setitem__(r, why.get(r, 0) + 1)
for bi in cand:
    fb = FB[bi]; near = tree.query_ball_point(fb["c"] + a.look * fb["d"], a.look * 0.6)
    near = [j for j in near if np.linalg.norm(CA[j] - fb["c"]) < a.far and FA[j]["d"] @ fb["d"] > np.cos(np.radians(45))]
    if a.a == a.b: near = [j for j in near if abs(j - bi) >= a.skip * 1]  # control: not the frame itself or its neighbours
    if len(near) < 2: fail("no_a_pair"); continue
    near.sort(key=lambda j: np.linalg.norm(LA[j] - (fb["c"] + a.look * fb["d"])))
    best = None
    for a1 in near[:a.tries]:  # a few a1 candidates; keep the one with most PnP inliers
        a2 = next((j for j in near if j != a1 and b0 < np.linalg.norm(CA[j] - CA[a1]) < b1), None)
        if a2 is None: fail("no_baseline"); continue
        r = attempt(fb, a1, a2)
        if r is not None and (best is None or r["n_pnp"] > best["n_pnp"]): best = r
    if best is None: continue
    rows.append(best); r = best
    print(f"{fb['key']} {fb['view']} at u {r['uvz'][0]:.1f}: offset {r['offset_uvz']} m, rot {r['rot_deg']:.2f} deg, "
          f"{r['n_pnp']} inliers, depth {r['depth_med']} m", flush=True)


tag = a.tag or f"{a.b}_in_{a.a}"
if rows:
    O = np.array([r["offset_uvz"] for r in rows]); Rr = np.array([r["rot_deg"] for r in rows])
    s = {"n": len(rows), "offset_median_uvz": np.median(O, 0).round(3).tolist(), "offset_mad_uvz": np.median(np.abs(O - np.median(O, 0)), 0).round(3).tolist(),
         "rot_median_deg": round(float(np.median(Rr)), 3)}
else: s = {"n": 0}
s["fail"] = why
print(tag, json.dumps(s), f"{time.time() - t0:.0f}s", flush=True)
json.dump({"summary": s, "rows": rows, "args": vars(a)}, open(os.path.join(a.out, f"xloc_{tag}.json"), "w"), indent=1)
if rows:
    U = np.array([r["uvz"] for r in rows]); fig, ax = plt.subplots(1, 2, figsize=(18, 6))
    for k, nm in enumerate("uvz"): ax[0].scatter(U[:, 0], O[:, k], s=12, label=f"offset {nm}")
    ax[0].axhline(0, color="k", lw=0.5); ax[0].set_xlabel("u of the B camera (m)"); ax[0].set_ylabel("m"); ax[0].legend(); ax[0].set_title(tag)
    ax[1].scatter(U[:, 0], Rr, s=12); ax[1].set_xlabel("u (m)"); ax[1].set_ylabel("rotation (deg)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f"xloc_{tag}.png"), dpi=60)
