#!/usr/bin/env python3
"""Similarity transform taking model B into model A's frame. Both models must come from the same feature database
(same image ids). Each B image is localized in A: its verified matches to A images whose keypoints carry A's 3D points
give 2D-3D correspondences, and PnP + RANSAC gives its pose in A. The B camera centres and their A localizations then
give a robust Sim3.
Usage: align_models.py DB MODEL_A MODEL_B OUT.json [--min_inl 40] [--max_err 0.3]
OUT.json: {"sim3": 4x4 (A <- B, scale included; between scenes with --ta/--tb), "scale", "n_loc", "n_inl", residuals}
Rotation: chordal mean of localized vs model orientations; scale/translation: RANSAC on centres (rotation fixed).
"""
import argparse, json, sqlite3
import numpy as np, pycolmap

ap = argparse.ArgumentParser()
ap.add_argument("db"); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("out")
ap.add_argument("--min_inl", type=int, default=40); ap.add_argument("--max_err", type=float, default=0.3)
ap.add_argument("--max_imgs", type=int, default=400)
ap.add_argument("--ta", default="", help="transform.json of scene A (scene = T x model); with --tb the Sim3 is between scenes")
ap.add_argument("--tb", default="")
o = ap.parse_args()
A = pycolmap.Reconstruction(o.a); B = pycolmap.Reconstruction(o.b)
regA = {i for i, im in A.images.items()}; regB = {i for i, im in B.images.items()}
db = sqlite3.connect(f"file:{o.db}?mode=ro", uri=True); M = 2147483647
cand = {}
for pid, rows, data in db.execute("SELECT pair_id, rows, data FROM two_view_geometries WHERE rows >= 15"):
    i, j = divmod(pid, M)
    for x, y, flip in ((i, j, False), (j, i, True)):
        if x in regB and y in regA and x not in regA:
            cand.setdefault(x, []).append((y, flip, data, rows))
print("B images with matches to A:", len(cand), flush=True)
def kps(iid):
    r = db.execute("SELECT rows, cols, data FROM keypoints WHERE image_id=?", (iid,)).fetchone()
    return np.frombuffer(r[2], np.float32).reshape(r[0], r[1])[:, :2]
order = sorted(cand, key=lambda x: -sum(c[3] for c in cand[x]))[: o.max_imgs]
cB, cA, RB, RA = [], [], [], []
for x in order:
    k = kps(x); p2, p3 = [], []; seen = set()
    for y, flip, data, rows in cand[x]:
        m = np.frombuffer(data, np.uint32).reshape(-1, 2)
        if flip: m = m[:, ::-1]  # columns: (x keypoint, y keypoint)
        imA = A.images[y]
        for kx, ky in m:
            if kx in seen: continue
            pt = imA.points2D[int(ky)]
            if pt.has_point3D():
                seen.add(kx); p2.append(k[kx] + 0.5); p3.append(A.points3D[pt.point3D_id].xyz)
    if len(p2) < o.min_inl: continue
    cam = B.cameras[B.images[x].camera_id]
    r = pycolmap.estimate_and_refine_absolute_pose(np.array(p2, np.float64), np.array(p3), cam)
    if r is None or r["num_inliers"] < o.min_inl: continue
    cw = r["cam_from_world"]; RA.append(cw.rotation.matrix().T); cA.append(cw.inverse().translation)
    bw = B.images[x].cam_from_world(); RB.append(bw.rotation.matrix().T); cB.append(B.images[x].projection_center())
cA, cB, RA, RB = map(np.array, (cA, cB, RA, RB))
print("localized", len(cA), flush=True)
assert len(cA) >= 3, "too few localized images"
def toscene(tf, c, R):
    if not tf: return c, R
    T = np.array(json.load(open(tf))["T"]); s = np.cbrt(np.linalg.det(T[:3, :3]))
    return c @ T[:3, :3].T + T[:3, 3], np.einsum("ij,njk->nik", T[:3, :3] / s, R)
cA, RA = toscene(o.ta, cA, RA); cB, RB = toscene(o.tb, cB, RB)
# rotation: chordal mean of RA RB^T (robust); scale + translation: RANSAC on centres with R fixed
def rmean(Ms):
    U, _, Vt = np.linalg.svd(np.sum(Ms, 0)); S = np.eye(3); S[2, 2] = np.sign(np.linalg.det(U @ Vt)); return U @ S @ Vt
Rs = np.einsum("nij,nkj->nik", RA, RB); R = rmean(Rs)
for _ in range(3):
    ang = np.degrees(np.arccos(np.clip((np.einsum("nij,ij->n", Rs, R) - 1) / 2, -1, 1))); R = rmean(Rs[ang < max(2.0, 3 * np.median(ang))])
ang = np.degrees(np.arccos(np.clip((np.einsum("nij,ij->n", Rs, R) - 1) / 2, -1, 1)))
X = cB @ R.T; Y = cA; ext = np.median(np.linalg.norm(Y - Y.mean(0), axis=1)); thr = max(0.05, o.max_err * ext / 10)
rng = np.random.default_rng(0); best = None
for _ in range(3000):
    i, j = rng.choice(len(X), 2, replace=False)
    if np.linalg.norm(X[i] - X[j]) < 1e-9: continue
    sc = np.linalg.norm(Y[i] - Y[j]) / np.linalg.norm(X[i] - X[j]); tr = Y[i] - sc * X[i]
    inl = np.linalg.norm(Y - (sc * X + tr), axis=1) < thr
    if best is None or inl.sum() > best.sum(): best = inl
mx, my = X[best].mean(0), Y[best].mean(0); sc = np.sum((Y[best] - my) * (X[best] - mx)) / np.sum((X[best] - mx) ** 2); tr = my - sc * mx
res = np.linalg.norm(Y - (sc * X + tr), axis=1)
Tm = np.eye(4); Tm[:3, :3] = sc * R; Tm[:3, 3] = tr
out = {"sim3": Tm.tolist(), "scale": float(sc), "n_loc": int(len(cA)), "n_inl": int(best.sum()), "inl_thr": float(thr),
       "resid_med": float(np.median(res[best])), "rot_err_med_deg": float(np.median(ang)), "rot_err_p90_deg": float(np.percentile(ang, 90)),
       "extent_med": float(ext), "frames": sorted({B.images[x].name.split("/")[1][:10] for x in order})[:0], "scene_space": bool(o.ta and o.tb)}
json.dump(out, open(o.out, "w"), indent=1); print(out)
