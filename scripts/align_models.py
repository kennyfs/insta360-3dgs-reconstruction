#!/usr/bin/env python3
"""Similarity transform taking model B into model A's frame. Both models must come from the same feature database
(same image ids). Each B image is localized in A: its verified matches to A images whose keypoints carry A's 3D points
give 2D-3D correspondences, and PnP + RANSAC gives its pose in A. The B camera centres and their A localizations then
give a robust Sim3.
Usage: align_models.py DB MODEL_A MODEL_B OUT.json [--min_inl 40] [--max_err 0.3]
OUT.json: {"sim3": 4x4 (A <- B, scale included), "scale", "n_loc", "n_inl", "resid_med"}
"""
import argparse, json, sqlite3
import numpy as np, pycolmap

ap = argparse.ArgumentParser()
ap.add_argument("db"); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("out")
ap.add_argument("--min_inl", type=int, default=40); ap.add_argument("--max_err", type=float, default=0.3)
ap.add_argument("--max_imgs", type=int, default=400)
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
cB, cA = [], []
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
    cA.append(r["cam_from_world"].inverse().translation); cB.append(B.images[x].projection_center())
cA = np.array(cA); cB = np.array(cB)
print("localized", len(cA), flush=True)
best = None
rng = np.random.default_rng(0)
for _ in range(2000):  # RANSAC Sim3 (Umeyama) on camera centres
    s = rng.choice(len(cA), 3, replace=False)
    X, Y = cB[s], cA[s]
    mx, my = X.mean(0), Y.mean(0); U, D, Vt = np.linalg.svd((Y - my).T @ (X - mx))
    S = np.eye(3); S[2, 2] = np.sign(np.linalg.det(U @ Vt)); Rm = U @ S @ Vt
    sc = (D * np.diag(S)).sum() / ((X - mx) ** 2).sum(); tr = my - sc * Rm @ mx
    e = np.linalg.norm(cA - (sc * cB @ Rm.T + tr), axis=1)
    inl = e < o.max_err * max(1e-6, np.median(np.linalg.norm(cA - cA.mean(0), axis=1))) / 3
    if best is None or inl.sum() > best[0].sum(): best = (inl, sc, Rm, tr)
inl = best[0]; X, Y = cB[inl], cA[inl]
mx, my = X.mean(0), Y.mean(0); U, D, Vt = np.linalg.svd((Y - my).T @ (X - mx))
S = np.eye(3); S[2, 2] = np.sign(np.linalg.det(U @ Vt)); Rm = U @ S @ Vt
sc = (D * np.diag(S)).sum() / ((X - mx) ** 2).sum(); tr = my - sc * Rm @ mx
res = np.linalg.norm(cA - (sc * cB @ Rm.T + tr), axis=1)
Tm = np.eye(4); Tm[:3, :3] = sc * Rm; Tm[:3, 3] = tr
out = {"sim3": Tm.tolist(), "scale": float(sc), "n_loc": int(len(cA)), "n_inl": int(inl.sum()),
       "resid_med": float(np.median(res[inl])), "extent_med": float(np.median(np.linalg.norm(cA - cA.mean(0), axis=1)))}
json.dump(out, open(o.out, "w"), indent=1); print(out)
