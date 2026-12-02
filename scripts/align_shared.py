#!/usr/bin/env python3
"""Similarity transform taking scene B into scene A (scene coords = transform.json T x SfM model) from images registered
in both models under the same name (overlapping frame selections of one recording, e.g. 080 at 60-63 s).
Rotation: chordal mean of the camera orientation pairs; scale and translation: RANSAC on camera centres.
Usage: align_shared.py MODEL_A TRANSFORM_A MODEL_B TRANSFORM_B OUT.json
"""
import json, sys
import numpy as np, pycolmap

def load(model, tf):
    r = pycolmap.Reconstruction(model); T = np.array(json.load(open(tf))["T"]); s = np.cbrt(np.linalg.det(T[:3, :3]))
    out = {}
    for im in r.images.values():
        Rwc = im.cam_from_world().rotation.matrix().T  # camera -> model world
        out[im.name] = (T[:3, :3] @ im.projection_center() + T[:3, 3], (T[:3, :3] / s) @ Rwc)
    return out

def umeyama(X, Y):
    mx, my = X.mean(0), Y.mean(0); U, D, Vt = np.linalg.svd((Y - my).T @ (X - mx))
    S = np.eye(3); S[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ S @ Vt
    s = (D * np.diag(S)).sum() / ((X - mx) ** 2).sum(); return s, R, my - s * R @ mx

A = load(sys.argv[1], sys.argv[2]); B = load(sys.argv[3], sys.argv[4])
names = sorted(set(A) & set(B)); print("shared images", len(names))
cA = np.array([A[n][0] for n in names]); cB = np.array([B[n][0] for n in names])
# Rotation from the camera orientations (chordal L2 mean of R_A R_B^T, outliers > 3 deg removed): the shared cameras
# usually lie along a short, nearly straight path, which leaves the rotation about that line undetermined by centres.
def rmean(Ms):
    U, _, Vt = np.linalg.svd(np.sum(Ms, 0)); S = np.eye(3); S[2, 2] = np.sign(np.linalg.det(U @ Vt)); return U @ S @ Vt
Rs = np.array([A[n][1] @ B[n][1].T for n in names]); R = rmean(Rs)
for _ in range(3):
    ang = np.degrees(np.arccos(np.clip((np.einsum("nij,ij->n", Rs, R) - 1) / 2, -1, 1))); R = rmean(Rs[ang < max(3.0, np.median(ang) * 3)])
ang = np.degrees(np.arccos(np.clip((np.einsum("nij,ij->n", Rs, R) - 1) / 2, -1, 1)))
# scale and translation from centres with R fixed (RANSAC on pairs)
rng = np.random.default_rng(0); best = None; Y = cA; X = cB @ R.T
for _ in range(2000):
    i, j = rng.choice(len(names), 2, replace=False)
    if np.linalg.norm(X[i] - X[j]) < 1e-6: continue
    s = np.linalg.norm(Y[i] - Y[j]) / np.linalg.norm(X[i] - X[j]); t = Y[i] - s * X[i]
    e = np.linalg.norm(Y - (s * X + t), axis=1); inl = e < 0.05
    if best is None or inl.sum() > best.sum(): best = inl
mx, my = X[best].mean(0), Y[best].mean(0); s = np.sum((Y[best] - my) * (X[best] - mx)) / np.sum((X[best] - mx) ** 2); t = my - s * mx
e = np.linalg.norm(Y - (s * X + t), axis=1)
Tm = np.eye(4); Tm[:3, :3] = s * R; Tm[:3, 3] = t
out = {"sim3": Tm.tolist(), "scale": float(s), "n_shared": len(names), "n_inl": int(best.sum()),
       "resid_med_m": float(np.median(e[best])), "rot_err_med_deg": float(np.median(ang)), "rot_err_p90_deg": float(np.percentile(ang, 90)),
       "baseline_m": float(np.linalg.norm(cA.max(0) - cA.min(0)))}
json.dump(out, open(sys.argv[5], "w"), indent=1); print(out)
