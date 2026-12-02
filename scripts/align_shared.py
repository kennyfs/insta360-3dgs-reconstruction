#!/usr/bin/env python3
"""Similarity transform taking scene B into scene A (scene coords = transform.json T x SfM model) from images registered
in both models under the same name (overlapping frame selections of one recording, e.g. 080 at 60-63 s).
Camera centres give a RANSAC Umeyama Sim3; the camera orientations are reported as a check.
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
rng = np.random.default_rng(0); best = None
for _ in range(3000):
    i = rng.choice(len(names), 3, replace=False); s, R, t = umeyama(cB[i], cA[i])
    e = np.linalg.norm(cA - (s * cB @ R.T + t), axis=1); inl = e < 0.05
    if best is None or inl.sum() > best.sum(): best = inl
s, R, t = umeyama(cB[best], cA[best]); e = np.linalg.norm(cA - (s * cB @ R.T + t), axis=1)
ang = [np.degrees(np.arccos(np.clip((np.trace(A[n][1].T @ R @ B[n][1]) - 1) / 2, -1, 1))) for n in names]
Tm = np.eye(4); Tm[:3, :3] = s * R; Tm[:3, 3] = t
out = {"sim3": Tm.tolist(), "scale": float(s), "n_shared": len(names), "n_inl": int(best.sum()),
       "resid_med_m": float(np.median(e[best])), "rot_err_med_deg": float(np.median(ang)),
       "baseline_m": float(np.linalg.norm(cA.max(0) - cA.min(0)))}
json.dump(out, open(sys.argv[5], "w"), indent=1); print(out)
