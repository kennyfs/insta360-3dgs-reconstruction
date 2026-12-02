#!/usr/bin/env python3
"""Merge separately trained 3DGS scenes into one: each scene is moved into a common frame by its Sim3, and every point
of space is owned by the scene whose capture camera is nearest, so each scene contributes the region it saw best.
Positions, rotations, log-scales and the view-dependent SH (degree 1-3, rotated per band) are transformed.
Usage: merge_scenes.py CONFIG.json OUT_DIR
CONFIG: {"scenes": [{"name", "ply" (scene coords), "scene_json", "sim3": 4x4 (common <- scene)}, ...],
         "rule": "detail" | "nearest", "voxel": 0.5, "air_r": 0.35, "air_down": 0.9, "air_up": 0.4}
Ownership rules:
  detail  - a voxel belongs to the scene that reconstructed it in most detail: sum over its Gaussians of
            opacity / (largest axis + 2 cm), box-smoothed over 3x3x3 voxels. A courtyard seen through corridor windows
            stays with whichever scene saw it sharply, even when another scene's camera is nearer.
  nearest - the scene whose capture camera is nearest.
Air: a Gaussian inside another scene's walking corridor (within air_r horizontally of one of its cameras, from
air_down below to air_up above the camera) is dropped, so the merged scene has no obstacles on any capture path.
OUT_DIR: scene.ply (merged), scene.json (L1C frames of every scene in the common frame, by frame_key), merge.json
"""
import json, os, sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

C1 = 0.4886025119029199
C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658,
      1.445305721320277, -0.5900435899266435]

def sh_basis(d):  # 3DGS / gsplat real SH, coefficients 1..15
    x, y, z = d[:, 0], d[:, 1], d[:, 2]; xx, yy, zz = x * x, y * y, z * z
    return np.stack([-C1 * y, C1 * z, -C1 * x,
                     C2[0] * x * y, C2[1] * y * z, C2[2] * (2 * zz - xx - yy), C2[3] * x * z, C2[4] * (xx - yy),
                     C3[0] * y * (3 * xx - yy), C3[1] * x * y * z, C3[2] * y * (4 * zz - xx - yy),
                     C3[3] * z * (2 * zz - 3 * xx - 3 * yy), C3[4] * x * (4 * zz - xx - yy), C3[5] * z * (xx - yy),
                     C3[6] * x * (xx - 3 * yy)], 1)

def sh_rot(R):  # 15x15 block-diagonal M with Y(d') M = Y(R^T d'), so new coefs = M @ old coefs
    d = np.random.default_rng(0).normal(size=(4000, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    Yn, Yo = sh_basis(d), sh_basis(d @ R)  # d @ R = (R^T d) per row
    M = np.zeros((15, 15))
    for a, b in ((0, 3), (3, 8), (8, 15)):
        M[a:b, a:b] = np.linalg.lstsq(Yn[:, a:b], Yo[:, a:b], rcond=None)[0]
    return M

def read_ply(p):
    f = open(p, "rb"); h = b""
    while not h.endswith(b"end_header\n"): h += f.readline()
    hd = h.decode(); n = int(hd.split("element vertex ")[1].split()[0])
    names = [l.split()[-1] for l in hd.splitlines() if l.startswith("property float")]
    A = np.frombuffer(f.read(n * len(names) * 4), np.float32).reshape(n, len(names))
    if "nx" in names:  # Spirula PLYs carry unused normals; drop them so the column layout matches gsplat exports
        keep = [i for i, nm in enumerate(names) if nm not in ("nx", "ny", "nz")]
        hd = "".join(l + "\n" for l in hd.splitlines() if l not in ("property float nx", "property float ny", "property float nz"))
        names = [names[i] for i in keep]; A = A[:, keep]
    return hd, names, A.copy()

cfg = json.load(open(sys.argv[1])); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
frames, cams, owner_of_cam = [], [], []
for k, s in enumerate(cfg["scenes"]):
    S = np.array(s["sim3"]); sc = np.cbrt(np.linalg.det(S[:3, :3])); R = S[:3, :3] / sc; t = S[:3, 3]; s["_S"] = (sc, R, t)
    for f in json.load(open(s["scene_json"]))["frames"]:
        if f["view"] != "L1C": continue
        W = np.array(f["w2c"]); Rcw, tcw = W[:3, :3], W[:3, 3]; c = -Rcw.T @ tcw
        c2 = sc * R @ c + t; Rcw2 = Rcw @ R.T
        W2 = np.eye(4); W2[:3, :3] = Rcw2; W2[:3, 3] = -Rcw2 @ c2
        frames.append(dict(f, w2c=W2.tolist(), scene=s["name"])); cams.append(c2); owner_of_cam.append(k)
cams = np.array(cams); owner_of_cam = np.array(owner_of_cam); tree = cKDTree(cams)
hd0 = None; data = []
for k, s in enumerate(cfg["scenes"]):
    hd, names, A = read_ply(s["ply"]); hd0 = hd0 or hd; assert len(names) == 59, names
    sc, R, t = s["_S"]
    A[:, 0:3] = sc * A[:, 0:3] @ R.T + t
    q = A[:, 55:59]; q = q / np.linalg.norm(q, axis=1, keepdims=True)
    qn = (Rot.from_matrix(R) * Rot.from_quat(q[:, [1, 2, 3, 0]])).as_quat()
    A[:, 55:59] = qn[:, [3, 0, 1, 2]]
    A[:, 52:55] += np.log(sc)
    M = sh_rot(R)
    for ch in range(3):
        A[:, 6 + 15 * ch: 6 + 15 * (ch + 1)] = A[:, 6 + 15 * ch: 6 + 15 * (ch + 1)] @ M.T
    data.append(A)
rule = cfg.get("rule", "detail"); vs = cfg.get("voxel", 0.5); K = len(data)
if rule == "detail":
    from scipy.ndimage import uniform_filter
    lo = np.min([A[:, :3].min(0) for A in data], 0); hi = np.max([A[:, :3].max(0) for A in data], 0)
    lo = np.maximum(lo, np.percentile(cams, 0, axis=0) - 60); hi = np.minimum(hi, np.percentile(cams, 100, axis=0) + 60)
    shape = np.ceil((hi - lo) / vs).astype(int) + 1; print("grid", shape, flush=True)
    score = np.zeros((K, *shape), np.float32); vox = []
    for k, A in enumerate(data):
        v = np.clip(((A[:, :3] - lo) / vs).astype(int), 0, shape - 1); vox.append(v)
        w = 1 / (1 + np.exp(-A[:, 51])) / (np.exp(A[:, 52:55]).max(1) + 0.02)
        np.add.at(score[k], (v[:, 0], v[:, 1], v[:, 2]), w.astype(np.float32))
        score[k] = uniform_filter(score[k], 3, mode="constant")
    best = score.argmax(0)
    owns = [best[v[:, 0], v[:, 1], v[:, 2]] == k for k, v in enumerate(vox)]
else:
    owns = [owner_of_cam[tree.query(A[:, :3])[1]] == k for k, A in enumerate(data)]
ar, ad, au = cfg.get("air_r", 0.35), cfg.get("air_down", 0.9), cfg.get("air_up", 0.4)
parts = []; stats = {}
for k, (s, A, own) in enumerate(zip(cfg["scenes"], data, owns)):
    air = np.zeros(len(A), bool)
    if ar > 0:
        oc = cams[owner_of_cam != k]; t2 = cKDTree(oc[:, :2])
        for i, js in enumerate(t2.query_ball_point(A[:, :2], ar)):
            if js:
                dz = A[i, 2] - oc[js, 2]; air[i] = np.any((dz > -ad) & (dz < au))
    keep = own & ~air
    parts.append(A[keep]); stats[s["name"]] = {"in": int(len(A)), "owned": int(own.sum()), "air": int((own & air).sum()), "kept": int(keep.sum())}
    print(s["name"], stats[s["name"]], flush=True)
X = np.concatenate(parts)
hd_out = hd0.replace(hd0.split("element vertex ")[1].split("\n")[0], str(len(X)), 1)
with open(os.path.join(out, "scene.ply"), "wb") as f:
    f.write(hd_out.encode()); f.write(X.astype(np.float32).tobytes())
seen = {}
for f in frames: seen.setdefault((f["frame_key"]), f)
json.dump({"frames": sorted(seen.values(), key=lambda f: f["frame_key"]), "points": None}, open(os.path.join(out, "scene.json"), "w"))
json.dump({"stats": stats, "total": int(len(X))}, open(os.path.join(out, "merge.json"), "w"), indent=1)
print("total", len(X))
