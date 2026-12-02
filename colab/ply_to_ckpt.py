#!/usr/bin/env python3
"""Standard 3DGS PLY in scene coordinates (e.g. Spirula Studio with --scene-center none) -> a gsplat checkpoint in the
normalized training coordinates that our post steps expect (person_vote.py, the clean-checkpoint step, render_path.py).
The normalization is the one simple_trainer.py would use for DATA (datasets.colmap.Parser, normalize=True, TOYO_NORM=scale
by default), written to XFORM_OUT in the trainer's toyo_transform.json format.
Usage: ply_to_ckpt.py PLY DATA_DIR CKPT_OUT XFORM_OUT [--step N]
"""
import argparse, json, os, sys
import numpy as np, torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref"))
os.environ.setdefault("TOYO_NORM", "scale")
from datasets.colmap import Parser  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ply"); ap.add_argument("data"); ap.add_argument("ckpt"); ap.add_argument("xform")
ap.add_argument("--step", type=int, default=0)
a = ap.parse_args()

with open(a.ply, "rb") as f:
    names, n = [], 0
    while True:
        line = f.readline().decode().strip()
        if line.startswith("element vertex"): n = int(line.split()[-1])
        elif line.startswith("property"):
            t, nm = line.split()[1:3]
            assert t == "float", f"only float PLY properties are supported ({t} {nm})"
            names.append(nm)
        elif line == "end_header": break
    A = np.frombuffer(f.read(n * len(names) * 4), np.float32).reshape(n, len(names))
g = lambda *k: A[:, [names.index(x) for x in k]]
nrest = len([k for k in names if k.startswith("f_rest_")]); K = nrest // 3
means = g("x", "y", "z").astype(np.float64)
scales = g("scale_0", "scale_1", "scale_2").astype(np.float64)
quats = g("rot_0", "rot_1", "rot_2", "rot_3").astype(np.float64)  # wxyz
quats /= np.linalg.norm(quats, axis=1, keepdims=True)
sh0 = g("f_dc_0", "f_dc_1", "f_dc_2")[:, None, :]
shN = g(*[f"f_rest_{i}" for i in range(nrest)]).reshape(n, 3, K).transpose(0, 2, 1)

T = np.array(Parser(a.data, factor=1, normalize=True).transform, dtype=np.float64)  # scene -> training
A3 = T[:3, :3]; s = float(np.cbrt(np.linalg.det(A3))); R = A3 / s
assert np.allclose(R @ R.T, np.eye(3), atol=1e-6), "normalization is not a similarity"
means = means @ A3.T + T[:3, 3]
scales = scales + np.log(s)
if not np.allclose(R, np.eye(3), atol=1e-9):  # rotate orientations: q' = q_R * q
    from scipy.spatial.transform import Rotation
    qr = Rotation.from_matrix(R) * Rotation.from_quat(quats[:, [1, 2, 3, 0]])
    quats = qr.as_quat()[:, [3, 0, 1, 2]]
    print("warning: normalization has a rotation; SH coefficients are NOT rotated (view-dependent colour slightly off)")
t = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
sp = {"means": t(means), "scales": t(scales), "quats": t(quats), "opacities": t(g("opacity")[:, 0]),
      "sh0": t(sh0), "shN": t(shN)}
os.makedirs(os.path.dirname(os.path.abspath(a.ckpt)), exist_ok=True)
torch.save({"step": a.step, "splats": sp}, a.ckpt)
json.dump({"transform": T.tolist()}, open(a.xform, "w"))
print(f"{a.ply}: {n} splats, SH degree {int(np.sqrt(K + 1)) - 1}, normalization scale {s:.5f} -> {a.ckpt}")
