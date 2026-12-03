#!/usr/bin/env python3
"""Evaluate a 3DGS PLY on holdout views (Nerfstudio-style holdout.json, OpenGL c2w) with gsplat.
Reports masked PSNR, and PSNR after a per-image affine colour fit (fair to models trained with per-image colour
correction such as a bilateral grid, which a holdout view cannot have).
Usage: eval_ply.py PLY HOLDOUT_JSON DATA_ROOT OUT_JSON [--xform 4x4.json (world of PLY <- holdout world)] [--save_dir D]
       [--save_every 10]
"""
import argparse, json, os
import numpy as np, torch
from PIL import Image
from gsplat import rasterization

ap = argparse.ArgumentParser()
ap.add_argument("ply"); ap.add_argument("holdout"); ap.add_argument("root"); ap.add_argument("out")
ap.add_argument("--xform", default=""); ap.add_argument("--save_dir", default="")
ap.add_argument("--save_every", type=int, default=10, help="save every k-th GT|render pair")
a = ap.parse_args()
dev = "cuda"
f = open(a.ply, "rb"); h = b""
while not h.endswith(b"end_header\n"): h += f.readline()
hd = h.decode(); n = int(hd.split("element vertex ")[1].split()[0])
names = [l.split()[-1] for l in hd.splitlines() if l.startswith("property")]
types = [l.split()[1] for l in hd.splitlines() if l.startswith("property")]
assert all(t == "float" for t in types), set(types)
A = np.frombuffer(f.read(n * len(names) * 4), np.float32).reshape(n, len(names))
col = {k: i for i, k in enumerate(names)}
g = lambda *ks: torch.tensor(A[:, [col[k] for k in ks]], device=dev)
means = g("x", "y", "z"); quats = g("rot_0", "rot_1", "rot_2", "rot_3"); scales = torch.exp(g("scale_0", "scale_1", "scale_2"))
opac = torch.sigmoid(g("opacity")[:, 0]); dc = g("f_dc_0", "f_dc_1", "f_dc_2")[:, None, :]
nrest = len([k for k in names if k.startswith("f_rest_")]); K_sh = nrest // 3
rest = g(*[f"f_rest_{i}" for i in range(nrest)]).reshape(n, 3, K_sh).transpose(1, 2)
sh = torch.cat([dc, rest], 1); deg = int(round(np.sqrt(K_sh + 1))) - 1
X = np.eye(4) if not a.xform else np.array(json.load(open(a.xform))["T"] if "T" in json.load(open(a.xform)) else json.load(open(a.xform)))
H = json.load(open(a.holdout)); res = []
if a.save_dir: os.makedirs(a.save_dir, exist_ok=True)
for i, fr in enumerate(H["frames"]):
    c2w = np.array(fr["transform_matrix"]) @ np.diag([1, -1, -1, 1.0])  # OpenGL -> OpenCV camera
    c2w = X @ c2w; s = np.cbrt(np.linalg.det(c2w[:3, :3])); c2w[:3, :3] /= s
    w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=dev)[None]
    K = torch.tensor([[fr["fl_x"], 0, fr["cx"]], [0, fr["fl_y"], fr["cy"]], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
    with torch.no_grad():
        img, _, _ = rasterization(means, quats, scales, opac, sh, w2c, K, fr["w"], fr["h"], sh_degree=deg, render_mode="RGB")
    pr = img[0].clamp(0, 1).cpu().numpy()
    gt = np.asarray(Image.open(os.path.join(a.root, fr["file_path"])).convert("RGB"), np.float32) / 255
    m = np.asarray(Image.open(os.path.join(a.root, fr["mask_path"])), np.uint8) > 127
    mse = ((pr - gt) ** 2)[m].mean()
    P = np.c_[pr[m], np.ones(m.sum())]; W = np.linalg.lstsq(P, gt[m], rcond=None)[0]
    mse_cc = ((np.clip(P @ W, 0, 1) - gt[m]) ** 2).mean()
    res.append({"file": fr["file_path"], "psnr": float(-10 * np.log10(mse)), "psnr_cc": float(-10 * np.log10(mse_cc))})
    if a.save_dir and i % a.save_every == 0:
        Image.fromarray((np.concatenate([gt, pr], 1) * 255).astype(np.uint8)).save(os.path.join(a.save_dir, f"{i:04d}.jpg"), quality=85)
out = {"n": len(res), "psnr": float(np.mean([r["psnr"] for r in res])), "psnr_cc": float(np.mean([r["psnr_cc"] for r in res])),
       "n_splats": n, "frames": res}
json.dump(out, open(a.out, "w"), indent=1); print(a.ply, {k: out[k] for k in ("n", "psnr", "psnr_cc", "n_splats")})
