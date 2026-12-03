#!/usr/bin/env python3
"""Does the viewer's compressed model (SOG, decoded back to PLY by splat-transform) look like the PLY it came from?
Renders holdout views of one scene in its own coordinates: photo | PLY 1 | PLY 2 | ... (half size).
Usage: sog_check.py SCENE_DIR PLY1,PLY2[,...] OUT_DIR [n views] [seed] [view suffix]
"""
import json, os, sys
import numpy as np, torch
from PIL import Image
from gsplat import rasterization
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply  # noqa: E402
d, plys, out = sys.argv[1], sys.argv[2].split(","), sys.argv[3]; os.makedirs(out, exist_ok=True)
nv = int(sys.argv[4]) if len(sys.argv) > 4 else 4; seed = int(sys.argv[5]) if len(sys.argv) > 5 else 7
vs = sys.argv[6] if len(sys.argv) > 6 else ""; dev = "cuda"
t = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
STD = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{i}" for i in range(45)] + ["opacity", "scale_0", "scale_1", "scale_2",
                                                                                   "rot_0", "rot_1", "rot_2", "rot_3"]
G = []
for f in plys:
    _, names, A = read_ply(f); A = A[:, [names.index(n) for n in STD]]  # splat-transform writes another column order
    G.append((t(A[:, 0:3]), t(A[:, 55:59]), torch.exp(t(A[:, 52:55])), torch.sigmoid(t(A[:, 51])),
              torch.cat([t(A[:, 3:6])[:, None], t(A[:, 6:51]).reshape(-1, 3, 15).transpose(1, 2)], 1)))
    print(f, len(A), "max scale", float(torch.exp(t(A[:, 52:55])).max()), flush=True)
fr = [f for f in json.load(open(os.path.join(d, "scene.json")))["frames"] if f.get("holdout") and f["view"].endswith(vs)]
for i, f in enumerate(np.random.default_rng(seed).choice(fr, nv, replace=False)):
    fx, fy, cx, cy = (v / 2 for v in f["K"]); Km = t([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])[None]; W = t(f["w2c"])[None]
    ims = [t(np.asarray(Image.open(os.path.join(d, "images", f["image"])).convert("RGB").resize((f["w"] // 2, f["h"] // 2)), np.float32) / 255)]
    with torch.no_grad():
        for g in G:
            ims.append(rasterization(*g, W, Km, f["w"] // 2, f["h"] // 2, sh_degree=3)[0][0].clamp(0, 1))
    Image.fromarray((torch.cat(ims, 1).cpu().numpy() * 255).astype(np.uint8)).save(os.path.join(out, f"sog_{vs}_{i}.jpg"), quality=88)
    print(i, f["image"], flush=True)
