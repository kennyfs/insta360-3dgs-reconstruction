#!/usr/bin/env python3
"""Step-0 check: init splats from points.npy exactly like train_gs.py and render a few train views next to GT."""
import json, os, sys
import cv2, numpy as np, torch, torch.nn.functional as F
from gsplat import rasterization
D, OUT = sys.argv[1:3]
sc = json.load(open(os.path.join(D, "scene.json")))
P = np.load(os.path.join(D, "points.npy")).astype(np.float32)
x = torch.from_numpy(P[:, :3]).cuda(); rgb = torch.from_numpy(P[:, 3:6]).cuda()
chunk = max(1, int(4e8 // len(x))); d = torch.empty(len(x), device="cuda")
for s in range(0, len(x), chunk):
    d[s:s + chunk] = torch.cdist(x[s:s + chunk], x).topk(4, largest=False).values[:, 1:].pow(2).mean(1).sqrt()
print("knn d median", d.median().item(), "points", len(x))
scales = (d.clamp_min(1e-4) * 0.5)[:, None].repeat(1, 3)  # bigger than training init (0.1) to see surfaces
quats = torch.zeros(len(x), 4, device="cuda"); quats[:, 0] = 1
op = torch.full((len(x),), 0.9, device="cuda")
by = {(f["frame_key"], f["view"]): f for f in sc["frames"]}
rows = []
for key, v in [("086_003197", "L1C"), ("086_003197", "L0C"), ("087_000512", "L1C"), ("087_000512", "L0R"), ("088_000636", "L1C"), ("088_000636", "L1U")]:
    f = by[(key, v)]
    gt = cv2.resize(cv2.imread(os.path.join(D, "images", f["image"])), (720, 720), interpolation=cv2.INTER_AREA)
    fx, fy, cx, cy = [t / 2 for t in f["K"]]
    K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device="cuda")[None]
    w2c = torch.tensor(f["w2c"], dtype=torch.float32, device="cuda")[None]
    with torch.no_grad():
        img, _, _ = rasterization(x, quats, scales, op, rgb, w2c, K, 720, 720, packed=False, rasterize_mode="antialiased", near_plane=0.01)
    r = (img[0].clamp(0, 1).cpu().numpy()[..., ::-1] * 255).astype(np.uint8)
    row = np.hstack([gt, r]); cv2.putText(row, f["image"], (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    rows.append(cv2.resize(row, (960, 480)))
cv2.imwrite(OUT, np.vstack([np.hstack(rows[i:i + 2]) for i in range(0, 6, 2)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
print("wrote", OUT)
