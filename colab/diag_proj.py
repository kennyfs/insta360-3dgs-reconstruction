import json, os, sys, numpy as np, torch
from gsplat import rasterization
import gsplat
print("gsplat", gsplat.__version__, gsplat.__file__)
D = sys.argv[1]
sc = json.load(open(os.path.join(D, "scene.json")))
P = np.load(os.path.join(D, "points.npy")).astype(np.float32)
f = [f for f in sc["frames"] if f["frame_key"] == "086_003197" and f["view"] == "L1C"][0]
W = np.array(f["w2c"], np.float32); fx, fy, cx, cy = [t / 2 for t in f["K"]]
x = torch.from_numpy(P[:, :3]).cuda()
N = len(x)
quats = torch.zeros(N, 4, device="cuda"); quats[:, 0] = 1
scales = torch.full((N, 3), 0.01, device="cuda")
K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device="cuda")[None]
w2c = torch.from_numpy(W).cuda()[None]
img, alpha, info = rasterization(x, quats, scales, torch.full((N,), 0.9, device="cuda"), torch.from_numpy(P[:, 3:6]).cuda(), w2c, K, 720, 720, packed=False)
m2 = info["means2d"][0].cpu().numpy(); rad = info["radii"][0].cpu().numpy(); dep = info["depths"][0].cpu().numpy()
X = (W[:3, :3] @ P[:, :3].T + W[:3, 3:]).T
u = fx * X[:, 0] / X[:, 2] + cx; v = fy * X[:, 1] / X[:, 2] + cy
vis = (rad.reshape(N, -1).max(1) > 0)
print("visible", vis.sum(), "radii shape", rad.shape)
print("manual vs gsplat means2d (first 5 visible):")
idx = np.where(vis)[0][:5]
for i in idx:
    print(i, (round(u[i], 1), round(v[i], 1)), m2[i].round(1), "depth", round(float(X[i, 2]), 2), dep[i].round(2), "radii", rad[i])
print("radii stats among visible:", np.percentile(rad.reshape(N, -1)[vis].max(1), [50, 90, 99]))
print("alpha mean", alpha.mean().item())
