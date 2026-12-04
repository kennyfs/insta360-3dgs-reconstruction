# fit_photo.py: solve the pose (site frame) and field of view of the user's photo of the main building in the m1_x1 scene.
# Render the scene near the guess, match SIFT features between the render and the photo, read the 3D point under each
# matched render pixel (render.html R.pick), then solve PnP for the photo over a grid of vertical fields of view.
#   uv run --no-project --with opencv-python-headless --with numpy --with scipy python fit_photo.py u,v,z,heading,pitch,fov PHOTO [PAIRS]
# Prints the best pose as u,v,z,heading,pitch,fov (heading 0 = +u, 90 = +v, as the editor and the viewer).
import json, math, sys
import numpy as np, cv2
import lab, site_frame as sf
A = f"{lab.config.WORK}/align"; SID = "m1_x1"; W, H = 1920, 1080
q = [float(x) for x in sys.argv[1].split(",")]
# optional hand-picked pairs "rx,ry:px,py;..." (render pixel at the guess pose : photo pixel, both 1920x1080), weighted x8:
# SIFT finds little on the blurry paving, so the near ground is otherwise unconstrained
PHOTO = sys.argv[2]
PAIRS = [[[float(v) for v in a.split(",")] for a in pr.split(":")] for pr in sys.argv[3].split(";")] if len(sys.argv) > 3 else []
import os; os.makedirs(A, exist_ok=True)
lab.frame(SID, q[:3], 90 - q[3], q[4], q[5]); lab.shot(f"{A}/fit_render.jpg")
r = cv2.imread(f"{A}/fit_render.jpg", cv2.IMREAD_GRAYSCALE)
p = cv2.resize(cv2.imread(PHOTO, cv2.IMREAD_GRAYSCALE), (W, H), interpolation=cv2.INTER_AREA)
sift = cv2.SIFT_create(6000)
kr, dr = sift.detectAndCompute(r, None); kp, dp = sift.detectAndCompute(p, None)
m = [a for a, b in cv2.BFMatcher().knnMatch(dr, dp, k=2) if a.distance < 0.75 * b.distance]
P1 = np.float32([kr[x.queryIdx].pt for x in m]); P2 = np.float32([kp[x.trainIdx].pt for x in m])
_, inl = cv2.findFundamentalMat(P1, P2, cv2.FM_RANSAC, 2.0, 0.999); inl = inl.ravel().astype(bool)
P1, P2 = P1[inl], P2[inl]
if PAIRS: P1 = np.vstack([P1, np.float32([a for a, b in PAIRS] * 8)]); P2 = np.vstack([P2, np.float32([b for a, b in PAIRS] * 8)])
print(f"matches {len(m)}, epipolar inliers {len(P1)}", file=sys.stderr)
hits = lab.ev("JSON.stringify(" + json.dumps(P1.tolist()) + ".map(([x, y]) => R.pick(x, y)))")
hits = json.loads(hits) if isinstance(hits, str) else hits
X, U = [], []
for h, uv in zip(hits, P2):
    if h and h["d"] * sf.scale(SID) < 150: X.append(sf.to_site(SID, h["p"])); U.append(uv)
X, U = np.float64(X), np.float64(U)
print(f"3D points {len(X)}", file=sys.stderr)
best = None
for fov in np.arange(max(20, q[5] - 15), q[5] + 15.01, 0.25):
    f = (H / 2) / math.tan(math.radians(fov) / 2); K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    ok, rv, tv, idx = cv2.solvePnPRansac(X, U, K, None, reprojectionError=4.0, iterationsCount=2000, flags=cv2.SOLVEPNP_SQPNP)
    if not ok or idx is None or len(idx) < 12: continue
    idx = idx.ravel(); rv, tv = cv2.solvePnPRefineLM(X[idx], U[idx], K, None, rv, tv)
    e = np.linalg.norm(cv2.projectPoints(X[idx], rv, tv, K, None)[0].reshape(-1, 2) - U[idx], axis=1)
    # score: inliers first, then error, judged on a common 4 px set
    allE = np.linalg.norm(cv2.projectPoints(X, rv, tv, K, None)[0].reshape(-1, 2) - U, axis=1)
    s = (int((allE < 4).sum()), -float(np.median(allE[allE < 4])) if (allE < 4).any() else 0)
    if best is None or s > best[0]: best = (s, fov, rv, tv)
(n, me), fov, rv, tv = best
R = cv2.Rodrigues(rv)[0]; C = (-R.T @ tv).ravel(); fwd = R.T @ [0, 0, 1]; up = R.T @ [0, -1, 0]
hd = math.degrees(math.atan2(fwd[1], fwd[0])); pt = math.degrees(math.asin(fwd[2]))
right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right); roll = math.degrees(math.asin(np.clip(np.dot(up, right), -1, 1)))
print(f"inliers {n}/{len(X)}, median error {-me:.2f} px, roll {roll:.2f} deg", file=sys.stderr)
print(",".join(f"{x:.3f}" for x in [*C, hd, pt, fov]))
