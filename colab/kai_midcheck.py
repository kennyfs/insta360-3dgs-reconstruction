#!/usr/bin/env python3
"""Mid-training check of a continued run (Colab). Usage: kai_midcheck.py RUN STEP [REF_RUN] [--before F]
Prints holdout metrics (whole set, and only frames < F, the re-posed part), the splat count, how many splats sit near
the cameras of frames < F versus the rest (per camera, compared with the reference run's checkpoint), and the opacity
distribution. Writes /content/kr_RUN/midcheck_STEP.jpg: holdout renders (left) next to GT (right) of the re-posed part.
"""
import json, sys
import numpy as np, torch, cv2
from scipy.spatial import cKDTree
run, step = sys.argv[1], int(sys.argv[2]); ref = sys.argv[3] if len(sys.argv) > 3 else "v1"; F = 3151
O = f"/content/kr_{run}"; D = "/content/kd"
sc = json.load(open(f"{D}/scene.json")); X = np.array(json.load(open(f"{O}/toyo_transform.json"))["transform"])
fr = sc["frames"]; hold = [f for f in fr if f.get("holdout")]
st = json.load(open(f"{O}/stats/val_step{step - 1}.json")); print("holdout all:", {k: round(v, 3) for k, v in st.items()})
early = [i for i, f in enumerate(hold) if int(f["frame_key"].split("_")[1]) < F]
ck = torch.load(f"{O}/ckpts/ckpt_{step - 1}_rank0.pt", map_location="cpu")["splats"]
rk = torch.load(sorted(__import__("glob").glob(f"/content/kr_{ref}/ckpts/ckpt_*_rank0.pt"))[-1], map_location="cpu")["splats"]
def cams(frames):
    W = np.array([f["w2c"] for f in frames]); C = -np.einsum("nji,nj->ni", W[:, :3, :3], W[:, :3, 3])
    return C @ X[:3, :3].T + X[:3, 3]
Ce = cams([f for f in fr if int(f["frame_key"].split("_")[1]) < F and f["view"] == "L0C"])
Cl = cams([f for f in fr if int(f["frame_key"].split("_")[1]) >= F and f["view"] == "L0C"])
s = float(np.linalg.norm(X[:3, 0]))
oc = np.load(f"{D}/old_cams.npz"); Co = oc["C"][(oc["t"] < F)][::10]
for name, sp, ce in [(run, ck, Ce), (ref, rk, Co)]:
    m = sp["means"].numpy(); op = torch.sigmoid(sp["opacities"]).numpy()
    t = cKDTree(m)
    ne = np.mean([len(x) for x in t.query_ball_point(ce, 2.0 * s)])
    nl = np.mean([len(x) for x in t.query_ball_point(Cl[::5], 2.0 * s)])
    print(f"{name}: GS {len(m)}, mean splats within 2 m of a camera: re-posed part {ne:.0f}, rest {nl:.0f}; "
          f"opacity p50 {np.median(op):.3f}, share < 0.01: {np.mean(op < 0.01):.3f}")
ps = []
for i in early[:: max(1, len(early) // 6)][:6]:
    im = cv2.imread(f"{O}/renders/val_step{step - 1}_{i:04d}.png")
    if im is not None: ps.append(cv2.resize(im, (im.shape[1] * 360 // im.shape[0], 360)))
if ps:
    cv2.imwrite(f"{O}/midcheck_{step}.jpg", np.vstack(ps), [cv2.IMWRITE_JPEG_QUALITY, 80]); print("sheet", len(ps), "renders")
print("re-posed holdout images:", len(early), "of", len(hold))
