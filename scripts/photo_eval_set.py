#!/usr/bin/env python3
"""Build a Nerfstudio-style frame set from localized photos / panoramas, in the training scene's coordinates, for
colab/eval_ply.py (render + score) and for training.
Photos (localize_photos.py output): undistorted (SIMPLE_RADIAL k1 -> pinhole) and downscaled to --long px.
Panoramas (localize_photos.py --rig output): every pinhole view of pano_views.py, with its person mask.
Poses: SfM world -> scene world with the same transform export_scene.py used (--transform, e.g. align3/final.json).
Usage: photo_eval_set.py OUT_DIR --transform T.json [--photos LOC.json --photo_dir DIR] [--pano LOC_RIG.json
       --pano_root DIR] [--only a.jpg,b.jpg] [--long 2000]
Writes OUT_DIR/frames.json ({"frames": [{file_path, mask_path, transform_matrix (OpenGL c2w), fl_x, fl_y, cx, cy, w, h}]}),
OUT_DIR/images/, OUT_DIR/masks/ (255 = keep).
"""
import argparse, json, os
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--transform", required=True)
ap.add_argument("--photos", default=""); ap.add_argument("--photo_dir", default="")
ap.add_argument("--pano", default=""); ap.add_argument("--pano_root", default="")
ap.add_argument("--only", default=""); ap.add_argument("--long", type=int, default=2000)
a = ap.parse_args()
cv2.setNumThreads(4)
Tw = np.array(json.load(open(a.transform))["T"])
os.makedirs(os.path.join(a.out, "images"), exist_ok=True); os.makedirs(os.path.join(a.out, "masks"), exist_ok=True)
only = set(a.only.split(",")) if a.only else None

def c2w_gl(R, t):
    """cam_from_world (SfM) -> OpenGL camera-to-world in the scene world."""
    c2w = np.eye(4); c2w[:3, :3] = R.T; c2w[:3, 3] = -R.T @ t
    c2w = Tw @ c2w; s = np.cbrt(np.linalg.det(c2w[:3, :3])); c2w[:3, :3] /= s
    return (c2w @ np.diag([1, -1, -1, 1.0])).tolist()

frames = []
if a.photos:
    for f, r in sorted(json.load(open(a.photos))["poses"].items()):
        if not r["ok"] or (only and f not in only): continue
        img = cv2.imread(os.path.join(a.photo_dir, f)); h, w = img.shape[:2]
        assert (w, h) == (r["w"], r["h"]), (f, w, h)
        K = np.array([[r["f"], 0, w / 2], [0, r["f"], h / 2], [0, 0, 1.0]])
        und = cv2.undistort(img, K, np.array([r["k1"], 0, 0, 0.0]))
        s = a.long / max(w, h); W, H = int(round(w * s)), int(round(h * s))
        und = cv2.resize(und, (W, H), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(a.out, "images", f), und, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(os.path.join(a.out, "masks", f + ".png"), np.full((H, W), 255, np.uint8))
        frames.append({"file_path": f"images/{f}", "mask_path": f"masks/{f}.png",
                       "transform_matrix": c2w_gl(np.array(r["R"]), np.array(r["t"])),
                       "fl_x": r["f"] * s, "fl_y": r["f"] * s, "cx": W / 2, "cy": H / 2, "w": W, "h": H, "kind": "photo"})
if a.pano:
    pv = json.load(open(os.path.join(a.pano_root, "pano_views.json"))); S = pv["size"]; F = pv["f"]; c = (S - 1) / 2
    for stem, r in sorted(json.load(open(a.pano))["poses"].items()):
        if not r["ok"] or (only and stem not in only): continue
        Rr, tr = np.array(r["R"]), np.array(r["t"])  # pano (rig) from world
        for v, vv in sorted(pv["views"].items()):
            Rc = np.array(vv["pano_from_cam"]).T  # cam from pano
            src = os.path.join(a.pano_root, "images", v, stem); name = f"{v}_{stem}"
            img = cv2.imread(src); cv2.imwrite(os.path.join(a.out, "images", name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            m = cv2.imread(os.path.join(a.pano_root, "masks_train", v, stem + ".png"), cv2.IMREAD_GRAYSCALE)
            cv2.imwrite(os.path.join(a.out, "masks", name + ".png"), m)
            frames.append({"file_path": f"images/{name}", "mask_path": f"masks/{name}.png",
                           "transform_matrix": c2w_gl(Rc @ Rr, Rc @ tr),
                           "fl_x": F, "fl_y": F, "cx": c, "cy": c, "w": S, "h": S, "kind": "pano"})
json.dump({"frames": frames}, open(os.path.join(a.out, "frames.json"), "w"), indent=1)
print(f"{len(frames)} frames in {a.out}")
