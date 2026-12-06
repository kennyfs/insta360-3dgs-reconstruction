#!/usr/bin/env python3
"""One-room A/B data set: does adding photos / panoramas improve the model? Builds a Spirula (Nerfstudio) data folder
with the video frames whose cameras are inside the room, plus the localized photos and panorama views there.
  transforms_A.json   video only (training frames of the room)
  transforms_B.json   video + training photos (repeated --photo_rep times) + training panorama views (--pano_rep)
  holdout_photo.json  held-out photos and panorama views (never trained on, in A or B): the metric for the question
  holdout_video.json  the room's video holdout frames (from scene.json)
  points.ply          seed points inside the room box (+ margin)
The room box: camera centres of the room's photos/panoramas (--room_photos indices into the time-sorted photo list,
--room_panos stems), expanded by --margin in the horizontal plane.
Usage: room_ab_set.py OUT_DIR --scene TRAIN_DIR --views ROOT[,ROOT2] --masks_tar MASKS_TAR --eval_set PHOTO_EVAL_DIR
       --photos_csv CSV --room_photos 54-89 --room_panos a.jpg,b.jpg --hold_every 4 --hold_panos a.jpg
"""
import argparse, csv, json, os, shutil, tarfile
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--scene", required=True); ap.add_argument("--views", required=True)
ap.add_argument("--masks_tar", required=True); ap.add_argument("--eval_set", required=True)
ap.add_argument("--photos_csv", required=True); ap.add_argument("--room_photos", required=True)
ap.add_argument("--room_panos", default=""); ap.add_argument("--hold_every", type=int, default=4)
ap.add_argument("--hold_panos", default=""); ap.add_argument("--margin", type=float, default=0.8)
ap.add_argument("--photo_rep", type=int, default=12); ap.add_argument("--pano_rep", type=int, default=3)
ap.add_argument("--exclude", default="", help="photo indices to leave out entirely (e.g. scene changes)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rows = sorted(csv.DictReader(open(a.photos_csv)), key=lambda x: x["datetime"])
lo, hi = [int(x) for x in a.room_photos.split("-")]
excl = {int(x) for x in a.exclude.split(",") if x}
room_ph = [rows[i]["file"] for i in range(lo, hi + 1) if i not in excl]
room_pa = [s for s in a.room_panos.split(",") if s]
E = json.load(open(os.path.join(a.eval_set, "frames.json")))["frames"]
def name(f): return f["file_path"].split("/", 1)[1]
ph = [f for f in E if f.get("kind") == "photo" and name(f) in room_ph]
pa = [f for f in E if f.get("kind") == "pano" and name(f).split("_", 1)[1] in room_pa]
ph.sort(key=lambda f: room_ph.index(name(f)))
hold_ph = {name(f) for i, f in enumerate(ph) if i % a.hold_every == a.hold_every // 2}
hold_pa = set(s for s in a.hold_panos.split(",") if s)
C = lambda f: np.array(f["transform_matrix"])[:3, 3]  # noqa: E731
cent = np.array([C(f) for f in ph] + [C(f) for f in pa])
# horizontal plane: scene up is -y (OpenCV-style y down after gravity alignment); check with the photos' spread
up = np.argmin(cent.std(0)); hz = [i for i in range(3) if i != up]
bmin, bmax = cent.min(0), cent.max(0)
bmin[hz] -= a.margin; bmax[hz] += a.margin; bmin[up] -= 1.5; bmax[up] += 1.5
print(f"{len(ph)} photos ({len(hold_ph)} held out), {len(pa) // 10} panoramas ({len(hold_pa)} held out); up axis {up}; "
      f"box {bmin.round(2).tolist()} .. {bmax.round(2).tolist()}")

sc = json.load(open(os.path.join(a.scene, "scene.json")))
flip = np.diag([1, -1, -1, 1.0])
roots = a.views.split(",")
tr, hv, need_masks = [], [], []
for f in sc["frames"]:
    c2w = np.linalg.inv(np.array(f["w2c"]))
    if not (np.all(c2w[:3, 3] >= bmin) and np.all(c2w[:3, 3] <= bmax)): continue
    src = next((os.path.join(r, "images", f["image"]) for r in roots if os.path.exists(os.path.join(r, "images", f["image"]))), None)
    if src is None: continue
    dst = os.path.join(a.out, "images", f["image"]); os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst): shutil.copyfile(src, dst)
    fx, fy, cx, cy = f["K"]
    e = {"file_path": "images/" + f["image"], "mask_path": "masks/" + f["mask"], "transform_matrix": (c2w @ flip).tolist(),
         "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy, "w": f["w"], "h": f["h"]}
    (hv if f["holdout"] else tr).append(e); need_masks.append(f["mask"])
need = set("masks_train/" + m for m in need_masks)
with tarfile.open(a.masks_tar) as t:
    for m in t:
        if m.name in need:
            m.name = "masks/" + m.name[len("masks_train/"):]; t.extract(m, a.out)
def copy_eval(f):
    for k in ("file_path", "mask_path"):
        d = os.path.join(a.out, f[k]); os.makedirs(os.path.dirname(d), exist_ok=True)
        if not os.path.exists(d): shutil.copyfile(os.path.join(a.eval_set, f[k]), d)
    return {k: v for k, v in f.items() if k != "kind"}
tp = [copy_eval(f) for f in ph if name(f) not in hold_ph]
hp = [copy_eval(f) for f in ph if name(f) in hold_ph]
tpa = [copy_eval(f) for f in pa if name(f).split("_", 1)[1] not in hold_pa]
hpa = [copy_eval(f) for f in pa if name(f).split("_", 1)[1] in hold_pa]
J = lambda fr, fn: json.dump({"frames": fr}, open(os.path.join(a.out, fn), "w"), indent=1)  # noqa: E731
J(tr, "transforms_A.json"); J(tr + tp * a.photo_rep + tpa * a.pano_rep, "transforms_B.json")
J(hp + hpa, "holdout_photo.json"); J(hv, "holdout_video.json")
P = np.load(os.path.join(a.scene, "points.npy"))
pm, px = bmin.copy(), bmax.copy(); pm[hz] -= 1.0; px[hz] += 1.0
P = P[np.all((P[:, :3] >= pm) & (P[:, :3] <= px), 1)]
with open(os.path.join(a.out, "points.ply"), "wb") as fh:
    fh.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" % len(P)).encode())
    rec = np.zeros(len(P), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = P[:, 0], P[:, 1], P[:, 2]
    rgb = np.clip(P[:, 3:6] * 255, 0, 255).astype(np.uint8); rec["r"], rec["g"], rec["b"] = rgb.T
    fh.write(rec.tobytes())
json.dump({"box_min": bmin.tolist(), "box_max": bmax.tolist(), "up_axis": int(up), "video_train": len(tr),
           "video_holdout": len(hv), "photos_train": len(tp), "photos_holdout": len(hp), "pano_views_train": len(tpa),
           "pano_views_holdout": len(hpa), "photo_rep": a.photo_rep, "pano_rep": a.pano_rep, "points": len(P),
           "held_out_photos": sorted(hold_ph), "held_out_panos": sorted(hold_pa)},
          open(os.path.join(a.out, "ab_info.json"), "w"), indent=1)
print(f"video train {len(tr)} / holdout {len(hv)} views; photos train {len(tp)} x{a.photo_rep} / holdout {len(hp)}; "
      f"pano views train {len(tpa)} x{a.pano_rep} / holdout {len(hpa)}; points {len(P)}")
