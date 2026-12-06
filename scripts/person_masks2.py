#!/usr/bin/env python3
"""Training masks: YOLO-seg person instances filtered by CLIP 'real person' score (keeps anime standees/posters).
Usage: person_masks2.py ROOT --mode detect  [--views ...] [--batch 16] [--shard i/n]   (GPU on Colab, or CPU)
       person_masks2.py ROOT --mode compose [--views ...] [--p_real 0.3] [--dilate 15]   (CPU, seconds)
detect  -> ROOT/inst/VIEW/<name>.json: boxes, yolo conf, CLIP p_real, polys (instance contours, int px)
compose -> ROOT/masks_train/VIEW/<name>.png (255 keep = valid & ~nadir & ~static & ~dilated(real instances))
  real instance := p_real >= thr  OR  >= 30 % of its box lies in the view's static "photographer zone".
  static zone   := pixels covered by person boxes in >= 30 % of the view's frames (the photographer holding the stick
                   sits at a fixed place relative to the rig; CLIP often scores the distorted close-up as not-real).
  pixels covered in >= 50 % of frames are always masked.
the workstation: torch.set_num_threads neutralised; use OMP_NUM_THREADS.
"""
import argparse
import glob
import json
import os
import sys
import time

import torch

if not torch.cuda.is_available():
    torch.set_num_threads = lambda n: None  # ws thread rule
import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(2)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from toyo.realperson import RealPersonClassifier, crop  # noqa: E402
from toyo.views import ViewRig  # noqa: E402
from ultralytics import YOLO  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--views", default="L0C,L0L,L0R,L0U,L0D,L1C,L1L,L1R,L1U,L1D")
ap.add_argument("--model", default=os.path.join(os.environ.get("T", "/content"), "models", "yolo11l-seg.pt"))
ap.add_argument("--imgsz", type=int, default=1024)
ap.add_argument("--conf", type=float, default=0.2)
ap.add_argument("--p_real", type=float, default=0.3)
ap.add_argument("--p_key", default="p_real", help="which score in inst JSON to threshold (e.g. p_l14v2 from rescore_people.py)")
ap.add_argument("--dilate", type=int, default=15)
ap.add_argument("--nadir_deg", type=float, default=30.0)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--shard", default="0/1")
ap.add_argument("--mode", default="detect", choices=["detect", "compose"])
ap.add_argument("--zone_test", type=float, default=0.3)
ap.add_argument("--zone_always", type=float, default=0.5)
ap.add_argument("--vote_max_area", type=float, default=0.15, help="vote masks skip person boxes larger than this image fraction")
ap.add_argument("--vote_dir", default="", help="compose: also write ROOT/VOTE_DIR/VIEW/<name>.png = 255 keep, 128 real person "
                "outside the photographer zone (dilated, valid), 0 other; input of colab/person_vote.py")
ap.add_argument("--min_conf", type=float, default=0.0, help="non-zone instances also need YOLO conf >= this (zone instances are always real)")
ap.add_argument("--allow", default="", help="JSON list of verified real-person events {view|views, f0, f1, [box]}; if given, "
                "non-zone instances are masked ONLY inside an event (box centre inside the event box if one is given)")
ap.add_argument("--extra", default="", help="dir with extra exclusion masks EXTRA/V/<image>.png (255 = exclude), e.g. a room interior")
ap.add_argument("--zone_cond", type=float, default=0.0,
                help=">0: also always-mask pixels inside zone-instance polygons in >= this fraction of the frames that HAVE a "
                     "zone instance (photographer parts YOLO finds only sometimes, e.g. a backpack under a back-mounted camera)")
ap.add_argument("--zone_cond_min", type=float, default=0.2, help="apply --zone_cond only if >= this fraction of frames have a zone instance")
a = ap.parse_args()
si, sn = map(int, a.shard.split("/"))
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = YOLO(a.model) if a.mode == "detect" else None
clf = RealPersonClassifier() if a.mode == "detect" else None
if dev == "cuda" and clf is not None:
    clf.model = clf.model.cuda()
    clf.t = clf.t.cuda()
vr = ViewRig()
ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.dilate + 1, 2 * a.dilate + 1))
t0, n = time.time(), 0


@torch.no_grad()
def p_real(crops):
    if not crops:
        return np.zeros(0)
    from PIL import Image
    x = torch.stack([clf.pre(Image.fromarray(c)) for c in crops]).to(dev)
    f = clf.model.encode_image(x)
    f = f / f.norm(dim=-1, keepdim=True)
    p = (100.0 * f @ clf.t.T).softmax(-1)
    return p[:, :clf.n_real].sum(-1).cpu().numpy()


def polys_of(mk):
    cs = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    return [c.reshape(-1, 2).astype(int).tolist() for c in cs if len(c) >= 3]


def detect(v):
    global n
    os.makedirs(os.path.join(a.root, "inst", v), exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.root, "images", v, "*.jpg")))[si::sn]
    files = [f for f in files if not os.path.exists(os.path.join(a.root, "inst", v, os.path.basename(f) + ".json"))]
    for s0 in range(0, len(files), a.batch):
        chunk = files[s0:s0 + a.batch]
        ims = [cv2.imread(f) for f in chunk]
        rs = model.predict(ims, imgsz=a.imgsz, conf=a.conf, classes=[0], retina_masks=True, verbose=False, device=dev)
        for f, im, r in zip(chunk, ims, rs):
            name = os.path.basename(f)
            boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None and len(r.boxes) else np.zeros((0, 4))
            confs = r.boxes.conf.cpu().numpy() if len(boxes) else np.zeros(0)
            pr = p_real([crop(im, b)[..., ::-1].copy() for b in boxes])
            polys = []
            if len(boxes) and r.masks is not None:
                md = r.masks.data.cpu().numpy().astype(bool)
                for mk in md:
                    if mk.shape != im.shape[:2]:
                        mk = cv2.resize(mk.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                    polys.append(polys_of(mk))
            json.dump({"boxes": boxes.round(1).tolist(), "conf": confs.round(3).tolist(), "p_real": pr.round(3).tolist(),
                       "polys": polys}, open(os.path.join(a.root, "inst", v, name + ".json"), "w"))
            n += 1


ALLOW = json.load(open(a.allow)) if a.allow else None


def allowed(v, f, b):
    """f: inst JSON path (<stem>_<frame>.jpg.json); b: box. True if inside a verified real-person event."""
    fr = int(os.path.basename(f).split("_")[1].split(".")[0])
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    for e in ALLOW:
        vs = e.get("views", [e.get("view")])
        if (vs != ["*"] and v not in vs) or not (e["f0"] <= fr <= e["f1"]):
            continue
        if "box" in e and not (e["box"][0] <= cx <= e["box"][2] and e["box"][1] <= cy <= e["box"][3]):
            continue
        if "max_nadir_deg" in e:  # photographer's own feet / hands: box centre within this angle of the rig's down axis
            d = np.array([(cx - vr.c) / vr.f, (cy - vr.c) / vr.f, 1.0]) @ vr.R_rv[v].T
            if np.degrees(np.arccos(np.clip(d[1] / np.linalg.norm(d), -1, 1))) > e["max_nadir_deg"]:
                continue
        return True
    return False


def compose(v):
    global n
    vr_valid = cv2.imread(os.path.join(a.root, "valid", f"{v}.png"), 0) > 0
    H, W = vr_valid.shape
    i = np.arange(vr.size) + 0.5
    uu, vv = np.meshgrid(i, i)
    rays = np.stack([(uu - vr.c) / vr.f, (vv - vr.c) / vr.f, np.ones_like(uu)], -1) @ vr.R_rv[v].T
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    nadir = rays[..., 1] > np.cos(np.deg2rad(a.nadir_deg))
    js = sorted(glob.glob(os.path.join(a.root, "inst", v, "*.json")))
    D = {f: json.load(open(f)) for f in js}
    freq = np.zeros((H, W), np.float32)
    for d in D.values():
        m = np.zeros((H, W), bool)
        for b in d["boxes"]:
            x0, y0, x1, y1 = [int(round(t)) for t in b]
            m[max(0, y0):y1 + 1, max(0, x0):x1 + 1] = True
        freq += m
    freq /= max(1, len(D))
    zone = freq >= a.zone_test
    always = cv2.dilate((freq >= a.zone_always).astype(np.uint8), ker) > 0
    if a.zone_cond > 0:  # conditional photographer map: P(pixel in a zone instance | frame has a zone instance)
        acc, nz = np.zeros((H, W), np.float32), 0
        for d in D.values():
            m = np.zeros((H, W), np.uint8)
            for b, polys in zip(d["boxes"], d.get("polys", [[]] * len(d["boxes"]))):
                x0, y0, x1, y1 = [int(round(t)) for t in b]
                bz = zone[max(0, y0):y1 + 1, max(0, x0):x1 + 1]
                if bz.size > 0 and bz.mean() >= 0.3 and polys:
                    cv2.fillPoly(m, [np.array(q, np.int32) for q in polys], 1)
            if m.any():
                acc += m
                nz += 1
        if nz >= a.zone_cond_min * max(1, len(D)):
            cond = acc / nz
            always |= cv2.dilate((cond >= a.zone_cond).astype(np.uint8), ker) > 0
            cv2.imwrite(os.path.join(a.root, "masks_train", f"_cond_{v}.png"), (np.clip(cond, 0, 1) * 255).astype(np.uint8))
        print(f"  {v}: zone instances in {nz}/{len(D)} frames", flush=True)
    cv2.imwrite(os.path.join(a.root, "masks_train", f"_zone_{v}.png"), (np.clip(freq, 0, 1) * 255).astype(np.uint8))
    os.makedirs(os.path.join(a.root, "masks_train", v), exist_ok=True)
    if a.vote_dir:
        os.makedirs(os.path.join(a.root, a.vote_dir, v), exist_ok=True)
    n_real = n_zone = n_extra = 0
    for f, d in D.items():
        real = np.zeros((H, W), np.uint8)
        others = np.zeros((H, W), np.uint8)  # real people outside the photographer zone (votes in person_vote.py)
        for b, p, c, polys in zip(d["boxes"], d[a.p_key], d.get("conf", [1.0] * len(d["boxes"])), d.get("polys", [[]] * len(d["boxes"]))):
            x0, y0, x1, y1 = [int(round(t)) for t in b]
            bz = zone[max(0, y0):y1 + 1, max(0, x0):x1 + 1]
            in_zone = bz.size > 0 and bz.mean() >= 0.3
            other = allowed(v, f, b) if ALLOW is not None else (p >= a.p_real and c >= a.min_conf)
            if in_zone or other:
                n_real += 1
                n_zone += int(in_zone and not other)
                big = (x1 - x0) * (y1 - y0) > a.vote_max_area * W * H  # close-ups are mostly the photographer
                tgt = [real] if (in_zone or big) else [real, others]
                for m in tgt:
                    if polys:
                        cv2.fillPoly(m, [np.array(q, np.int32) for q in polys], 1)
                    else:
                        m[max(0, y0):y1 + 1, max(0, x0):x1 + 1] = 1
        dil = cv2.dilate(real, ker) > 0
        keep = vr_valid & ~dil & ~nadir & ~always
        if a.extra:
            ex = cv2.imread(os.path.join(a.extra, v, os.path.basename(f)[:-5] + ".png"), 0)
            if ex is not None:
                keep &= ex == 0
                n_extra += 1
        cv2.imwrite(os.path.join(a.root, "masks_train", v, os.path.basename(f)[:-5] + ".png"), keep.astype(np.uint8) * 255)
        if a.vote_dir:
            # 128 = other people only: the photographer (zone instances) occludes the floor next to the path in many
            # near views, which would vote that floor away.
            dil_o = cv2.dilate(others, ker) > 0
            vote = np.where(keep, 255, np.where(dil_o & vr_valid, 128, 0)).astype(np.uint8)
            cv2.imwrite(os.path.join(a.root, a.vote_dir, v, os.path.basename(f)[:-5] + ".png"), vote)
        n += 1
    print(f"compose {v}: {len(D)} images, real instances {n_real} (zone-rescued {n_zone}), always-masked {always.mean():.3f}, "
          f"extra masks {n_extra}",
          flush=True)


for v in a.views.split(","):
    detect(v) if a.mode == "detect" else compose(v)
    print(f"view {v} done, total {n} images, {time.time() - t0:.0f}s", flush=True)
print(f"DONE {n} images in {time.time() - t0:.0f}s ({n / max(time.time() - t0, 1e-6):.1f} img/s) on {dev}", flush=True)
