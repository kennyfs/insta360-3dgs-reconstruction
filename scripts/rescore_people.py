#!/usr/bin/env python3
"""Re-score existing person detections (ROOT/inst/VIEW/*.json) with other CLIP models / prompt sets.
Adds keys to each JSON (original p_real untouched): p_b32v2, p_l14v1, p_l14v2 (ViT-B-32 / ViT-L-14, prompts v1/v2),
and p_max = max(p_real, p_b32v2, p_l14v2), the union rule for training masks.
Usage (GPU recommended): rescore_people.py ROOT [--views ...]; then person_masks2.py ROOT --mode compose --p_key p_max
"""
import argparse
import glob
import json
import os
import sys

import cv2
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from toyo.realperson import PROMPTS, PROMPTS_V2, RealPersonClassifier, crop  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--views", default="L0C,L0L,L0R,L0U,L0D,L1C,L1L,L1R,L1U,L1D")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
clfs = {"p_b32v2": RealPersonClassifier(prompts=PROMPTS_V2, device=dev),
        "p_l14v1": RealPersonClassifier("ViT-L-14", "laion2b_s32b_b82k", prompts=PROMPTS, device=dev),
        "p_l14v2": RealPersonClassifier("ViT-L-14", "laion2b_s32b_b82k", prompts=PROMPTS_V2, device=dev)}
n = 0
for v in a.views.split(","):
    for f in sorted(glob.glob(os.path.join(a.root, "inst", v, "*.json"))):
        d = json.load(open(f))
        if not d.get("boxes"):
            for k in list(clfs) + ["p_max"]:
                d[k] = []
            json.dump(d, open(f, "w")); continue
        im = cv2.imread(os.path.join(a.root, "images", v, os.path.basename(f)[:-5]))
        crops = [crop(im, b)[..., ::-1].copy() for b in d["boxes"]]
        for k, c in clfs.items():
            d[k] = c.p_real(crops).round(3).tolist()
        # union rule used for training masks (compose --p_key p_max): a person if any scorer says so
        d["p_max"] = [max(x) for x in zip(d["p_real"], d["p_b32v2"], d["p_l14v2"])]
        json.dump(d, open(f, "w")); n += len(crops)
    print(v, "done, instances so far", n, flush=True)
print("RESCORE_DONE", n)
