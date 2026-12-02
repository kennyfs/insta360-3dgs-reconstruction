"""Sky masks for Spirula's segment_and_ignore mask mode, on the GPU.

For every frame of a training scene: SegFormer (ADE20K, class 2 = sky) marks sky pixels; the result is combined with the
scene's person mask (masks_train: 255 keep, 0 ignore) into MASK_OUT/<same relative path>:
    0   ignore (people: masks_train < 128)
    192 empty  (sky: must be explained by the learned skybox, so no splats are placed in the sky)
    255 keep
With Spirula --mask-mode segment_and_ignore (0-127 ignore, 128-250 empty, 251-255 keep) and --background-mode skybox.
Also writes MASK_OUT/_sheet.jpg (a few images with the sky tinted) for checking.

usage: python sky_masks.py SCENE_DIR [--out masks_seg] [--model nvidia/segformer-b2-finetuned-ade-512-512] [--batch 16]
"""
import argparse
import json
import os
import threading
import queue

import numpy as np
import torch
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("scene")
ap.add_argument("--out", default="masks_seg")
ap.add_argument("--model", default="nvidia/segformer-b2-finetuned-ade-512-512")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--size", type=int, default=512)
a = ap.parse_args()

from transformers import SegformerForSemanticSegmentation  # noqa: E402

sc = json.load(open(os.path.join(a.scene, "scene.json")))
frames = sc["frames"]
dev = "cuda"
model = SegformerForSemanticSegmentation.from_pretrained(a.model).to(dev).eval().half()
SKY = 2
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

q = queue.Queue(maxsize=4)


def reader():
    for i in range(0, len(frames), a.batch):
        chunk = frames[i:i + a.batch]
        ims = [np.asarray(Image.open(os.path.join(a.scene, "images", f["image"])).convert("RGB").resize((a.size, a.size), Image.BILINEAR)) for f in chunk]
        ms = [np.asarray(Image.open(os.path.join(a.scene, "masks_train", f["mask"])).convert("L")) for f in chunk]
        q.put((chunk, np.stack(ims), ms))
    q.put(None)


threading.Thread(target=reader, daemon=True).start()
done, sky_frac, sheet = 0, [], []
with torch.no_grad():
    while (item := q.get()) is not None:
        chunk, ims, ms = item
        x = torch.from_numpy(ims).to(dev).permute(0, 3, 1, 2).float() / 255
        x = ((x - mean) / std).half()
        logits = model(pixel_values=x).logits  # B, 150, H/4, W/4
        for f, lg, m in zip(chunk, logits, ms):
            up = torch.nn.functional.interpolate(lg[None].float(), size=m.shape, mode="bilinear", align_corners=False)[0]
            sky = (up.argmax(0) == SKY).cpu().numpy()
            out = np.where(m < 128, 0, np.where(sky, 192, 255)).astype(np.uint8)
            p = os.path.join(a.scene, a.out, f["mask"]); os.makedirs(os.path.dirname(p), exist_ok=True)
            Image.fromarray(out).save(p)
            sky_frac.append(float(sky.mean()))
            if len(sheet) < 12 and done % max(1, len(frames) // 12) == 0:
                im = np.asarray(Image.open(os.path.join(a.scene, "images", f["image"])).convert("RGB").resize((320, 320)))
                o = np.asarray(Image.fromarray(out).resize((320, 320), Image.NEAREST))
                t = im.astype(float); t[o == 192] = t[o == 192] * 0.4 + np.array([255, 0, 255]) * 0.6; t[o == 0] *= 0.3
                sheet.append(t.astype(np.uint8))
            done += 1
        if done % 1000 < a.batch:
            print(f"sky masks {done}/{len(frames)}", flush=True)
if sheet:
    rows = [np.concatenate(sheet[i:i + 6] + [np.zeros_like(sheet[0])] * (6 - len(sheet[i:i + 6])), 1) for i in range(0, len(sheet), 6)]
    Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(a.scene, a.out, "_sheet.jpg"), quality=85)
print(f"SKY_MASKS_DONE {done} frames, mean sky fraction {np.mean(sky_frac):.3f}")
