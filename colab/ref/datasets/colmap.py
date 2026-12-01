"""Drop-in replacement for gsplat examples' datasets/colmap.py that reads our scene.json (rig views, masks).

Same Parser/Dataset interface as gsplat v1.5.3 examples, so the official simple_trainer.py runs unchanged.
- data_dir: folder with scene.json, points.npy, images/, masks_train/
- env TOYO_ONLY: comma list of substrings; keep only frames whose image path matches (debug subsets)
- env TOYO_MASK_DIR: mask folder name (default masks_train). Masked pixels are zeroed in the GT image and
  returned as data["mask"] (simple_trainer zeroes the render there too -> no loss on people/stick).
- split: train = frames with holdout False, val = holdout True (export_scene.py decides holdout).
- normalization: identical to the official parser (similarity_from_cameras + align_principal_axes + flip fix).
- init points: same outlier filter as colab/train_gs.py (distance and 3-NN distance) for a fair comparison.
"""
import json
import os
from typing import Any, Dict, Optional

import cv2
import numpy as np
import torch

from .normalize import align_principal_axes, similarity_from_cameras, transform_cameras, transform_points


class Parser:
    def __init__(self, data_dir: str, factor: int = 1, normalize: bool = False, test_every: int = 8):
        self.data_dir = data_dir
        self.factor = factor
        self.normalize = normalize
        self.test_every = test_every
        sc = json.load(open(os.path.join(data_dir, "scene.json")))
        frames = sc["frames"]
        only = os.environ.get("TOYO_ONLY", "")
        if only:
            frames = [f for f in frames if any(o in f["image"] for o in only.split(","))]
        self.frames = frames
        self.image_names = [f["image"] for f in frames]
        self.image_paths = [os.path.join(data_dir, "images", f["image"]) for f in frames]
        self.mask_dir = os.path.join(data_dir, os.environ.get("TOYO_MASK_DIR", "masks_train"))
        w2c = np.array([f["w2c"] for f in frames], dtype=np.float64)
        camtoworlds = np.linalg.inv(w2c)
        P = np.load(os.path.join(data_dir, sc.get("points", "points.npy"))).astype(np.float64)
        points, rgb = P[:, :3], P[:, 3:6]
        # outlier filter (same as train_gs.py defaults: 2x max camera radius, 3-NN rms < 0.5 scene units)
        C = camtoworlds[:, :3, 3]
        r = np.linalg.norm(C - C.mean(0), axis=1).max()
        keep = np.linalg.norm(points - C.mean(0), axis=1) < 2.0 * r
        points, rgb = points[keep], rgb[keep]
        from scipy.spatial import cKDTree
        d, _ = cKDTree(points).query(points, k=4)
        keep = np.sqrt((d[:, 1:] ** 2).mean(1)) < 0.5
        points, rgb = points[keep], rgb[keep]
        if normalize and os.environ.get("TOYO_XFORM_IN"):
            # reuse a previous run's training transform (continued training from its checkpoint needs the same coords)
            transform = np.array(json.load(open(os.environ["TOYO_XFORM_IN"]))["transform"], np.float64)
            camtoworlds = transform_cameras(transform, camtoworlds)
            points = transform_points(transform, points)
        elif normalize and os.environ.get("TOYO_NORM", "official") == "scale":
            # translate + uniform scale only (scene is already gravity-aligned): keeps axes, so the exported PLY only
            # needs means/s + c and scales - log(s); SH and quats stay valid. Same unit size as the official
            # normalization (median camera distance 1), which gsplat's MCMC position noise implicitly assumes.
            c = camtoworlds[:, :3, 3].mean(0)
            sc_ = 1.0 / np.median(np.linalg.norm(camtoworlds[:, :3, 3] - c, axis=1))
            transform = np.diag([sc_, sc_, sc_, 1.0]) @ np.block([[np.eye(3), -c[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
            camtoworlds = transform_cameras(transform, camtoworlds)
            points = transform_points(transform, points)
        elif normalize:
            T1 = similarity_from_cameras(camtoworlds)
            camtoworlds = transform_cameras(T1, camtoworlds)
            points = transform_points(T1, points)
            T2 = align_principal_axes(points)
            camtoworlds = transform_cameras(T2, camtoworlds)
            points = transform_points(T2, points)
            transform = T2 @ T1
            if np.median(points[:, 2]) > np.mean(points[:, 2]):
                T3 = np.diag([1.0, -1.0, -1.0, 1.0])
                camtoworlds = transform_cameras(T3, camtoworlds)
                points = transform_points(T3, points)
                transform = T3 @ transform
        else:
            transform = np.eye(4)
        self.transform = transform
        if os.environ.get("TOYO_XFORM_OUT"):
            os.makedirs(os.path.dirname(os.environ["TOYO_XFORM_OUT"]), exist_ok=True)
            json.dump({"transform": transform.tolist(), "note": "training coords = transform @ scene coords"},
                      open(os.environ["TOYO_XFORM_OUT"], "w"))
        self.camtoworlds = camtoworlds
        self.points = points.astype(np.float32)
        self.points_rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        self.points_err = np.zeros(len(points), np.float32)
        self.point_indices = {}
        f0 = frames[0]
        fx, fy, cx, cy = [v / factor for v in f0["K"]]
        self.Ks_dict = {0: np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32)}
        self.imsize_dict = {0: (f0["w"] // factor, f0["h"] // factor)}
        self.params_dict = {0: np.empty(0, np.float32)}
        self.mask_dict = {0: None}
        self.camera_ids = [0] * len(frames)
        self.bounds = np.array([0.01, 1.0])
        self.extconf = {"spiral_radius_scale": 1.0, "no_factor_suffix": False}
        cl = camtoworlds[:, :3, 3]
        self.scene_scale = float(np.max(np.linalg.norm(cl - cl.mean(0), axis=1)))
        print(f"[toyo parser] frames {len(frames)} points {len(points)} scene_scale {self.scene_scale:.3f} "
              f"normalize {normalize}", flush=True)


class Dataset:
    def __init__(self, parser: Parser, split: str = "train", patch_size: Optional[int] = None, load_depths: bool = False):
        self.parser = parser
        self.split = split
        self.patch_size = patch_size
        hold = np.array([bool(f.get("holdout")) for f in parser.frames])
        idx = np.arange(len(parser.frames))
        self.indices = idx[~hold] if split == "train" else idx[hold]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item: int) -> Dict[str, Any]:
        p = self.parser
        index = self.indices[item]
        f = p.frames[index]
        image = cv2.imread(p.image_paths[index])[..., ::-1]
        m = cv2.imread(os.path.join(p.mask_dir, f["mask"]), 0)
        w, h = f["w"] // p.factor, f["h"] // p.factor
        if p.factor > 1:
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        mask = m > 127
        image = np.ascontiguousarray(image)
        image[~mask] = 0
        fx, fy, cx, cy = [v / p.factor for v in f["K"]]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32)
        return {"K": torch.from_numpy(K).float(), "camtoworld": torch.from_numpy(p.camtoworlds[index]).float(),
                "image": torch.from_numpy(image).float(), "image_id": item, "mask": torch.from_numpy(mask).bool()}
