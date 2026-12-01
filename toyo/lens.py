"""Insta360 ONE X2 dual-fisheye lens model (factory calibration from the INSV trailer).

Model (Mei / unified omnidirectional + Brown k1..k3, p1, p2), per Gyroflow's insta360 model:
    v = ray / |ray|                     (camera frame: x right, y down, z forward)
    x, y = v.x / (v.z + xi), v.y / (v.z + xi)
    r2 = x^2 + y^2 ; radial = 1 + k1 r2 + k2 r2^2 + k3 r2^3
    xd = x radial + 2 p1 x y + p2 (r2 + 2 x^2)
    yd = y radial + p1 (r2 + 2 y^2) + 2 p2 x y
    u = fx xd + cx ; v = fy yd + cy     (pixels in the 2880x2880 recorded frame)
Valid up to fov_limit (100 deg off-axis).
"""
import json
import os

import numpy as np


def quat_to_R(w, x, y, z):
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class MeiLens:
    def __init__(self, cam: dict):
        intr = cam["intrinsics"]
        mei = intr["model"]["Mei"]
        self.xi = float(mei["xi"])
        self.k1, self.k2, self.k3 = map(float, mei["dist"]["BrownV3"]["k"])
        self.p1, self.p2 = map(float, mei["dist"]["BrownV3"]["p"])
        self.fx, self.fy = map(float, intr["focal"])
        self.cx, self.cy = map(float, intr["centre"])
        a = cam.get("calib_to_picture", {}).get("a", [[1, 0], [0, 1]])
        t = cam.get("calib_to_picture", {}).get("t", [0, 0])
        self.A = np.array(a, float)
        self.t = np.array(t, float)
        q = cam["rotation"]
        self.R = quat_to_R(q["w"], q["x"], q["y"], q["z"])
        self.T = np.array(cam.get("translation", [0, 0, 0]), float)
        self.fov_limit = float(cam.get("fov_limit", np.deg2rad(100)))
        self.circle_c = np.array(cam["image_circle"]["centre"], float)
        self.circle_r = float(cam["image_circle"]["radius"])

    def project(self, rays):
        """rays (...,3) in this lens' camera frame -> pixels (...,2), valid mask (...)"""
        v = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
        den = v[..., 2] + self.xi
        x = v[..., 0] / den
        y = v[..., 1] / den
        r2 = x * x + y * y
        radial = 1 + self.k1 * r2 + self.k2 * r2 * r2 + self.k3 * r2 * r2 * r2
        xd = x * radial + 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x)
        yd = y * radial + self.p1 * (r2 + 2 * y * y) + 2 * self.p2 * x * y
        u = self.fx * xd + self.cx
        w = self.fy * yd + self.cy
        uv = np.stack([u, w], -1) @ self.A.T + self.t
        ang = np.arccos(np.clip(v[..., 2], -1, 1))
        valid = (ang <= self.fov_limit) & (uv[..., 0] >= 0) & (uv[..., 0] <= 2879) & (uv[..., 1] >= 0) & (uv[..., 1] <= 2879)
        return uv, valid, ang


def load_rig(calib_json=None):
    calib_json = calib_json or os.path.join(os.path.dirname(__file__), "..", "data_inventory", "lens_calib.json")
    c = json.load(open(calib_json))
    cams = c["calib"]["Rig"]["projection"]["kind"]["Rig"]["cameras"]
    return [MeiLens(cams[0]), MeiLens(cams[1])]
