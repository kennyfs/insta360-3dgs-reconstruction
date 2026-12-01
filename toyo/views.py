"""Virtual pinhole views rendered from the two fisheye lenses (rig frame: x right, y down, z = lens-0 axis).

Each view: square PINHOLE camera, defined by yaw/pitch of its optical axis in the rig frame (upright in the rig frame),
assigned to one lens. cam_from_rig is exact by construction; lens-1 views sit at the lens-1 centre (~2 cm behind).
"""
import json

import numpy as np

from .lens import load_rig

OFF = 55.0  # degrees off the lens axis for the side views


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def view_defs(off=OFF):
    """name -> (lens index, yaw deg, pitch deg). Positive yaw turns right (+x), positive pitch looks down (+y)."""
    d = {}
    for li, base in ((0, 0.0), (1, 180.0)):
        d[f"L{li}C"] = (li, base, 0.0)
        d[f"L{li}L"] = (li, base - off, 0.0)
        d[f"L{li}R"] = (li, base + off, 0.0)
        d[f"L{li}U"] = (li, base, -off)
        d[f"L{li}D"] = (li, base, off)
    return d


def rig_from_view(yaw_deg, pitch_deg):
    # view axes: x right, y down, z forward. Pitch about view x after yaw about rig y.
    # rot_x(+a) maps +z toward -y (up), so negate: positive pitch looks down (+y).
    return rot_y(np.deg2rad(yaw_deg)) @ rot_x(-np.deg2rad(pitch_deg))


class ViewRig:
    def __init__(self, size=1440, fov_deg=90.0, max_angle_deg=97.0, off=OFF):
        self.size = size
        self.f = size / 2 / np.tan(np.deg2rad(fov_deg) / 2)
        self.c = size / 2.0
        self.lenses = load_rig()
        self.defs = view_defs(off)
        self.max_angle = np.deg2rad(max_angle_deg)
        self.maps, self.valid, self.R_rv, self.C = {}, {}, {}, {}
        i = np.arange(size) + 0.5
        u, v = np.meshgrid(i, i)
        rays_view = np.stack([(u - self.c) / self.f, (v - self.c) / self.f, np.ones_like(u)], -1)
        for name, (li, yaw, pitch) in self.defs.items():
            lens = self.lenses[li]
            R_rv = rig_from_view(yaw, pitch)
            rays_rig = rays_view @ R_rv.T
            rays_cam = rays_rig @ lens.R  # v_cam = R^T v_rig (verified convention)
            uv, valid, ang = lens.project(rays_cam)
            valid &= ang <= self.max_angle
            self.maps[name] = (uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32))
            self.valid[name] = valid
            self.R_rv[name] = R_rv
            self.C[name] = np.zeros(3) if li == 0 else np.array(lens.T, float)

    def cam_from_rig(self, name):
        R = self.R_rv[name].T
        t = -R @ self.C[name]
        return R, t

    def colmap_rig_config(self, names):
        """COLMAP rig config (list with one rig). First name is the reference sensor (must be L0C: identity)."""
        cams = []
        for k, name in enumerate(names):
            R, t = self.cam_from_rig(name)
            q = rotmat_to_quat_wxyz(R)
            cam = {"image_prefix": f"{name}/", "camera_model_name": "PINHOLE",
                   "camera_params": [self.f, self.f, self.c, self.c]}
            if k == 0:
                assert np.allclose(R, np.eye(3)) and np.allclose(t, 0), "reference must be identity"
                cam["ref_sensor"] = True
            else:
                cam["cam_from_rig_rotation"] = [float(x) for x in q]
                cam["cam_from_rig_translation"] = [float(x) for x in t]
            cams.append(cam)
        return [{"cameras": cams}]

    def describe(self):
        return {"size": self.size, "f": self.f, "c": self.c, "max_angle_deg": float(np.rad2deg(self.max_angle)),
                "views": {n: {"lens": li, "yaw": y, "pitch": p, "valid_frac": float(self.valid[n].mean())}
                          for n, (li, y, p) in self.defs.items()}}


def rotmat_to_quat_wxyz(R):
    m = R
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


if __name__ == "__main__":
    vr = ViewRig()
    print(json.dumps(vr.describe(), indent=1))
