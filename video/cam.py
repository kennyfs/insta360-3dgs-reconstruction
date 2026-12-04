# cam.py: camera paths from keyframes, for the promo shots (claude_v1.py). A key is a dict:
#   t      seconds from the start of the shot
#   wp     where: a waypoint index of the scene's capture route (fractions interpolate along the route),
#   off    [dx, dz] metres added in the viewer's horizontal plane, dy metres added to the capture height
#   yaw    look direction in degrees (0 = viewer -Z, 90 = +X, as in the pano sheets), or
#   look   look at a waypoint index (its position at capture height), plus yo degrees
#   pitch  degrees, up positive (default -4)
# Position, yaw and pitch follow clamped cubic splines through the keys (zero speed at the first and last key, so a
# shot starts and ends gently). The capture was 360 degree video, so any look direction from the route is well
# covered; the position is what must stay near the route, and dev reports how far each frame strays from it.
import json, math
import numpy as np

class CubicSpline:
    """Clamped cubic spline (zero first derivative at both ends) through (T, Y); Y may be (n,) or (n, k)."""
    def __init__(self, T, Y, bc_type="clamped"):
        T = np.asarray(T, float); Y = np.asarray(Y, float); self.T = T; self.Y = Y; n = len(T); h = np.diff(T)
        if n == 2: self.M = np.zeros_like(Y); self.h = h; self.D = np.zeros_like(Y); self._two = True; return
        self._two = False
        A = np.zeros((n, n)); r = np.zeros((n,) + Y.shape[1:])
        dy = (Y[1:] - Y[:-1]) / h.reshape((-1,) + (1,) * (Y.ndim - 1))
        A[0, 0], A[0, 1] = 2 * h[0], h[0]; r[0] = 6 * dy[0]
        A[-1, -2], A[-1, -1] = h[-1], 2 * h[-1]; r[-1] = -6 * dy[-1]
        for i in range(1, n - 1): A[i, i - 1], A[i, i], A[i, i + 1] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]; r[i] = 6 * (dy[i] - dy[i - 1])
        self.M = np.linalg.solve(A, r); self.h = h
    def __call__(self, t):
        T, Y = self.T, self.Y
        i = int(np.clip(np.searchsorted(T, t) - 1, 0, len(T) - 2)); h = self.h[i]; a = (T[i + 1] - t) / h; b = (t - T[i]) / h
        if self._two:  # smoothstep between two keys
            u = b * b * (3 - 2 * b); return Y[i] * (1 - u) + Y[i + 1] * u
        return a * Y[i] + b * Y[i + 1] + ((a ** 3 - a) * self.M[i] + (b ** 3 - b) * self.M[i + 1]) * h * h / 6

import config
SCENES = {s["id"]: s for s in json.load(open(config.SCENES))}
FPS = 30

def route(sid):
    return np.array([w["pos"] for w in SCENES[sid]["waypoints"]], float)

def at_wp(P, x):
    i = int(np.clip(math.floor(x), 0, len(P) - 2)); u = x - i
    return P[i] * (1 - u) + P[i + 1] * u

def dist_to_route(P, q):
    a, b = P[:-1], P[1:]; ab = b - a; t = np.clip(((q - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
    return np.linalg.norm(a + ab * t[:, None] - q, axis=1).min()

def resolve(sid, keys):
    """The keys as absolute poses {t, pos, yaw, pitch}, yaw unwrapped along the shot; the editor (editor.html) uses this form."""
    P = route(sid); out = []
    prev = None
    for k in keys:
        p = (np.array(k["pos"], float) if "pos" in k else at_wp(P, k["wp"])).copy()
        dx, dz = k.get("off", [0, 0]); p[0] += dx; p[2] += dz; p[1] += k.get("dy", 0)
        pitch = k.get("pitch", -4)
        if "aimpt" in k:  # look at a 3D point (picked with render.html's R.pick); "pitch" then adds to the aim
            q = np.array(k["aimpt"], float); v = q - p
            y = math.degrees(math.atan2(v[0], -v[2])) + k.get("yo", 0)
            pitch = math.degrees(math.atan2(v[1], math.hypot(v[0], v[2]))) + k.get("pitch", 0)
        elif "yaw" in k: y = k["yaw"]
        elif "aim" in k:  # look at a fixed point: aim = [wp, yaw, dist], the point dist metres from waypoint wp along yaw
            w, ay, ad = k["aim"]; q = at_wp(P, w) + ad * np.array([math.sin(math.radians(ay)), 0, -math.cos(math.radians(ay))])
            y = math.degrees(math.atan2(q[0] - p[0], -(q[2] - p[2]))) + k.get("yo", 0)
        else:
            q = at_wp(P, k["look"]); y = math.degrees(math.atan2(q[0] - p[0], -(q[2] - p[2]))) + k.get("yo", 0)
        if prev is not None:  # unwrap: turn the short way unless the keys say otherwise with "spin"
            y = prev + ((y - prev + 180) % 360 - 180) + 360 * k.get("spin", 0)
        prev = y
        out.append({"t": k["t"], "pos": [round(float(v), 3) for v in p], "yaw": round(y, 2), "pitch": round(pitch, 2)})
    return out

def shot(sid, keys, fov=60):
    P = route(sid)
    R = resolve(sid, keys)
    T = np.array([k["t"] for k in R]); X = np.array([k["pos"] for k in R]); Y = [k["yaw"] for k in R]; Pt = [k["pitch"] for k in R]
    sx = CubicSpline(T, X, bc_type="clamped"); sy = CubicSpline(T, Y, bc_type="clamped"); sp = CubicSpline(T, Pt, bc_type="clamped")
    frames, devs = [], []
    for i in range(int(round(T[-1] * FPS)) + 1):
        t = i / FPS; p = sx(t); y = math.radians(float(sy(t))); pt = math.radians(float(sp(t)))
        d = [math.sin(y) * math.cos(pt), math.sin(pt), -math.cos(y) * math.cos(pt)]
        frames.append({"pos": [round(float(v), 4) for v in p], "dir": [round(v, 5) for v in d], "fov": fov})
        devs.append(dist_to_route(P, p))
    speed = np.linalg.norm(np.diff(np.array([f["pos"] for f in frames]), axis=0), axis=1) * FPS
    return frames, {"seconds": round(T[-1], 1), "max_dev_m": round(max(devs), 2), "max_speed": round(float(speed.max()), 1)}
