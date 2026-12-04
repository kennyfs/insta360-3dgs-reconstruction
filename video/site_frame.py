# site_frame.py: the site frame shared by every scene (scenes.json "to_merged" plus the site's turn: u along the main corridor, v across it, h up;
# the buildings are axis-aligned in it), and conversions to and from each scene's viewer coordinates. Camera paths are
# designed in the site frame, on the top-down maps of topmap.py, and converted to viewer coordinates for cam.py.
# Bearings in the site frame: 0 = +v, 90 = +u (clockwise seen from above, like a compass with +v as north).
import json, math
import numpy as np
import config
SCENES = {s["id"]: s for s in json.load(open(config.SCENES))}
def _qmat(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
def M(sid):
    """Viewer coordinates -> site frame, 4x4: undo the viewer's quat/pos (file frame), apply to_merged, then turn the
    merged frame by the site's 24 degrees so the buildings are axis-aligned."""
    s = SCENES[sid]; B = np.eye(4); B[:3, :3] = _qmat(s["quat"]); B[:3, 3] = s["pos"]
    a = math.radians(s.get("align_angle", 24)); c, sn = math.cos(a), math.sin(a)
    A = np.array([[c, sn, 0, 0], [-sn, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    return A @ np.array(s["to_merged"], float) @ np.linalg.inv(B)
def to_site(sid, p): return (M(sid) @ np.array([*p, 1.0]))[:3]
def to_view(sid, q): return (np.linalg.inv(M(sid)) @ np.array([*q, 1.0]))[:3]
def scale(sid): return float(np.linalg.norm(M(sid)[:3, 0]))  # site units per viewer unit
def view_yaw(sid, bearing):
    """The viewer yaw (0 = -Z, 90 = +X) of a horizontal site-frame bearing."""
    b = math.radians(bearing); d = np.linalg.inv(M(sid))[:3, :3] @ np.array([math.sin(b), math.cos(b), 0.0])
    return math.degrees(math.atan2(d[0], -d[2]))
def route(sid): return np.array([to_site(sid, w["pos"]) for w in SCENES[sid]["waypoints"]])
