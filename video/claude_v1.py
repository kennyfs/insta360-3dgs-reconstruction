# claude_v1.py: the promo storyboard "claude-v1" (claude_v1.json, played by preview.html). Every path is drawn in the
# site frame (site_frame.py) on the top-down maps of topmap.py: a centred shot runs on the measured axis of its subject
# (tower, auditorium stage, blackboard, music room stage, library hall) and faces it squarely, with a fixed bearing.
# A key: t seconds, p = (u, v, h) site position, then b = bearing (0 = +v, 90 = +u) or at = (u, v, h) to look at, and
# pitch (degrees up; with "at" it is added to the aim).
import os, config
import json, math
import numpy as np
import site_frame as sf
from cam import shot

AX = -53.45                      # main building: the axis through gate, pond and tower (u)
AUD = -13.75                     # auditorium: the stage's centre line (v); the walls' middle is -13.92
BOARD_V = 8.74                   # club room: the blackboard's centre (v); the room's middle is 9.65
STAGE_V = 15.97                  # music room: the stage opening's centre (v)
HALL_V = -14.73                  # former library: the pillar rows' centre line, also the west wall's medallion (v)
STAIR = (-116.7, -16.75, -1.3)   # former library: the spiral staircase

def view_keys(sid, keys):
    """Site-frame keys as cam.py keys (viewer position, yaw, pitch)."""
    Minv = np.linalg.inv(sf.M(sid)); out = []
    for k in keys:
        p = np.array(k["p"], float)
        if "at" in k:
            d = np.array(k["at"], float) - p; d /= np.linalg.norm(d)
            pt = math.asin(d[2]) + math.radians(k.get("pitch", 0)); b = math.atan2(d[0], d[1])
        else: b, pt = math.radians(k["b"]), math.radians(k.get("pitch", 0))
        d = Minv[:3, :3] @ np.array([math.sin(b) * math.cos(pt), math.cos(b) * math.cos(pt), math.sin(pt)]); d /= np.linalg.norm(d)
        yaw = math.degrees(math.atan2(d[0], -d[2]))
        if out: yaw = out[-1]["yaw"] + (yaw - out[-1]["yaw"] + 180) % 360 - 180   # the short way round from the key before
        out.append({"t": k["t"], "pos": sf.to_view(sid, p).tolist(), "yaw": yaw, "pitch": math.degrees(math.asin(d[1]))})
    return out
G2 = lambda z: tuple(sf.to_site("m1_g2", [0.28, 0.03, z]))  # the 2F corridor's centre line, from the viewer frame
G2B = math.degrees(math.atan2(*(np.array(G2(-22.5)) - np.array(G2(-3.0)))[:2]))

T = {
    "front": ["1937年竣工　ヴォーリズ建築", "1937 年落成・沃里斯設計", "Built in 1937 · designed by W. M. Vories"],
    "corridor": ["二階廊下", "二樓走廊", "Second-floor corridor"],
    "auditorium": ["講堂", "禮堂", "Auditorium"],
    "club": ["部室", "社團教室", "Club room"],
    "music": ["音楽室", "音樂教室", "Music room"],
    "library": ["旧図書館（酬徳記念図書館）", "舊圖書館（酬德紀念圖書館）", "Former library (Shutoku Memorial Library)"],
}
TITLE = ["豊郷小学校旧校舎群", "豐鄉小學校舊校舍群", "Toyosato Elementary School, Old Buildings"]
END = {"lines": [["ブラウザで、自由に歩ける。", "在瀏覽器裡，自由漫步。", "Walk through it, right in your browser."]], "url": "toyosato-3dgs.pages.dev"}

# (name, scene, caption, fov, keys)
TOWER = (-54.0, 6.4, 2.4)
BAL_V = -18.38                   # former library 2F: the centre of the balcony opening onto the hall (v)
SHOTS = [
    # On the axis from the hedge to the pond, long lens, rising a little: the tower stays dead centre, under the title
    # (tilted up enough to keep the hedge below the frame and the title in the sky).
    ("open", "m1_x1", None, 40, [
        {"t": 0, "p": (AX, -38, -2.0), "b": 0, "pitch": 9.5}, {"t": 7.5, "p": (AX, -22, -1.6), "b": 0, "pitch": 8}]),
    # Three-quarter view: an arc along the pond's east side, held on the tower (it starts past the lamp post).
    ("front", "m1_x1", "front", 50, [
        {"t": 0, "p": (-43.4, -13.0, -1.9), "at": TOWER}, {"t": 2.75, "p": (-44.2, -10.3, -1.85), "at": TOWER},
        {"t": 5.5, "p": (-45.0, -8.0, -1.8), "at": TOWER}]),
    ("corridor", "m1_g2", "corridor", 52, [
        {"t": 0, "p": (-58.0, 11.7, 1.74), "b": 271.0, "pitch": -2}, {"t": 5.5, "p": (-72.0, 11.95, 1.8), "b": 271.0, "pitch": -2}]),
    # Down the centre aisle, rising from bench height.
    ("auditorium", "m1_f1", "auditorium", 60, [
        {"t": 0, "p": (-3.0, AUD, -1.85), "b": 90, "pitch": 1}, {"t": 6.5, "p": (3.6, AUD, -1.2), "b": 90, "pitch": 1}]),
    # From the wall opposite the blackboard straight to it, on the board's centre line (over the tea table, level enough to keep the near
    # ceiling lamp above the frame).
    ("club_board", "m1_e1", "club", 56, [
        {"t": 0, "p": (-57.1, BOARD_V, 4.8), "b": 90, "pitch": -2}, {"t": 7.5, "p": (-53.4, BOARD_V, 4.65), "b": 90, "pitch": 0}]),
    # Music room: from opposite the stage, straight to it.
    ("music", "m1_e1", "music", 60, [
        {"t": 0, "p": (-50.5, STAGE_V, 4.7), "b": 270, "pitch": 0}, {"t": 5.5, "p": (-52.9, STAGE_V, 4.7), "b": 270, "pitch": 0}]),
    ("libpath", "m1_x1", "library", 55, [
        {"t": 0, "p": (-84.2, HALL_V, -2.25), "b": 270, "pitch": 9}, {"t": 3.5, "p": (-85.9, HALL_V, -2.05), "b": 270, "pitch": 10}]),
    # The hall, past its first pillars: a slow rise and tilt up to the two balconies.
    ("library_hall", "m0c08", "library", 65, [
        {"t": 0, "p": (-104.3, HALL_V, -1.6), "b": 270, "pitch": 6}, {"t": 5, "p": (-105.0, HALL_V, -1.05), "b": 270, "pitch": 10}]),
    # The display room: turning from the posters round to the spiral staircase.
    ("library_pan", "m0c08", None, 65, [
        {"t": 0, "p": (-114.0, -18.5, -1.85), "b": 27, "pitch": 0}, {"t": 4, "p": (-114.5, -18.25, -1.85), "b": -14, "pitch": 1},
        {"t": 8, "p": (-115.0, -18.0, -1.85), "b": -62, "pitch": 3}]),
    # Upstairs: a turn along the shelves of figures and the standees, then to the balcony and down into the hall.
    ("library_2f", "m0c08", None, 62, [
        {"t": 0, "p": (-114.9, -18.6, 0.62), "b": 295, "pitch": -1}, {"t": 6.5, "p": (-114.7, -18.6, 0.62), "b": 375, "pitch": -1},
        {"t": 11.5, "p": (-114.4, BAL_V, 0.7), "b": 450, "pitch": -8}, {"t": 14.5, "p": (-112.85, BAL_V, 1.0), "b": 450, "pitch": -10}]),
    # Closing: back on the axis, pulling away from the tower and rising under the end card.
    ("end", "m1_x1", None, 45, [
        {"t": 0, "p": (AX, -14, -1.8), "b": 0, "pitch": 9}, {"t": 7, "p": (AX, -21, -1.2), "b": 0, "pitch": 9}]),
]
HOLD = 3.0
board = {"name": "claude-v1", "shots": [], "title": TITLE, "end": END, "hold": HOLD}
total = 0
for name, sid, cap, fov, keys in SHOTS:
    vk = view_keys(sid, keys); frames, info = shot(sid, vk, fov); s = sf.scale(sid)
    yaw = [math.degrees(math.atan2(f["dir"][0], -f["dir"][2])) for f in frames]
    rate = max(abs((b - a + 180) % 360 - 180) for a, b in zip(yaw, yaw[1:])) * 30
    board["shots"].append({"name": name, "scene": sid, "cap": T.get(cap), "cut": False, "frames": frames, "info": info})
    total += info["seconds"]
    print(f"{name:14s} {sid:6s} {info['seconds']:4.1f} s  speed {info['max_speed'] * s:4.1f} /s  turn {rate:4.1f} deg/s  off route {info['max_dev_m'] * s:4.2f}")
print(f"total {total + HOLD:.1f} s with the end hold"); assert total + HOLD <= 90
json.dump(board, open(os.path.join(config.DATA, "claude_v1.json"), "w"), default=float)
# The same storyboard as editable keys, in the form editor.html loads.
json.dump({"shots": [{"name": n, "scene": sid, "cap": T.get(cap) or ["", "", ""], "fov": fov, "keys": [{"t": k["t"], "pos": [round(v, 3) for v in k["pos"]], "yaw": round(k["yaw"], 2), "pitch": round(k["pitch"], 2)} for k in view_keys(sid, keys)]}
                     for n, sid, cap, fov, keys in SHOTS], "title": TITLE, "end": END}, open(os.path.join(config.DATA, "claude_v1_keys.json"), "w"), ensure_ascii=False, indent=1)
