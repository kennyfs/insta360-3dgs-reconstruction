# kaigake_v1.py: a text-free film of the club room (極東魔術昼寝結社 from Chunibyo) in the Kaigake school (kaigake_s4),
# written as DATA/kaigake_keys.json for editor.html?doc=kaigake. Frame: the scene's own, Z up (frame.mjs): u, v, z in scene
# units, heading 0 = +u, 90 = +v. The room spans u -5 (shelves, door in the +v corner) .. +3 (window, banner, kotatsu)
# and v -32.2 (blackboard) .. -24 (standees); eye height z 3.0 (floor ~1.4). Points picked with R.pick.
import json, math, os
import config
BOARD = (-2.55, -32.15, 2.95)      # blackboard centre
KOTATSU = (2.0, -27.3, 1.9)        # kotatsu and the plush, below the banner at (2.97, -28.8, 2.5)
def look(p, q):                     # heading, pitch from p to q
    d = [q[i] - p[i] for i in range(3)]
    return round(math.degrees(math.atan2(d[1], d[0])), 2), round(math.degrees(math.atan2(d[2], math.hypot(d[0], d[1]))), 2)
def k(t, pos, h, p, **o): return {"t": t, "pos": [round(x, 3) for x in pos], "yaw": h, "pitch": p, **o}
shots = []
# 1. in at the door (the capture route goes through it between (-5.6, -27.2) and (-4.6, -27.7)): the room opens up,
#    window and banner ahead
shots.append({"name": "enter", "scene": "kaigake_s4", "fov": 70, "keys": [
    k(0, (-6.0, -27.2, 3.0), -20, -4), k(3.5, (-4.6, -27.72, 3.02), -12, -4), k(7, (-4.0, -28.3, 3.02), 8, -5)]})  # settles just inside the door: further in, a fan fills the frame
# 2. along the standees, side on
shots.append({"name": "standees", "scene": "kaigake_s4", "fov": 58, "keys": [
    k(0, (-1.6, -28.0, 2.75), 92, -5), k(7, (0.2, -28.0, 2.75), 116, -5)]})  # turns left as it slides, so they stay in frame  # the standees stand at u -2.8 .. -0.7, v ~ -25.3; clear of the fan
# 3. an arc around the kotatsu and the plush, the banner above
arc = []
for t, ang in ((0, 145), (4, 180), (8, 215)):
    a = math.radians(ang); p = (KOTATSU[0] + 2.7 * math.cos(a), KOTATSU[1] + 2.7 * math.sin(a), 2.85)
    h, pt = look(p, (KOTATSU[0], KOTATSU[1], 2.2)); arc.append(k(t, p, h, pt))
for i in range(1, len(arc)):        # keep the turn continuous
    while arc[i]["yaw"] - arc[i - 1]["yaw"] > 180: arc[i]["yaw"] -= 360
    while arc[i]["yaw"] - arc[i - 1]["yaw"] < -180: arc[i]["yaw"] += 360
shots.append({"name": "kotatsu", "scene": "kaigake_s4", "fov": 60, "keys": arc})
# 4. straight at the blackboard, centred on it
shots.append({"name": "blackboard", "scene": "kaigake_s4", "fov": 60, "keys": [
    k(0, (BOARD[0], -27.2, 3.0), -90, -1), k(7, (BOARD[0], -30.2, 2.98), -90, -1)]})
# 5. a slow full turn in the middle of the room, ending on the window and banner
shots.append({"name": "turn", "scene": "kaigake_s4", "fov": 72, "keys": [
    k(0, (-1.2, -28.4, 3.2), 0, -6), k(11, (-1.2, -28.4, 3.2), 360, -6)]})
for s in shots: s["cap"] = ["", "", ""]
doc = {"frame": "site", "shots": shots, "title": ["", "", ""], "end": {"lines": [], "url": ""},
       "film": {"end": {"hold": 1.2}, "finalFade": 1.0}}
json.dump(doc, open(os.path.join(config.DATA, "kaigake_keys.json"), "w"), indent=1, ensure_ascii=False)
print(os.path.join(config.DATA, "kaigake_keys.json"), sum(s["keys"][-1]["t"] for s in shots), "s")
