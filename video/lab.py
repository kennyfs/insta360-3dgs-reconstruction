# lab.py: test renders in the site frame (site_frame.py), through render.html in the headless Chrome (config.CDP_PORT).
#   python3 lab.py sheet NAME SCENE COLS SPEC...   SPEC = u,v,h:bearing[:pitch[:fov]]; tiles 480 px thumbnails into
#                                                  WORK/lab/NAME.jpg and keeps the full frames in lab/NAME/
# As a module: load(sid), frame(sid, pos, bearing, pitch, fov), pick(sid, x, y) -> site point under a pixel, shot(path).
import json, math, os, subprocess, sys, time, shutil, base64
import numpy as np
import site_frame as sf
import config
C = config.CDP
OUT = f"{config.WORK}/lab"
def ev(e):
    r = subprocess.run(C + ["eval", ":", e], capture_output=True, text=True); return json.loads(r.stdout) if r.stdout.strip() else None
def load(sid):
    if ev('window.R?.meta?.id ?? ""') == sid and ev("!!window.LOADED"): return
    subprocess.run(C + ["nav", ":", f"{config.URL}/render.html?scene={sid}&ext=1"], check=True, capture_output=True)
    for _ in range(100):
        time.sleep(0.3)
        if ev("window.READY === true"): break
    ev("R.load().then(() => (window.LOADED = true))")
def view_pose(sid, pos, bearing, pitch):
    """Viewer position and unit direction for a site-frame position, bearing (0 = +v, 90 = +u) and pitch."""
    b, pt = math.radians(bearing), math.radians(pitch)
    d = np.linalg.inv(sf.M(sid))[:3, :3] @ np.array([math.sin(b) * math.cos(pt), math.cos(b) * math.cos(pt), math.sin(pt)])
    return sf.to_view(sid, pos).tolist(), (d / np.linalg.norm(d)).tolist()
def frame(sid, pos, bearing, pitch=0, fov=60):
    load(sid); p, d = view_pose(sid, pos, bearing, pitch); return ev(f"R.frame({json.dumps(p)}, {json.dumps(d)}, {fov})")
def pick(sid, x, y):
    r = ev(f"R.pick({x}, {y})"); return None if not r else [round(float(v), 2) for v in sf.to_site(sid, r["p"])] + [r["d"] * sf.scale(sid)]
def shot(path):
    d = ev('document.querySelector("canvas").toDataURL("image/jpeg", 0.93)'); open(path, "wb").write(base64.b64decode(d.split(",", 1)[1]))
if __name__ == "__main__" and sys.argv[1] == "sheet":
    name, sid, cols = sys.argv[2], sys.argv[3], int(sys.argv[4]); d = f"{OUT}/{name}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    args, filt, n = [], "", 0
    for sp in sys.argv[5:]:
        a = sp.split(":"); pos = [float(v) for v in a[0].split(",")]
        frame(sid, pos, float(a[1]), float(a[2]) if len(a) > 2 else 0, float(a[3]) if len(a) > 3 else 60); shot(f"{d}/{n:03d}.jpg")
        args += ["-i", f"{d}/{n:03d}.jpg"]; lab = sp.replace(":", " ")
        filt += f"[{n}]scale=480:-1,drawtext=text='{n} | {lab}':x=4:y=4:fontsize=15:fontcolor=yellow:box=1:boxcolor=black@0.5[v{n}];"; n += 1
    lay = "|".join(f"{(i % cols) * 480}_{(i // cols) * 270}" for i in range(n))
    if n == 1: shutil.copy(f"{d}/000.jpg", d + ".jpg")
    else: subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args, "-filter_complex", filt + "".join(f"[v{i}]" for i in range(n)) + f"xstack=inputs={n}:layout={lay}:fill=black", "-q:v", "3", d + ".jpg"], check=True)
    print(d + ".jpg")
