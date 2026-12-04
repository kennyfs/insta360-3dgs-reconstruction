# make_video.py [--board board.json] [--out FILE.mp4] [--shots 3,5]: render board.json (saved by editor.html) to the final
# video, H.264 1080p at the board's frame rate, constant quality CRF 16 by default (--bitrate 2M for a small file). Every shot is rendered at 1920x1080 by render.mjs into a folder named after a hash of its frames,
# so an unchanged shot is never rendered twice and an edited one never reuses stale frames. Everything else — title,
# captions, end card, the end photo, the dips to black, and their timing (board.film) — is film.mjs, captured frame by
# frame through overlay.html by overlays.mjs, exactly as the editor and claude_v1.html show it, and laid over the shots.
# --shots: only the stretch of film from the first to the last of these shots, for a quick test.
import argparse, hashlib, json, os, shutil, subprocess, sys
import config

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = config.WORK
PORT = config.CDP_PORT

ap = argparse.ArgumentParser()
ap.add_argument("--board", default=os.path.join(config.DATA, "board.json"))
ap.add_argument("--out", default=os.path.join(WORK, "toyosato_promo.mp4"))
ap.add_argument("--shots", help="comma separated shot indices, for a quick test")
ap.add_argument("--bitrate", default="crf", help="crf (default): constant quality 16; or an average bitrate for two-pass x264, e.g. 2M")
a = ap.parse_args()
board = json.load(open(a.board))
shots = board["shots"]
FPS = board.get("fps", 30)  # editor.html samples the shots at 60 fps (older boards: 30)

def run(cmd, log):
    with open(log, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode: sys.exit(f"failed: {' '.join(cmd)} (see {log})")

# 1. The shots, rendered (cached by their frames).
dirs, starts, t = [], [], 0
for i, s in enumerate(shots):
    n = len(s["frames"]); starts.append(t); t += (n - 1) / FPS
    h = hashlib.sha1(json.dumps([s["scene"], s["frames"]]).encode()).hexdigest()[:10]
    dirs.append(os.path.join(WORK, "render", f"{s['name']}_{h}"))
pick = sorted(int(x) for x in a.shots.split(",")) if a.shots else list(range(len(shots)))
need = range(pick[0], pick[-1] + 1)
os.makedirs(os.path.join(WORK, "render"), exist_ok=True); os.makedirs(os.path.join(WORK, "ovl"), exist_ok=True)
for i in need:
    s, d = shots[i], dirs[i]; n = len(s["frames"])
    if len([f for f in os.listdir(d) if f.endswith(".jpg")] if os.path.isdir(d) else []) < n:
        sj = d + ".json"; json.dump({"scene": s["scene"], "ext": True, "frames": s["frames"]}, open(sj, "w"))
        print(f"render {i} {s['name']}: {n} frames", flush=True)
        run(["node", os.path.join(HERE, "render.mjs"), PORT, sj, d], d + ".log")

# 2. The film's layers, one PNG per frame (cached by everything they depend on).
key = json.dumps([{k: v for k, v in board.items() if k != "shots"}, [{k: v for k, v in s.items() if k != "frames"} | {"n": len(s["frames"])} for s in shots],
                  open(os.path.join(HERE, "film.mjs")).read(), open(os.path.join(HERE, "overlay.html")).read()])
photo = board.get("end", {}).get("photo")
if photo: key += hashlib.sha1(open(os.path.join(config.SITE, photo), "rb").read()).hexdigest()
ovl = os.path.join(WORK, "ovl", hashlib.sha1(key.encode()).hexdigest()[:10])
if not os.path.isfile(os.path.join(ovl, "done")):
    print("overlays", flush=True); shutil.rmtree(ovl, ignore_errors=True)
    run(["node", os.path.join(HERE, "overlays.mjs"), PORT, a.board, ovl], ovl + ".log"); open(os.path.join(ovl, "done"), "w").close()
N = len([f for f in os.listdir(ovl) if f.endswith(".png")])
# Chrome writes a fully opaque frame (full black, the photo) as an RGB PNG. A format change mid-sequence makes ffmpeg
# rebuild the filter graph, and the two inputs then drift apart by several frames (flashes at every dip to black), so
# every frame is made RGBA.
from PIL import Image
for f in sorted(os.listdir(ovl)):
    if f.endswith(".png"):
        p = os.path.join(ovl, f)
        with open(p, "rb") as fh: ct = fh.read(26)[25]  # PNG colour type: 6 = RGBA
        if ct != 6: Image.open(p).convert("RGBA").save(p)

# 3. One picture per frame: frame k is film time k / FPS, showing the shot running then (the last one holds its last
# frame through the end card and photo).
k0 = round(starts[pick[0]] * FPS)
k1 = N if pick[-1] == len(shots) - 1 else round((starts[pick[-1]] + (len(shots[pick[-1]]["frames"]) - 1) / FPS) * FPS)
seq = os.path.join(WORK, "seq"); shutil.rmtree(seq, ignore_errors=True); os.makedirs(seq)
for k in range(k0, k1):
    i = max(j for j in range(len(shots)) if round(starts[j] * FPS) <= k)
    f = min(k - round(starts[i] * FPS), len(shots[i]["frames"]) - 1)
    os.symlink(os.path.join(dirs[i], f"{f:05d}.jpg"), os.path.join(seq, f"{k - k0:05d}.jpg"))
    os.symlink(os.path.join(ovl, f"{k:05d}.png"), os.path.join(seq, f"{k - k0:05d}.png"))
src = ["-framerate", str(FPS), "-i", os.path.join(seq, "%05d.jpg"), "-framerate", str(FPS), "-i", os.path.join(seq, "%05d.png"),
       "-filter_complex", "[1]format=rgba[o];[0][o]overlay=format=auto,format=yuv420p[out]", "-map", "[out]", "-c:v", "libx264", "-preset", "slow", "-r", str(FPS)]
if a.bitrate == "crf":
    run(["ffmpeg", "-y", *src, "-crf", "16", "-movflags", "+faststart", a.out], a.out + ".log")
else:  # two passes: the bits go where the picture needs them, for a small file at a set size
    rate = ["-b:v", a.bitrate, "-maxrate", f"{float(a.bitrate.rstrip('Mk')) * 1.5:g}{a.bitrate[-1]}", "-bufsize", f"{float(a.bitrate.rstrip('Mk')) * 2:g}{a.bitrate[-1]}"]
    plog = os.path.join(WORK, "x264pass")
    run(["ffmpeg", "-y", *src, *rate, "-pass", "1", "-passlogfile", plog, "-f", "mp4", os.devnull], a.out + ".pass1.log")
    run(["ffmpeg", "-y", *src, *rate, "-pass", "2", "-passlogfile", plog, "-movflags", "+faststart", a.out], a.out + ".log")
print("wrote", a.out, f"({(k1 - k0) / FPS:.1f} s)")
