# topmap.py SCENE H0 H1 U0 U1 V0 V1 [SCALE] [NAME]: a top-down map in the site frame (see site.py) of the scene's splats
# in the height slab [H0, H1] (render.html's R.map), with a labelled grid and the capture route (waypoint numbers) on it.
import config
import json, subprocess, sys, base64, io, math, time
from PIL import Image, ImageDraw, ImageFont
import site_frame as sf
sid = sys.argv[1]; h0, h1, u0, u1, v0, v1 = map(float, sys.argv[2:8]); s = int(sys.argv[8]) if len(sys.argv) > 8 else 30
out = f"{config.WORK}/maps/{sys.argv[9] if len(sys.argv) > 9 else sid}.png"
C = config.CDP
def ev(e):
    r = subprocess.run(C + ["eval", ":", e], capture_output=True, text=True); return json.loads(r.stdout) if r.stdout.strip() else None
if ev('window.R?.meta?.id ?? ""') != sid or not ev("!!window.LOADED"):
    subprocess.run(C + ["nav", ":", f"{config.URL}/render.html?scene={sid}&ext=1"], check=True, capture_output=True)
    for _ in range(100):
        time.sleep(0.3)
        if ev("window.READY === true"): break
    ev("R.load().then(() => (window.LOADED = true))")
d = ev(f"R.map({json.dumps(sf.M(sid).tolist())},{h0},{h1},{u0},{u1},{v0},{v1},{s})")
im = Image.open(io.BytesIO(base64.b64decode(d.split(",", 1)[1]))).convert("RGB"); dr = ImageDraw.Draw(im); f = ImageFont.load_default(12)
X = lambda u: (u - u0) * s; Y = lambda v: im.height - (v - v0) * s
for g in range(math.ceil(u0), math.floor(u1) + 1):
    dr.line([X(g), 0, X(g), im.height], fill=(60, 60, 0) if g % 5 else (150, 150, 0))
    if g % 5 == 0 or s >= 30: dr.text((X(g) + 2, 2), str(g), fill=(255, 255, 0), font=f); dr.text((X(g) + 2, im.height - 14), str(g), fill=(255, 255, 0), font=f)
for g in range(math.ceil(v0), math.floor(v1) + 1):
    dr.line([0, Y(g), im.width, Y(g)], fill=(60, 60, 0) if g % 5 else (150, 150, 0))
    if g % 5 == 0 or s >= 30: dr.text((2, Y(g) + 2), str(g), fill=(255, 255, 0), font=f); dr.text((im.width - 28, Y(g) + 2), str(g), fill=(255, 255, 0), font=f)
for i, p in enumerate(sf.route(sid)):
    if not (h0 - 0.3 <= p[2] <= h1 + 0.6): continue
    dr.ellipse([X(p[0]) - 2, Y(p[1]) - 2, X(p[0]) + 2, Y(p[1]) + 2], fill=(0, 200, 255))
    if i % 5 == 0: dr.text((X(p[0]) + 3, Y(p[1]) - 6), str(i), fill=(0, 255, 255), font=f)
im.save(out); print(out, im.size)
