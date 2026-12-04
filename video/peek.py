# peek.py BOARD.json [N] [SHOT,...]: render N evenly spaced frames (first and last included) of every shot, full size,
# into WORK/peek/NN_name/, and tile them into WORK/peek/NN_name.jpg, to check framing and blur
# without rendering the film.
import json, os, shutil, subprocess, sys
import lab
b = json.load(open(sys.argv[1])); n = int(sys.argv[2]) if len(sys.argv) > 2 else 10; only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
OUT = f"{lab.config.WORK}/peek"; os.makedirs(OUT, exist_ok=True)
for i, s in enumerate(b["shots"]):
    if only and s["name"] not in only: continue
    d = f"{OUT}/{i:02d}_{s['name']}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); lab.load(s["scene"]); fr = s["frames"]; args = []
    for k in range(n):
        f = fr[round(k * (len(fr) - 1) / (n - 1))]
        lab.ev(f"R.frame({json.dumps(f['pos'])}, {json.dumps(f['dir'])}, {f['fov']})"); lab.shot(f"{d}/{s['name']}_{k:02d}.jpg"); args += ["-i", f"{d}/{s['name']}_{k:02d}.jpg"]
    cols = 5; lay = "|".join(f"{(k % cols) * 384}_{(k // cols) * 216}" for k in range(n))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args, "-filter_complex", "".join(f"[{k}]scale=384:-1[v{k}];" for k in range(n)) + "".join(f"[v{k}]" for k in range(n)) + f"xstack=inputs={n}:layout={lay}:fill=black", "-q:v", "3", d + ".jpg"], check=True)
    print(d + ".jpg", flush=True)
