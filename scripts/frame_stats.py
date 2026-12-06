#!/usr/bin/env python3
"""Per-frame stats for a segment: sharpness of each lens (low-res decode) + IMU motion at the frame time.
Usage: frame_stats.py SEG OUT_JSON
Sharpness = variance of Laplacian inside 0.8 x image circle, on a 720x720 gray decode.
"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import telemetry_parser
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from toyo.site import site_file  # noqa: E402

cv2.setNumThreads(2)
seg, out = sys.argv[1], sys.argv[2]
T = os.environ["T"]
src = os.path.join(T, "raw", "insta360_videos")
f00 = [f for f in os.listdir(src) if f.endswith(f"_00_{seg}.insv")][0]
f00 = os.path.join(src, f00)
f10 = f00.replace("_00_", "_10_")
inv = {v["segment"]: v for v in json.load(open(site_file("data_inventory", "videos.json")))}
num, den = map(int, inv[seg]["files"]["00"]["fps"].split("/"))
fps = num / den
nframes = min(inv[seg]["files"]["00"]["nb_frames"], inv[seg]["files"]["10"]["nb_frames"])

S = 720
yy, xx = np.mgrid[:S, :S]
mask = ((xx - S / 2) ** 2 + (yy - S / 2) ** 2) < (0.8 * S / 2) ** 2
cmd = ["ffmpeg", "-v", "error", "-threads", "3", "-i", f00, "-threads", "3", "-i", f10, "-filter_threads", "1",
       "-filter_complex_threads", "1", "-filter_complex",
       f"[0:v]scale={S}:{S}:threads=1,format=gray[a];[1:v]scale={S}:{S}:threads=1,format=gray[b];[a][b]hstack",
       "-fps_mode", "passthrough", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=S * S * 2 * 4)
sharp = []
prev = None
diff = []
while True:
    buf = p.stdout.read(S * S * 2)
    if len(buf) < S * S * 2:
        break
    im = np.frombuffer(buf, np.uint8).reshape(S, 2 * S)
    s = []
    for k in range(2):
        lap = cv2.Laplacian(im[:, k * S:(k + 1) * S], cv2.CV_32F)
        s.append(float(lap[mask].var()))
    sharp.append(s)
    small = cv2.resize(im, (2 * S // 8, S // 8), interpolation=cv2.INTER_AREA).astype(np.float32)
    diff.append(float(np.abs(small - prev).mean()) if prev is not None else 0.0)
    prev = small
p.wait()
sharp = np.array(sharp)[:nframes]
diff = np.array(diff)[:nframes]

imu = telemetry_parser.Parser(f00).normalized_imu()
it = np.array([s["timestamp_ms"] for s in imu]) / 1000.0
acc = np.array([s["accl"] for s in imu])
gyr = np.array([s["gyro"] for s in imu])
ft = np.arange(len(sharp)) / fps
acc_std, gyro_mag = [], []
for t in ft:
    w = (it > t - 0.5) & (it < t + 0.5)
    acc_std.append(float(np.linalg.norm(acc[w].std(0))) if w.any() else 0.0)
    w2 = (it > t - 1 / fps) & (it < t + 1 / fps)
    gyro_mag.append(float(np.linalg.norm(gyr[w2], axis=1).mean()) if w2.any() else 0.0)
json.dump({"seg": seg, "fps": fps, "n": int(len(sharp)), "sharp": sharp.round(2).tolist(), "imgdiff": diff.round(3).tolist(),
           "acc_std": np.round(acc_std, 3).tolist(), "gyro": np.round(gyro_mag, 2).tolist()}, open(out, "w"))
print(seg, len(sharp), "frames; sharp med", np.median(sharp, 0).round(1), "acc_std med", np.median(acc_std).round(2))
