#!/usr/bin/env python3
"""Stage 0 inventory: INSV pairs (ffprobe + trailer metadata) and photo EXIF.

Usage: python -I inventory.py RAW_VIDEO_DIR PHOTO_DIR OUT_DIR
Writes OUT_DIR/videos.json, OUT_DIR/videos.csv, OUT_DIR/photos.csv, OUT_DIR/lens_calib.json
"""
import csv
import glob
import hashlib
import json
import os
import re
import subprocess
import sys

import exifread
import numpy as np
import telemetry_parser

raw_dir, photo_dir, out_dir = sys.argv[1:4]
os.makedirs(out_dir, exist_ok=True)


def ffprobe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "format=duration,size:stream=index,codec_type,codec_name,width,height,r_frame_rate,nb_frames,duration:stream_tags=creation_time",
         "-of", "json", path], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def md5(path, bs=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


videos = []
calibs = {}
for f00 in sorted(glob.glob(os.path.join(raw_dir, "VID_*_00_*.insv"))):
    m = re.match(r"VID_(\d{8})_(\d{6})_00_(\d{3})\.insv", os.path.basename(f00))
    date, hms, seg = m.groups()
    f10 = f00.replace("_00_", "_10_")
    rec = {"segment": seg, "start_local": f"{date}_{hms}", "files": {}}
    for lens, f in (("00", f00), ("10", f10)):
        p = ffprobe(f)
        v = [s for s in p["streams"] if s["codec_type"] == "video"][0]
        rec["files"][lens] = {
            "name": os.path.basename(f), "size": os.path.getsize(f), "md5": md5(f),
            "codec": v["codec_name"], "w": v["width"], "h": v["height"],
            "fps": v["r_frame_rate"], "nb_frames": int(v["nb_frames"]),
            "duration": float(v["duration"]), "creation_time": v.get("tags", {}).get("creation_time"),
        }
    tp = telemetry_parser.Parser(f00)
    t = tp.telemetry()[0]
    md = t["Default"]["Metadata"]
    lens = t.get("Lens", {})
    rec["meta"] = {k: md.get(k) for k in (
        "serial_number", "fw_version", "offset", "original_offset", "dimension", "frame_rate",
        "first_frame_timestamp", "rolling_shutter_time", "gyro_timestamp", "gamma_mode", "hdr_state", "total_time")}
    imu = tp.normalized_imu()
    ts = np.array([s["timestamp_ms"] for s in imu])
    acc = np.array([s["accl"] for s in imu])
    gyr = np.array([s["gyro"] for s in imu])
    rec["imu"] = {"n": len(imu), "t0_ms": float(ts[0]), "t1_ms": float(ts[-1]),
                  "rate_hz": float((len(ts) - 1) / ((ts[-1] - ts[0]) / 1000)),
                  "acc_mean": acc.mean(0).round(3).tolist(), "acc_norm_mean": float(np.linalg.norm(acc, axis=1).mean()),
                  "gyro_abs_mean_dps": np.abs(gyr).mean(0).round(2).tolist()}
    exp = t.get("Exposure", {}).get("Data", [])
    if exp:
        ev = np.array([e["v"] for e in exp])
        rec["exposure_s"] = {"n": len(ev), "min": float(ev.min()), "median": float(np.median(ev)), "max": float(ev.max())}
    calibs[seg] = {"Lens": lens.get("Data"), "Rig": lens.get("Rig")}
    videos.append(rec)
    print(seg, rec["files"]["00"]["nb_frames"], rec["files"]["10"]["nb_frames"],
          round(rec["files"]["00"]["duration"], 1), rec["imu"]["n"], flush=True)

json.dump(videos, open(os.path.join(out_dir, "videos.json"), "w"), indent=1, default=str)
with open(os.path.join(out_dir, "videos.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["segment", "start_local", "duration_s", "frames_00", "frames_10", "size_00", "size_10", "creation_time_utc",
                "acc_mean", "exp_median_s", "exp_max_s"])
    for r in videos:
        a, b = r["files"]["00"], r["files"]["10"]
        w.writerow([r["segment"], r["start_local"], round(a["duration"], 2), a["nb_frames"], b["nb_frames"], a["size"], b["size"],
                    a["creation_time"], r["imu"]["acc_mean"], r.get("exposure_s", {}).get("median"), r.get("exposure_s", {}).get("max")])

# calibration: keep the first, and record whether others are identical
segs = sorted(calibs)
ref = json.dumps(calibs[segs[0]], sort_keys=True, default=str)
same = {s: json.dumps(calibs[s], sort_keys=True, default=str) == ref for s in segs}
json.dump({"reference_segment": segs[0], "identical_to_reference": same, "calib": calibs[segs[0]],
           "offsets": {s: next(r["meta"]["offset"] for r in videos if r["segment"] == s) for s in segs}},
          open(os.path.join(out_dir, "lens_calib.json"), "w"), indent=1, default=str)
print("calib identical across segments:", same)

# photos
rows = []
for p in sorted(glob.glob(os.path.join(photo_dir, "*.jpg"))):
    with open(p, "rb") as fh:
        tg = exifread.process_file(fh, details=False)

    def g(k):
        v = tg.get(k)
        return str(v) if v is not None else ""

    def deg(k, ref):
        v = tg.get(k)
        if v is None:
            return ""
        d = [float(x.num) / float(x.den) for x in v.values]
        s = d[0] + d[1] / 60 + d[2] / 3600
        return round(-s if g(ref) in ("S", "W") else s, 7)

    name = os.path.basename(p)
    if name.startswith("PXL_20250615") or name.startswith("20250616"):
        group = "2025-06"
    elif name.startswith("PXL_20250826"):
        group = "2025-08"
    elif name.startswith("PXL_20260625"):
        group = "2026-06"
    else:
        group = "unknown"
    rows.append({"file": name, "group": group, "model": g("Image Model"), "datetime": g("EXIF DateTimeOriginal"),
                 "offset": g("EXIF OffsetTimeOriginal"), "w": g("EXIF ExifImageWidth"), "h": g("EXIF ExifImageLength"),
                 "orientation": g("Image Orientation"), "focal_mm": g("EXIF FocalLength"), "focal35": g("EXIF FocalLengthIn35mmFilm"),
                 "lat": deg("GPS GPSLatitude", "GPS GPSLatitudeRef"), "lon": deg("GPS GPSLongitude", "GPS GPSLongitudeRef"),
                 "size": os.path.getsize(p), "md5": md5(p)})
with open(os.path.join(out_dir, "photos.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("photos:", len(rows))
