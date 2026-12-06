#!/usr/bin/env bash
# Workstation post-processing of an M1 part: trained PLY (training coords) minus voted people and floaters (keep mask)
# -> scene coords (metric, z up) -> SPZ (split into parts above PART_MAX Gaussians) -> viewer metadata -> $T/viewer.
# Usage: m1_post.sh NAME [FRAC]   inputs: $XFER/m1/out_NAME/{ply/*.ply, toyo_transform.json, vote/keep_FRAC.pt},
#        $XFER/m1/scene_NAME/scene.json. Output: $T/viewer/scenes/m1_NAME[_i].spz and an entry in $T/viewer/scenes.json.
set -euo pipefail
cd "$(dirname "$0")/.." && . ./env.sh
NAME=$1; FRAC=${2:-0.5}; ID=m1_$NAME
O=$XFER/m1/out_$NAME; W=$T/post_$ID; SD=$T/viewer/scenes; mkdir -p "$W" "$SD"
PLY=$(ls -t "$O"/ply/*.ply | head -1)
python scripts/ply_unnormalize.py "$PLY" "$O/toyo_transform.json" "$W/scene.ply" "$O/vote/keep_$FRAC.pt"
N=$(grep -a -m1 '^element vertex' "$W/scene.ply" | awk '{print $3}'); PM=${PART_MAX:-600000}; K=${PARTS:-$(( (N + PM - 1) / PM ))}
rm -f "$SD/$ID".spz "$SD/$ID"_[0-9]*.spz "$W"/part_*.ply "$W/part.json"
if [ "$K" -le 1 ]; then
  (cd "$ENVD/tools/spz" && node ply2spz.mjs "$W/scene.ply" "$SD/$ID.spz")
else
  python scripts/ply_split.py "$W/scene.ply" "$K" "$W/part"
  for i in $(seq 0 $((K - 1))); do (cd "$ENVD/tools/spz" && node ply2spz.mjs "$W/part_$i.ply" "$SD/${ID}_$i.spz"); done
  rm -f "$W"/part_*.ply
fi
python scripts/make_viewer_meta.py "$XFER/m1/scene_$NAME/scene.json" "$W/meta.json" --id "$ID" --name "${SCENE_NAME:-$ID}" \
  --url "scenes/$ID.spz" --up 0,0,1 --every "${META_EVERY:-8}"
python3 - "$W/meta.json" "$T/viewer/scenes.json" "$W/part.json" <<'PY'
import glob, json, os, sys
import numpy as np
m = json.load(open(sys.argv[1])); p = sys.argv[2]; pj = sys.argv[3]
sd = os.path.join(os.path.dirname(p), "scenes")
files = sorted(glob.glob(os.path.join(sd, m["id"] + "_[0-9]*.spz")), key=lambda f: int(f[:-4].rsplit("_", 1)[1]))
if files:  # several SPZ parts: "parts" with boxes in viewer coordinates replaces "url"
    boxes = json.load(open(pj)); assert len(boxes) == len(files)
    x, y, z, w = m["quat"]  # three.js order; viewer point = R @ scene point + pos
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m.pop("url", None); m["parts"] = []
    for f, b in zip(files, boxes):
        c = np.array([[b["min"][0] if i == 0 else b["max"][0], b["min"][1] if j == 0 else b["max"][1], b["min"][2] if k == 0 else b["max"][2]]
                      for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        v = c @ R.T + np.array(m["pos"])
        m["parts"].append({"url": "scenes/" + os.path.basename(f), "bytes": os.path.getsize(f), "n": b["n"],
                           "min": v.min(0).round(2).tolist(), "max": v.max(0).round(2).tolist()})
    m["bytes"] = sum(q["bytes"] for q in m["parts"])
else:
    m["bytes"] = os.path.getsize(os.path.join(sd, m["id"] + ".spz"))
cur = json.load(open(p)) if os.path.exists(p) else []
cur = [c for c in cur if c.get("id") != m["id"]] + [m]
json.dump(cur, open(p, "w"), ensure_ascii=False)
print("scenes:", [c.get("id") for c in cur], "parts" if files else "single", m["bytes"] / 1e6, "MB")
PY
