#!/usr/bin/env bash
# Workstation post-processing of a training run: pruned PLY (training coords) -> scene coords -> drop the excluded
# room -> parts (scripts/kai_scene_parts.sh) -> SOG from the VM (out_RUN/sog/) or SPZ here -> viewer metadata -> $T/site. Usage: kai_post.sh RUN [THR] [ROOM_JSON]
#   inputs: $XFER/kai/out_$RUN/{prune/pruned_<THR>.ply, toyo_transform.json}, $T/train_$RUN/scene.json
#   output: $T/site/scenes/kaigake_${RUN}_<i>.{sog,spz} parts (PART_MAX / PARTS=K), $T/site/scenes.json
#   OUT_SCALE: metric correction of the output (default 0.95). SCENE_NAME / META_SCENE override the display name and the scene.json used for the path waypoints.
set -euo pipefail
cd "$(dirname "$0")/.." && . ./env.sh
RUN=$1; THR=${2:-2.0}; ROOM=${3:-$T/room/room.json}
O=$XFER/kai/out_$RUN; W=$T/post_$RUN; mkdir -p "$W" "$T/site/scenes"
SD=$T/site/scenes; rm -f "$SD/kaigake_${RUN}".spz "$SD/kaigake_${RUN}"_[0-9]*.spz "$SD/kaigake_${RUN}"_[0-9]*.sog "$W"/part_*.ply "$W/part.json"
if [ -f "$O/sog/part.json" ]; then
  # Preferred: SOG parts made on the VM's GPU by colab/kai_sog.sh (same scene preparation, ~15 bytes a splat)
  EXT=sog; cp "$O/sog/part.json" "$W/part.json"; cp "$O"/sog/kaigake_"${RUN}"_[0-9]*.sog "$SD/"
else
  # Fallback: SPZ parts made here (SPZ needs no GPU; smaller parts, ~7 MB each at SH degree 3)
  EXT=spz; PART_MAX=${PART_MAX:-350000} scripts/kai_scene_parts.sh "$O/prune/pruned_$THR.ply" "$O/toyo_transform.json" "$ROOM" "$W"
  for f in "$W"/part_*.ply; do i=${f##*_}; i=${i%.ply}; (cd "$ENVD/tools/spz" && node ply2spz.mjs "$f" "$SD/kaigake_${RUN}_$i.spz"); done
  rm -f "$W"/part_*.ply
fi
S=${OUT_SCALE:-0.95}
python scripts/make_viewer_meta.py "${META_SCENE:-$T/train_$RUN/scene.json}" "$W/meta.json" --id "kaigake_$RUN" \
  --name "${SCENE_NAME:-しゃくなげ學校（旧鎌掛小学校）$RUN}" --url "scenes/kaigake_$RUN.$EXT" --view L0D --up 0,0,1 --scale "$S" --every "${META_EVERY:-8}"
python3 - "$W/meta.json" "$T/site/scenes.json" "$EXT" <<'PY'
import json, os, sys
m = json.load(open(sys.argv[1])); p = sys.argv[2]
import glob
import numpy as np
sd = os.path.join(os.path.dirname(p), "scenes")
ext = sys.argv[3]
files = sorted(glob.glob(os.path.join(sd, m["id"] + "_[0-9]*." + ext)), key=lambda f: int(f[:-4].rsplit("_", 1)[1]))
pj = os.path.join(os.path.dirname(sys.argv[1]), "part.json")
if files:  # several SPZ parts of one model: "parts" (with boxes in viewer coordinates) replaces "url"
    boxes = json.load(open(pj)); assert len(boxes) == len(files)
    x, y, z, w = m["quat"]  # three.js order; viewer point = R @ scene point + pos
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m.pop("url", None); m["parts"] = []
    for f, b in zip(files, boxes):
        mm = (b["min"], b["max"])
        c = np.array([[mm[i][0], mm[j][1], mm[l][2]] for i in (0, 1) for j in (0, 1) for l in (0, 1)])  # box corners
        v = c @ R.T + np.array(m["pos"])
        m["parts"].append({"url": "scenes/" + os.path.basename(f), "bytes": os.path.getsize(f), "n": b["n"],
                           "min": v.min(0).round(2).tolist(), "max": v.max(0).round(2).tolist()})
    m["bytes"] = sum(q["bytes"] for q in m["parts"])
else:
    m["bytes"] = os.path.getsize(os.path.join(sd, m["id"] + "." + ext))
cur = json.load(open(p)) if os.path.exists(p) else []
cur = [c for c in cur if c.get("id") != m.get("id")] + [m]
json.dump(cur, open(p, "w"), ensure_ascii=False)
print("scenes:", [c.get("id") for c in cur])
PY
ls -la "$T/site/scenes/"
