#!/usr/bin/env bash
# Workstation post-processing of a training run: pruned PLY (training coords) -> scene coords -> drop the excluded
# room -> SPZ -> viewer metadata -> $T/site. Usage: kai_post.sh RUN [THR] [ROOM_JSON]
#   inputs: $XFER/kai/out_$RUN/{prune/pruned_<THR>.ply, toyo_transform.json}, $T/train_$RUN/scene.json
#   output: $T/site/scenes/kaigake_$RUN.spz (or kaigake_${RUN}_<i>.spz parts; PARTS=K forces K), $T/site/scenes.json
#   OUT_SCALE: metric correction of the output (default 0.95). SCENE_NAME / META_SCENE override the display name and the scene.json used for the path waypoints.
set -euo pipefail
cd "$(dirname "$0")/.." && . ./env.sh
RUN=$1; THR=${2:-2.0}; ROOM=${3:-$T/room/room.json}
O=$XFER/kai/out_$RUN; W=$T/post_$RUN; mkdir -p "$W" "$T/site/scenes"
python scripts/ply_unnormalize.py "$O/prune/pruned_$THR.ply" "$O/toyo_transform.json" "$W/scene.ply"
if [ -f "$ROOM" ]; then
  python scripts/room_exclude.py ply "$W/scene.ply" "$ROOM" "$W/scene_x.ply" && mv "$W/scene_x.ply" "$W/scene.ply"
fi
# Metric correction about the origin (after the room/box exclusion, which uses scene coordinates): OUT_SCALE, default
# 0.95 for Kaigake from the satellite scale bar (north-south 70 m vs 73.5 m reconstructed; east wing 57 m vs 60 m).
S=${OUT_SCALE:-0.95}
if [ "$S" != 1 ]; then
  python3 -c "import json,sys; json.dump({'transform': [[1/$S,0,0,0],[0,1/$S,0,0],[0,0,1/$S,0],[0,0,0,1]]}, open(sys.argv[1],'w'))" "$W/outscale.json"
  python scripts/ply_unnormalize.py "$W/scene.ply" "$W/outscale.json" "$W/scene_s.ply" && mv "$W/scene_s.ply" "$W/scene.ply"
fi
# Split into compact parts of at most ${PART_MAX:-350000} Gaussians (about 7 MB as SPZ at SH degree 3; Cloudflare Pages
# allows 25 MB per file). The viewer loads the parts nearest to the camera first (see "parts" in scenes.json).
N=$(grep -a -m1 '^element vertex' "$W/scene.ply" | awk '{print $3}'); PM=${PART_MAX:-350000}; K=${PARTS:-$(( (N + PM - 1) / PM ))}
rm -f "$T/site/scenes/kaigake_${RUN}".spz "$T/site/scenes/kaigake_${RUN}"_[0-9]*.spz "$W"/part_*.ply "$W/part.json"
if [ "$K" -le 1 ]; then
  (cd "$T/tools/spz" && node ply2spz.mjs "$W/scene.ply" "$T/site/scenes/kaigake_$RUN.spz")
else
  python scripts/ply_split.py "$W/scene.ply" "$K" "$W/part"
  for i in $(seq 0 $((K - 1))); do (cd "$T/tools/spz" && node ply2spz.mjs "$W/part_$i.ply" "$T/site/scenes/kaigake_${RUN}_$i.spz"); done
  rm -f "$W"/part_*.ply
fi
python scripts/make_viewer_meta.py "${META_SCENE:-$T/train_$RUN/scene.json}" "$W/meta.json" --id "kaigake_$RUN" \
  --name "${SCENE_NAME:-しゃくなげ學校（旧鎌掛小学校）$RUN}" --url "scenes/kaigake_$RUN.spz" --view L0D --up 0,0,1 --scale "$S" --every "${META_EVERY:-8}"
python3 - "$W/meta.json" "$T/site/scenes.json" <<'PY'
import json, os, sys
m = json.load(open(sys.argv[1])); p = sys.argv[2]
import glob
import numpy as np
sd = os.path.join(os.path.dirname(p), "scenes")
files = sorted(glob.glob(os.path.join(sd, m["id"] + "_[0-9]*.spz")), key=lambda f: int(f[:-4].rsplit("_", 1)[1]))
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
    m["bytes"] = os.path.getsize(os.path.join(sd, m["id"] + ".spz"))
cur = json.load(open(p)) if os.path.exists(p) else []
cur = [c for c in cur if c.get("id") != m.get("id")] + [m]
json.dump(cur, open(p, "w"), ensure_ascii=False)
print("scenes:", [c.get("id") for c in cur])
PY
ls -la "$T/site/scenes/"
