#!/usr/bin/env bash
# Workstation post-processing of a Spirula scene (colab/spirula_chain.sh) -> viewer files + metadata in VIEWER/scenes.json.
# Preferred: the SOG parts the chain made on the GPU (out_NAME/sog/: NAME_i.sog + part.json; colab/sog_parts.sh).
# Fallback (no sog/): spirula.ply (scene coords already) minus voted people/floaters (vote/keep_FRAC.pt) -> SPZ parts here.
# Usage: sp_post.sh NAME ID SCENE_JSON [FRAC]
#   inputs: Drive work/train/out_NAME/spirula.ply, $XFER/train/out_NAME/vote/keep_FRAC.pt
#   env: VIEWER (default $T/viewer), META (existing meta JSON to reuse instead of make_viewer_meta), SCENE_NAME, PART_MAX
set -euo pipefail
cd "$(dirname "$0")/.." && . ./env.sh
NAME=$1; ID=$2; SCJ=$3; FRAC=${4:-0.5}
O=$XFER/train/out_$NAME; W=$T/post_$ID; V=${VIEWER:-$T/viewer}; SD=$V/scenes; mkdir -p "$W" "$SD"
rm -f "$SD/$ID".spz "$SD/$ID"_[0-9]*.spz "$SD/$ID"_[0-9]*.sog
if [ -f "$O/sog/part.json" ]; then
  EXT=sog; cp "$O/sog/part.json" "$W/part.json"
  for f in "$O"/sog/"$NAME"_[0-9]*.sog; do i=${f##*_}; cp "$f" "$SD/${ID}_$i"; done
else
EXT=spz
[ -f "$W/spirula.ply" ] || rclone copy "${GD:-gd:}work/train/out_$NAME/spirula.ply" "$W/" -q 2>&1 | grep -v client_id || true
echo '{"transform": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}' > "$W/identity.json"
python scripts/ply_unnormalize.py "$W/spirula.ply" "$W/identity.json" "$W/scene.ply" "$O/vote/keep_$FRAC.pt"
N=$(grep -a -m1 '^element vertex' "$W/scene.ply" | awk '{print $3}'); PM=${PART_MAX:-600000}; K=$(( (N + PM - 1) / PM ))
rm -f "$W"/part_*.ply "$W/part.json"
python scripts/ply_split.py "$W/scene.ply" "$K" "$W/part"
for i in $(seq 0 $((K - 1))); do (cd "$ENVD/tools/spz" && node ply2spz.mjs "$W/part_$i.ply" "$SD/${ID}_$i.spz"); done
rm -f "$W"/part_*.ply
fi
if [ -n "${META:-}" ]; then cp "$META" "$W/meta.json"; else
  python scripts/make_viewer_meta.py "$SCJ" "$W/meta.json" --id "$ID" --name "${SCENE_NAME:-$ID}" --url "scenes/$ID.spz" --up 0,0,1 --every 8
fi
# learned sky (SKY=1 runs): image + rotation from viewer directions to the trainer's frame (see setSky in index.html)
SKYJ=""; if [ -f "$O/sky.webp" ]; then cp "$O/sky.webp" "$SD/${ID}_sky.webp"; SKYJ="$O/scene_transform.json"; fi
python3 - "$W/meta.json" "$V/scenes.json" "$W/part.json" "$SD" "$EXT" "$SKYJ" <<'PY'
import glob, json, os, sys
import numpy as np
m = json.load(open(sys.argv[1])); p, pj, sd, ext = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
files = sorted(glob.glob(os.path.join(sd, m["id"] + "_[0-9]*." + ext)), key=lambda f: int(f[:-4].rsplit("_", 1)[1]))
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
m.pop("sky", None)
if len(sys.argv) > 6 and sys.argv[6]:
    Rtw = np.array(json.load(open(sys.argv[6]))["train_from_world"]["rotation"]["matrix_3x3"], dtype=float)
    M = Rtw @ R.T  # viewer direction -> scene (world) direction -> trainer frame
    m["sky"] = {"url": f"scenes/{m['id']}_sky.webp", "m": M.round(6).flatten().tolist()}
cur = json.load(open(p)) if os.path.exists(p) else []
cur = [c for c in cur if c.get("id") != m["id"]] + [m]
json.dump(cur, open(p, "w"), ensure_ascii=False)
print("scenes:", [c.get("id") for c in cur], len(files), "parts", m["bytes"] / 1e6, "MB")
PY
