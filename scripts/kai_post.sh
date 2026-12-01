#!/usr/bin/env bash
# Workstation post-processing of a training run: pruned PLY (training coords) -> scene coords -> drop the excluded
# room -> SPZ -> viewer metadata -> $T/site. Usage: kai_post.sh RUN [THR] [ROOM_JSON]
#   inputs: $XFER/kai/out_$RUN/{prune/pruned_<THR>.ply, toyo_transform.json}, $T/train_$RUN/scene.json
#   output: $T/site/scenes/kaigake_$RUN.spz, $T/site/scenes.json
set -euo pipefail
cd "$(dirname "$0")/.." && . ./env.sh
RUN=$1; THR=${2:-2.0}; ROOM=${3:-$T/room/room.json}
O=$XFER/kai/out_$RUN; W=$T/post_$RUN; mkdir -p "$W" "$T/site/scenes"
python scripts/ply_unnormalize.py "$O/prune/pruned_$THR.ply" "$O/toyo_transform.json" "$W/scene.ply"
if [ -f "$ROOM" ]; then
  python scripts/room_exclude.py ply "$W/scene.ply" "$ROOM" "$W/scene_x.ply" && mv "$W/scene_x.ply" "$W/scene.ply"
fi
(cd "$T/tools/spz" && node ply2spz.mjs "$W/scene.ply" "$T/site/scenes/kaigake_$RUN.spz")
python scripts/make_viewer_meta.py "$T/train_$RUN/scene.json" "$W/meta.json" --id "kaigake_$RUN" \
  --name "しゃくなげ學校（旧鎌掛小学校）$RUN" --url "scenes/kaigake_$RUN.spz" --view L0D --up 0,0,1
python3 - "$W/meta.json" "$T/site/scenes.json" <<'PY'
import json, os, sys
m = json.load(open(sys.argv[1])); p = sys.argv[2]
cur = json.load(open(p)) if os.path.exists(p) else []
cur = [c for c in cur if c.get("id") != m.get("id")] + [m]
json.dump(cur, open(p, "w"), ensure_ascii=False)
print("scenes:", [c.get("id") for c in cur])
PY
ls -la "$T/site/scenes/"
