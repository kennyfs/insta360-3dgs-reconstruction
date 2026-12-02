#!/usr/bin/env bash
# Kaigake scene preparation shared by the workstation (kai_post.sh) and the Colab VM (colab/kai_sog.sh):
# pruned PLY (training coords) -> scene coords -> drop the excluded room/boxes -> metric correction (OUT_SCALE) ->
# k-d split into parts of at most PART_MAX Gaussians -> OUT_DIR/part_<i>.ply + OUT_DIR/part.json (boxes in scene coords).
# Usage: kai_scene_parts.sh PRUNED_PLY TOYO_TRANSFORM_JSON ROOM_JSON|none OUT_DIR   env: OUT_SCALE (0.95), PART_MAX, PARTS
set -euo pipefail
IN=$1; XF=$2; ROOM=$3; W=$4; mkdir -p "$W"; cd "$(dirname "$0")/.."
python scripts/ply_unnormalize.py "$IN" "$XF" "$W/scene.ply"
if [ "$ROOM" != none ] && [ -f "$ROOM" ]; then
  python scripts/room_exclude.py ply "$W/scene.ply" "$ROOM" "$W/scene_x.ply" && mv "$W/scene_x.ply" "$W/scene.ply"
fi
# Metric correction about the origin (after the room/box exclusion, which uses scene coordinates): OUT_SCALE, default
# 0.95 for Kaigake from the satellite scale bar (north-south 70 m vs 73.5 m reconstructed; east wing 57 m vs 60 m).
S=${OUT_SCALE:-0.95}
if [ "$S" != 1 ]; then
  python3 -c "import json,sys; json.dump({'transform': [[1/$S,0,0,0],[0,1/$S,0,0],[0,0,1/$S,0],[0,0,0,1]]}, open(sys.argv[1],'w'))" "$W/outscale.json"
  python scripts/ply_unnormalize.py "$W/scene.ply" "$W/outscale.json" "$W/scene_s.ply" && mv "$W/scene_s.ply" "$W/scene.ply"
fi
N=$(grep -a -m1 '^element vertex' "$W/scene.ply" | awk '{print $3}'); PM=${PART_MAX:-1000000}; K=${PARTS:-$(( (N + PM - 1) / PM ))}
rm -f "$W"/part_*.ply "$W/part.json"
python scripts/ply_split.py "$W/scene.ply" "$K" "$W/part"
rm -f "$W/scene.ply"; echo "PARTS_OK $N gaussians, $K parts"
