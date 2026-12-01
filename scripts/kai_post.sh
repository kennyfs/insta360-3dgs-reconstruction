#!/usr/bin/env bash
# Workstation post-processing of a training run: pruned PLY (training coords) -> scene coords -> drop the excluded
# room -> SPZ -> viewer metadata -> $T/site. Usage: kai_post.sh RUN [THR] [ROOM_JSON]
#   inputs: $XFER/kai/out_$RUN/{prune/pruned_<THR>.ply, toyo_transform.json}, $T/train_$RUN/scene.json
#   output: $T/site/scenes/kaigake_$RUN.spz (or kaigake_${RUN}_<i>.spz parts; PARTS=K forces K), $T/site/scenes.json
#   SCENE_NAME / META_SCENE override the display name and the scene.json used for the path waypoints.
set -euo pipefail
cd "$(dirname "$0")/.." && . ./env.sh
RUN=$1; THR=${2:-2.0}; ROOM=${3:-$T/room/room.json}
O=$XFER/kai/out_$RUN; W=$T/post_$RUN; mkdir -p "$W" "$T/site/scenes"
python scripts/ply_unnormalize.py "$O/prune/pruned_$THR.ply" "$O/toyo_transform.json" "$W/scene.ply"
if [ -f "$ROOM" ]; then
  python scripts/room_exclude.py ply "$W/scene.ply" "$ROOM" "$W/scene_x.ply" && mv "$W/scene_x.ply" "$W/scene.ply"
fi
# Split into parts of at most ~1.0M Gaussians (about 20 MB as SPZ at SH degree 3; Cloudflare Pages allows 25 MB per file).
N=$(grep -a -m1 '^element vertex' "$W/scene.ply" | awk '{print $3}'); K=${PARTS:-$(( (N + 999999) / 1000000 ))}
rm -f "$T/site/scenes/kaigake_${RUN}".spz "$T/site/scenes/kaigake_${RUN}"_[0-9]*.spz "$W"/part_*.ply
if [ "$K" -le 1 ]; then
  (cd "$T/tools/spz" && node ply2spz.mjs "$W/scene.ply" "$T/site/scenes/kaigake_$RUN.spz")
else
  python scripts/ply_split.py "$W/scene.ply" "$K" "$W/part"
  for i in $(seq 0 $((K - 1))); do (cd "$T/tools/spz" && node ply2spz.mjs "$W/part_$i.ply" "$T/site/scenes/kaigake_${RUN}_$i.spz"); done
  rm -f "$W"/part_*.ply
fi
python scripts/make_viewer_meta.py "${META_SCENE:-$T/train_$RUN/scene.json}" "$W/meta.json" --id "kaigake_$RUN" \
  --name "${SCENE_NAME:-しゃくなげ學校（旧鎌掛小学校）$RUN}" --url "scenes/kaigake_$RUN.spz" --view L0D --up 0,0,1 --every "${META_EVERY:-8}"
python3 - "$W/meta.json" "$T/site/scenes.json" <<'PY'
import json, os, sys
m = json.load(open(sys.argv[1])); p = sys.argv[2]
import glob
sd = os.path.join(os.path.dirname(p), "scenes")
parts = sorted(glob.glob(os.path.join(sd, m["id"] + "_[0-9]*.spz")), key=lambda f: int(f[:-4].rsplit("_", 1)[1]))
if parts:  # several SPZ parts of one model: "urls" replaces "url"
    m.pop("url", None); m["urls"] = ["scenes/" + os.path.basename(f) for f in parts]
m["bytes"] = sum(os.path.getsize(f) for f in parts) if parts else os.path.getsize(os.path.join(sd, m["id"] + ".spz"))
cur = json.load(open(p)) if os.path.exists(p) else []
cur = [c for c in cur if c.get("id") != m.get("id")] + [m]
json.dump(cur, open(p, "w"), ensure_ascii=False)
print("scenes:", [c.get("id") for c in cur])
PY
ls -la "$T/site/scenes/"
