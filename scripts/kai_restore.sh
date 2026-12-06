#!/usr/bin/env bash
# Rebuild the Kaigake workspace $T after the workstation's /tmp was cleared. Everything comes from Drive (gk:) or the
# network; nothing here needs the old $T. See docs/HANDOFF.md, "Kaigake: what lives where".
# Usage: scripts/kai_restore.sh STAGE...   (run on a workstation; heavy steps cap threads)
#   tools   rclone binary, uv venv from scripts/requirements_ws.txt, wrangler + splat tools (npm), models
#   state   kai_state.tar.zst: detections (inst), train_v2, localization, frame selections, room/staff masks, site files
#   sfm     sfm_final.tar.zst: final SfM model (sfm/rereg2/sparse) + database (sfm/database_noalias.db), 13 GB unpacked
#   views   views_L0.tar + views_L1.tar -> $T/views, kai_views_add_all.tar -> $T/views_add (16 GB)
#   train   train_v4 (the s4 training input) -> $T/train_v4
#   out     out_s4 results without the big PLYs/checkpoint -> $XFER/kai/out_s4 (what kai_post.sh reads)
#   raw     the two .insv files and photos.tar -> $T/raw (raw inputs on Drive are read-only)
#   site    rebuild $T/deploy (public s4 site) from the repo viewer, the state bundle and out_s4/sog
# Order for a full restore: tools state sfm views train out site
set -euo pipefail
cd "$(dirname "$0")/.." && . ./env.sh
: "${T:?}" "${XFER:?}"
mkdir -p "$ENVD/tools" "$T/logs"
K=gk:work/kai
get() { rclone copyto "$1" "$2" --multi-thread-streams 8 -q 2>&1 | grep -v client_id || true; [ -s "$2" ] || { echo "missing on Drive: $1"; exit 1; }; }
for s in "$@"; do
  echo "== $s"
  case $s in
  tools)
    if [ ! -x "$ENVD/tools/rclone" ] && ! command -v rclone >/dev/null; then
      curl -sSfLo "$T/rclone.zip" https://downloads.rclone.org/rclone-current-linux-amd64.zip
      (cd "$T" && unzip -qo rclone.zip && cp rclone-*-linux-amd64/rclone tools/ && rm -rf rclone.zip rclone-*-linux-amd64)
    fi
    [ -x "$ENVD/venv/bin/python" ] || uv venv -q --python 3.12 "$ENVD/venv"
    uv pip install -q --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
      -r scripts/requirements_ws.txt
    for p in wrangler@4 spz; do d=$ENVD/tools/${p%@*}; [ -d "$d/node_modules" ] && continue; mkdir -p "$d"
      if [ "$p" = spz ]; then (cd "$d" && npm init -y >/dev/null && npm pkg set type=module && npm i -s @sparkjsdev/spark@2.4.0 three@0.180.0 && cp "$REPO/viewer/tools/ply2spz.mjs" .)
      else (cd "$d" && npm init -y >/dev/null && npm i -s "$p"); fi; done
    mkdir -p "$ENVD/models"
    [ -s "$ENVD/models/vocab_tree_faiss_flickr100K_words256K.bin" ] || curl -sSfLo "$ENVD/models/vocab_tree_faiss_flickr100K_words256K.bin" \
      https://github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_faiss_flickr100K_words256K.bin
    # YOLO (yolo11l-seg.pt) and CLIP weights download on first use (person_masks2.py); they are only needed for new detections
    ;;
  state) get $K/state/kai_state.tar.zst "$T/kai_state.tar.zst"; zstd -dc "$T/kai_state.tar.zst" | tar -C "$T" -x; rm "$T/kai_state.tar.zst" ;;
  sfm)   get $K/state/sfm_final.tar.zst "$T/sfm_final.tar.zst"; zstd -T8 -dc "$T/sfm_final.tar.zst" | tar -C "$T" -x; rm "$T/sfm_final.tar.zst" ;;
  views)
    mkdir -p "$T/views" "$T/views_add"
    for g in L0 L1; do get $K/views_$g.tar "$T/views_$g.tar"; tar -C "$T/views" -xf "$T/views_$g.tar"; rm "$T/views_$g.tar"; done
    get $K/kai_views_add_all.tar "$T/views_add.tar"; tar -C "$T/views_add" -xf "$T/views_add.tar"; rm "$T/views_add.tar" ;;
  train) mkdir -p "$T/train_v4"; rclone copy $K/train_v4 "$T/train_v4" -q 2>&1 | grep -v client_id || true ;;
  out)   mkdir -p "$XFER/kai/out_s4"
         rclone copy $K/out_s4 "$XFER/kai/out_s4" --exclude "/sp_run/**" --exclude "/spirula.ply" --exclude "/prune/*.ply" \
           --transfers 8 -q 2>&1 | grep -v client_id || true ;;
  raw)   mkdir -p "$T/raw/insta_videos"
         rclone copy gk:insta_videos "$T/raw/insta_videos" --include "*_371.insv" -q 2>&1 | grep -v client_id || true
         get gk:photos.tar "$T/raw/photos.tar" ;;
  site)  # the public site: repo viewer + lib/ and scenes.json from the state bundle + the SOG parts of s4
         mkdir -p "$T/deploy/scenes"; cp viewer/index.html viewer/*.js "$T/deploy/"
         [ -d "$T/deploy/lib" ] || { echo "run the state stage first (deploy/lib)"; exit 1; }
         cp "$XFER"/kai/out_s4/sog/kaigake_s4_*.sog "$T/deploy/scenes/"
         ls "$T/deploy" "$T/deploy/scenes" ;;
  *) echo "unknown stage $s"; exit 2 ;;
  esac
done
