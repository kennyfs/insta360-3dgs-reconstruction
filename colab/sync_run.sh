#!/usr/bin/env bash
# Every 5 min, copy a running Spirula run dir to Drive so a reclaimed VM loses at most one save interval.
# Env: NAME (s_NAME), RUN (default /content/s_$NAME/outputs/run). Stops when /content/sc_$NAME.log says SPIRULA_CHAIN_DONE.
R=${RUN:-/content/s_${NAME:?}/outputs/run}
while ! grep -q SPIRULA_CHAIN_DONE /content/sc_$NAME.log 2>/dev/null; do
  [ -d "$R" ] && rclone sync "$R" "${GD:-gd:}work/train/out_$NAME/sp_run" --exclude "*.tmp" -q 2>&1 | grep -v client_id
  sleep 300
done
