#!/usr/bin/env bash
# Pause a running spirula_chain.sh run right after its next checkpoint, keeping it resumable (relaunch the chain with
# the same NAME: it restores outputs/run and passes --resume). Env: NAME. Log /content/pause_$NAME.log
NAME=${NAME:?}; D=/content/s_$NAME; L=$(ls -t $D/logs/*.log | head -1)
# periodic saves are not logged ("Checkpoint saved" only at the end): watch run.tar's mtime instead
R=$D/outputs/run/run.tar
{ m0=$(stat -c %Y $R 2>/dev/null || echo 0); echo "$(date +%T) waiting for a newer $R"
  until [ "$(stat -c %Y $R 2>/dev/null || echo 0)" -gt "$m0" ]; do sleep 10; done
  s0=-1; until [ "$(stat -c %s $R)" = "$s0" ]; do s0=$(stat -c %s $R); sleep 10; done   # write finished
  grep -a "step" $L | tr '\r' '\n' | grep -a step | tail -1 | cut -c1-120
  for p in $(pgrep -f -- "--data $D --data-format"); do kill $p && echo "stopped spirula $p"; done
  for p in $(pgrep -f "spirula_chain.sh|sync_run.sh"); do
    tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "NAME=$NAME" && kill $p && echo "stopped $p ($(tr '\0' ' ' < /proc/$p/cmdline | cut -c1-60))"; done
  sleep 3; rclone sync $D/outputs/run ${GD:-gd:}work/train/out_$NAME/sp_run --exclude "*.tmp" -q 2>&1 | grep -v client_id
  echo "$(date +%T) PAUSED; Drive sp_run: $(rclone lsf ${GD:-gd:}work/train/out_$NAME/sp_run 2>/dev/null | tr '\n' ' ')"; } > /content/pause_$NAME.log 2>&1
