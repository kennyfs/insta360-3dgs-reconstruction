#!/usr/bin/env bash
# KataGo distributed-training contributions (https://katagotraining.org/) as a filler on an otherwise idle Colab GPU.
# Runs ON THE VM. Usage: bash katago_fill.sh start|stop|status
# - start: installs KataGo (static binary) + CUDA 12 / cuDNN 9 libs into /content/katago (once per VM), writes
#   contribute.cfg from /content/katago_cred (line 1 username, line 2 password), starts `katago contribute` in background.
# - stop: SIGTERM, then SIGKILL after 30 s (unfinished games are simply lost). scripts/colab_launch.sh's launch.sh calls
#   stop before every job and start after it when /content/katago_enabled exists.
# Driven from the workstation by scripts/colab_katago.sh. Log: /content/katago/katago.log
set -uo pipefail
K=/content/katago; PID=$K/katago.pid; VER=v1.18.2; ZIP=katago-$VER-cuda12.8-cudnn9.8.0-linux-x64.zip
running() { [ -f $PID ] && kill -0 "$(cat $PID)" 2>/dev/null; }
case "${1:-status}" in
start)
  running && { echo "katago already running ($(cat $PID))"; exit 0; }
  [ -s /content/katago_cred ] || { echo "katago: /content/katago_cred missing"; exit 1; }
  mkdir -p $K && cd $K || exit 1
  [ -x $K/katago ] || { curl -fsSL -o kg.zip "https://github.com/lightvector/KataGo/releases/download/$VER/$ZIP" && unzip -oq kg.zip && rm kg.zip; }
  [ -d $K/libs/nvidia ] || pip install -q --target $K/libs nvidia-cudnn-cu12 nvidia-cublas-cu12 nvidia-cuda-runtime-cu12 2>&1 | tail -1
  LIBS=$(find $K/libs/nvidia -maxdepth 2 -name lib -type d | tr '\n' ':')
  python3 - "$K" "${KATAGO_GAMES:-16}" <<'PY'
import sys
k, n = sys.argv[1], sys.argv[2]
user, pw = (open("/content/katago_cred").read().splitlines() + ["", ""])[:2]
pw = pw.replace("\\", "\\\\").replace('"', '\\"')
out = []
for line in open(f"{k}/contribute_example.cfg"):
    if line.startswith("username ="): line = f"username = {user.strip()}\n"
    elif line.startswith("password ="): line = f'password = "{pw}"\n'
    elif line.startswith("maxSimultaneousGames ="): line = f"maxSimultaneousGames = {n}\n"
    out.append(line)
open(f"{k}/contribute.cfg", "w").writelines(out)
PY
  chmod 600 $K/contribute.cfg
  LD_LIBRARY_PATH="$LIBS${LD_LIBRARY_PATH:-}" nohup ./katago contribute -config contribute.cfg >> katago.log 2>&1 &
  echo $! > $PID; echo "katago started ($!)"
  ;;
stop)
  if running; then
    p=$(cat $PID); kill "$p"
    for _ in $(seq 30); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
    kill -9 "$p" 2>/dev/null; echo "katago stopped"
  fi
  rm -f $PID
  ;;
status)
  running && echo "katago running ($(cat $PID))" || echo "katago not running"
  tail -n 3 $K/katago.log 2>/dev/null | cut -c1-200
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null
  ;;
esac
