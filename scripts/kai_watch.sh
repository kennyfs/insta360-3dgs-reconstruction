#!/usr/bin/env bash
# Watch a kai_chain run on Colab: every IV s (default 300) one short exec that reads the real job status
# (chain milestones, last Spirula step, newest mid-check, GPU). The read also keeps a running job's session active;
# it stops when the chain prints CHAIN_DONE, so an idle session is never kept alive.
# Usage: COLAB_ACCOUNT=... kai_watch.sh SESSION RUN [IV] [EVERY_N_PRINT]
. "$(dirname "$0")/../env.sh"; : "${COLAB_ACCOUNT:?set COLAB_ACCOUNT}"; export COLAB_ACCOUNT; S=$1; RUN=$2; IV=${3:-300}; PN=${4:-2}; n=0; fails=0; last_e=""
q=$(mktemp); cat > $q <<PY
import subprocess
print(subprocess.run(r'''grep -aE "TRAIN_RC|BUILD_FAILED|CHAIN_DONE|PUSHED|Traceback|^\[[a-z]" /content/kai_chain_$RUN.log 2>/dev/null | tail -3 | tr "\n" " "; echo;
L=\$(ls -t /content/kd/logs/train_*.log 2>/dev/null | head -1); [ -n "\$L" ] && tail -c 4000 "\$L" | tr "\r" "\n" | grep -a step | tail -1 | cut -c26-200;
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader''', shell=True, capture_output=True, text=True, executable="/bin/bash").stdout)
PY
while true; do
  d=$(timeout 90 scripts/colabw exec -s $S --timeout 60 < $q 2>/dev/null | grep -v '^\[colab\]' | tr '\n' ' ')
  if [ -z "${d// }" ]; then
    fails=$((fails+1))
    if [ $fails -ge 2 ]; then
      scripts/colabw sessions 2>&1 | grep -q "\[$S\]" || { echo "$(date +%H:%M) SESSION GONE: $S"; exit 1; }
      echo "$(date +%H:%M) exec failed ${fails}x (session still listed)"
    fi
    sleep 60; continue
  fi
  fails=0; n=$((n+1))
  e=$(echo "$d" | grep -oE '(TRAIN_RC|BUILD_FAILED|CHAIN_DONE|PUSHED|Traceback|\[[a-z]+ [0-9]+s\])[^ ]*' | tr '\n' ' ')
  [ "$e" != "$last_e" ] && { echo "$(date +%H:%M) $d"; last_e="$e"; } || { [ $((n % PN)) = 1 ] && echo "$(date +%H:%M) $d"; }
  M=$(ls -t $XFER/kai/midcheck_${RUN}_*.json 2>/dev/null | head -1)
  [ -n "$M" ] && [ "$M" != "$last_m" ] && { echo "$(date +%H:%M) MIDCHECK $(basename $M): $(head -c 400 $M)"; last_m=$M; }
  echo "$d" | grep -q 'CHAIN_DONE\|BUILD_FAILED' && exit 0
  sleep $IV
done
