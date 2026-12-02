#!/usr/bin/env bash
# Push a small status file to the workstation every INTERVAL s (default 120), so monitoring needs no live exec connection.
# Usage on the VM: nohup bash kai_status.sh RUN [INTERVAL] &   -> $WS:kai/status_RUN.txt (and spirula_help.txt once)
set -a; . /content/kai_code/vm.env; set +a
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
RUN=$1; IV=${2:-120}; F=/content/kai_status_$RUN.txt
B=/content/spirula/src/build_vulkan/spirula
[ -x $B ] && [ ! -f /content/kai_spirula_help.txt ] && $B train 3dgs --help --lang en > /content/kai_spirula_help.txt 2>&1 && rsync -a /content/kai_spirula_help.txt $WS_SSH:kai/spirula_help.txt
while true; do
  { date -u +%FT%TZ
    grep -aE "TRAIN_RC|BUILD_FAILED|CHAIN_DONE|PUSHED|Traceback|^\[[a-z]" /content/kai_chain_$RUN.log 2>/dev/null | tail -4
    L=$(ls -t /content/kd/logs/train_*.log 2>/dev/null | head -1)
    [ -n "$L" ] && tail -c 4000 "$L" | tr '\r' '\n' | grep -a step | tail -2
    ls -la /content/kd/outputs/run 2>/dev/null | tail -n +4
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
    free -g | sed -n 2p
  } > $F 2>&1
  for i in 1 2 3; do rsync -a $F $WS_SSH:kai/status_$RUN.txt && break; sleep 15; done
  grep -q CHAIN_DONE /content/kai_chain_$RUN.log 2>/dev/null && break
  sleep $IV
done
