#!/usr/bin/env bash
# Colab: set up the VM (gsplat ext) and pull the view tars into /content/kd, so kai_chain.sh can start training at once.
# Log: /content/kai_prep.log
set -uo pipefail
WS=${WS_SSH:?WS_SSH missing (vm.env)}; D=/content/kd
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
{
  t0=$(date +%s)
  bash /content/kai_code/colab/setup_vm.sh
  mkdir -p $D
  for g in L0 L1; do
    [ -d $D/images/${g}C ] && continue
    rclone copy gk:work/kai/views_$g.tar /content/ -q --multi-thread-streams 8 2>&1 | grep -v client_id
    [ -s /content/views_$g.tar ] || { echo "views_$g not on Drive, rsync from the workstation"; rsync -a $WS:kai/views_$g.tar /content/; }
    tar xf /content/views_$g.tar -C $D && rm /content/views_$g.tar
  done
  echo "images $(find $D/images -name '*.jpg' | wc -l) [prep $(( $(date +%s) - t0 ))s]"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
} > /content/kai_prep.log 2>&1
echo PREP_DONE >> /content/kai_prep.log
