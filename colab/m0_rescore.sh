#!/usr/bin/env bash
# Re-score M0 person detections with ViT-L-14 + v2 prompts on the GPU; push inst_rescored.tar back to the workstation. Log: /content/rescore.log
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
WS=${WS_SSH:?WS_SSH missing (vm.env)}
{
  cd /content/m0 && rsync -a $WS:m0/inst.tar . && rm -rf inst && tar xf inst.tar && echo "inst: $(find inst -name '*.json' | wc -l)"
  python -c "import open_clip" 2>/dev/null || pip install -q open_clip_torch 2>&1 | tail -1
  cd /content/code && python scripts/rescore_people.py /content/m0
  cd /content/m0 && tar cf inst_rescored.tar inst && rsync -a inst_rescored.tar $WS:m0/ && echo pushed_the workstation
} > /content/rescore.log 2>&1
echo RESCORE_JOB_DONE >> /content/rescore.log
