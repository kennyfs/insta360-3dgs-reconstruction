#!/usr/bin/env bash
# sog_parts.sh for an already finished run, then push its sog/ folder to the workstation. Env: NAME. Log /content/sog_NAME.log
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
{ bash /content/code/colab/sog_parts.sh && rsync -a /content/r_${NAME:?}/sog/ $WS_SSH:train/out_$NAME/sog/ && echo pushed_ws; } > /content/sog_$NAME.log 2>&1
echo SOG_JOB_DONE >> /content/sog_$NAME.log
