#!/usr/bin/env bash
# Rank m0d's clean Spirula splats by training-view contribution; holdout PSNR at target counts. Log /content/prune_m0d.log
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
NAME=${NAME:-m0d}; O=/content/r_$NAME/prune
{ cd /content/code/colab && mkdir -p $O && TOYO_NORM=scale python prune_splats.py /content/s_$NAME /content/r_$NAME/ckpt_scene_clean.pt $O \
    --every 3 --thr 0.5,1,2 --no_ply --keep_n ${KEEP_N:-1500000,1200000,1000000,800000,600000}
  rsync -a $O/ $WS_SSH:train/out_$NAME/prune/ && echo pushed_ws; } > /content/prune_$NAME.log 2>&1
echo PRUNE_CHAIN_DONE >> /content/prune_$NAME.log
