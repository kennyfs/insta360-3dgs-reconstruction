#!/usr/bin/env bash
# After colab/m2_tune.py: SOG v2 viewer parts of the tuned merge, and its results, to the workstation.
# Env: RUN (tune output dir name under /content/m2, e.g. tune4), NAME (viewer source name, e.g. toyo_m4),
#      PLYF (PLY file in that dir, default scene.ply).
# Log: /content/m2_finish_NAME.log; workstation: train/out_NAME/{sog/, tune_eval.json}.
set -a; . /content/code/vm.env; set +a
RUN=${RUN:?}; NAME=${NAME:?}; D=/content/m2/$RUN; PLYF=${PLYF:-scene.ply}
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
{ [ -f $D/$PLYF ] || { echo "no $D/$PLYF"; exit 1; }
  NAME=$NAME PLY_LOCAL=$D/$PLYF bash /content/code/colab/sog_ply.sh; tail -3 /content/sogply_$NAME.log
  rsync -a $D/tune_eval.json $WS_SSH:train/out_$NAME/ && echo pushed_eval
  echo M2_FINISH_DONE
} > /content/m2_finish_$NAME.log 2>&1
