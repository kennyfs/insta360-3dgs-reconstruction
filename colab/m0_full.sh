#!/usr/bin/env bash
# Full M0 training: official gsplat simple_trainer (MCMC + metric scale clamp). Training coords = scene coords
# translated + uniformly scaled (TOYO_NORM=scale; transform saved to toyo_transform.json for un-normalizing the PLY).
# Do NOT train in metric coords: gsplat's MCMC position noise ~ covariance x lr is not scale-invariant (fog). Pushes results to the workstation and Drive. Log: /content/m0_full.log
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
D=${DATA:-/content/m0v2}; O=${OUT:-/content/r_full}; STEPS=${STEPS:-40000}; CAP=${CAP:-2000000}; WS=${WS_SSH:?WS_SSH missing (vm.env)}
LOG=${LOG:-/content/m0_full.log}; TAG=${TAG:-full}
{
  cd /content/code/colab/ref && TOYO_NORM=scale TOYO_XFORM_OUT=$O/toyo_transform.json TOYO_MAX_SCALE_M=${MAXS:-0.4} python simple_trainer.py mcmc --data_dir $D --data_factor 2 \
    --result_dir $O --disable_viewer --disable_video --max_steps $STEPS --eval_steps 7000 20000 $STEPS \
    --save_steps 20000 $STEPS --save_ply --ply_steps $STEPS --antialiased \
    --strategy.cap-max $CAP --visible_adam ${EXTRA:-}
  echo "TRAIN_RC=$?"
  ls -la $O/ply $O/stats
  rsync -a --exclude ckpts $O/ $WS:m0/out_$TAG/ && echo pushed_ws
  rclone copy $O ${GD:-gd:}work/m0/out_$TAG --exclude "ckpts/**" --exclude "renders/**" --transfers 4 -q 2>&1 | grep -v client_id; echo pushed_drive
} > $LOG 2>&1
echo FULL_DONE >> $LOG
