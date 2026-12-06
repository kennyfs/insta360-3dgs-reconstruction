#!/usr/bin/env bash
# M1 part: train (official simple_trainer, MCMC, visible_adam, scale clamp, air clearing) -> person vote + floater prune
# -> clean checkpoint -> fly-through -> push to the workstation (xfer m1/out_NAME). Log: /content/m1_NAME.log
# Env: FACTOR (image downscale for training, default 2), NAME (scene_NAME on the workstation), DROOT (image root on the VM, default /content/m1), MASK_SITE (xfer folder of the mask tars), STEPS, CAP, AIR_R (m, 0 = off), AIR_DOWN (m), FRAC (vote share), EXTRA.
# Early abort: after the 3k eval, PSNR below MIN_PSNR3K stops the run (writes EARLY_ABORT) so a broken scene costs minutes.
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
WS=${WS_SSH:?WS_SSH missing (vm.env)}; NAME=${NAME:?}; STEPS=${STEPS:-30000}; CAP=${CAP:-1500000}; FRAC=${FRAC:-0.5}
D=/content/m1s_$NAME; O=/content/r_m1_$NAME; LOG=/content/m1_$NAME.log
{
  bash /content/code/colab/setup_vm.sh
  R=${DROOT:-/content/m1}; MS=${MASK_SITE:-m1}  # image root on the VM; xfer folder with masks_train.tar / masks_vote.tar
  mkdir -p $R $D
  [ -d /content/m1/images ] || [ "$R" != /content/m1 ] || { rclone copy ${GD:-gd:}work/m1/m1_images.tar /content/ --drive-chunk-size 128M -q 2>&1 | grep -v client_id; tar xf /content/m1_images.tar -C /content/m1 && rm /content/m1_images.tar; }
  [ -d $R/images ] || [ "$R" = /content/m1 ] || { rsync -a $WS:$MS/${MS}_images.tar /content/ && tar xf /content/${MS}_images.tar -C $R && rm /content/${MS}_images.tar; }
  for m in masks_train masks_vote; do [ -d $R/$m ] || { rsync -a $WS:$MS/$m.tar /content/ && tar xf /content/$m.tar -C $R && rm /content/$m.tar; }; done
  cd $D && ln -sfn $R/images images && ln -sfn $R/masks_train masks_train && ln -sfn $R/masks_vote masks_vote \
    && rsync -a $WS:m1/scene_$NAME/scene.json $WS:m1/scene_$NAME/points.npy . && echo "scene $NAME: $(python -c "import json;print(len(json.load(open('scene.json'))['frames']))") views"
  cd /content/code/colab/ref && TOYO_NORM=scale TOYO_XFORM_OUT=$O/toyo_transform.json TOYO_MAX_SCALE_M=${MAXS:-0.4} \
    TOYO_AIR_R_M=${AIR_R:-0.3} TOYO_AIR_DOWN_M=${AIR_DOWN:-0.9} python simple_trainer.py mcmc --data_dir $D --data_factor ${FACTOR:-2} \
    --result_dir $O --disable_viewer --disable_video --max_steps $STEPS --eval_steps 3000 10000 $STEPS \
    --save_steps $STEPS --save_ply --ply_steps ${PLY_STEPS:-$STEPS} --antialiased --strategy.cap-max $CAP --visible_adam ${EXTRA:-} &
  TP=$!
  while kill -0 $TP 2>/dev/null; do
    f=$O/stats/val_step2999.json
    if [ -f $f ] && [ ! -f $O/.checked3k ]; then
      touch $O/.checked3k; p=$(python -c "import json;print(json.load(open('$f'))['psnr'])"); echo "CHECK3K psnr=$p"
      if python -c "import sys; sys.exit(0 if $p < ${MIN_PSNR3K:-15} else 1)"; then echo EARLY_ABORT; touch $O/.aborted; kill $TP; fi
    fi
    sleep 30
  done
  wait $TP; echo "TRAIN_RC=$?"
  ls $O/stats; CK0=$(ls -t $O/ckpts/ckpt_*_rank0.pt 2>/dev/null | head -1)
  if [ -n "$CK0" ] && [ ! -f $O/.aborted ]; then
    cd /content/code/colab && python person_vote.py $D $CK0 $O/vote --rule count --frac 0.4,0.5,0.6 || echo VOTE_FAILED
    python - "$CK0" "$O/toyo_transform.json" "$O/vote/keep_$FRAC.pt" "$O/ckpt_scene_clean.pt" <<'PY'
import json, sys, numpy as np, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False); T = np.array(json.load(open(sys.argv[2]))["transform"])
s = float(np.cbrt(np.linalg.det(T[:3, :3]))); c = (-T[:3, 3] / s).tolist()
keep = torch.load(sys.argv[3])
torch.save({"step": ck["step"], "splats": {k: v[keep] for k, v in ck["splats"].items()}, "norm": {"c": c, "s": s}}, sys.argv[4])
print("clean ckpt kept", int(keep.sum()), "of", len(keep))
PY
    python render_path.py $D $O/ckpt_scene_clean.pt $O/flythrough.mp4 --frames_dir $O/stills
  fi
  rsync -a --exclude ckpts --exclude 'ckpt_scene*.pt' $O/ $WS:m1/out_$NAME/ && echo pushed_ws
  rclone copy $O/ckpts ${GD:-gd:}work/m1/out_$NAME/ckpts -q 2>&1 | grep -v client_id; echo pushed_drive_ckpt
} > $LOG 2>&1
echo M1_CHAIN_DONE >> $LOG
