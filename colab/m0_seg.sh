#!/usr/bin/env bash
# Per-segment / pair training with the official gsplat trainer, to localise pose inconsistency in M0.
# usage: SETS="088_ 086_ 087_,088_ 086_,087_" STEPS=7000 bash m0_seg.sh   -> /content/m0_seg.log
D=${DATA:-/content/m0}; STEPS=${STEPS:-7000}; SETS=${SETS:-"088_ 086_ 087_,088_ 086_,087_"}
LOG=/content/m0_seg.log; echo "start $(date)" >> $LOG
for only in $SETS; do
  tag=$(echo "$only" | tr -d '_' | tr ',' '+'); t0=$(date +%s)
  (cd /content/code/colab/ref && TOYO_ONLY=$only python simple_trainer.py mcmc --data_dir $D --data_factor 2 \
     --result_dir /content/s_$tag --disable_viewer --disable_video --max_steps $STEPS --eval_steps $STEPS \
     --save_steps $STEPS --antialiased --strategy.cap-max 1500000) > /content/s_$tag.out 2>&1
  echo "== $tag rc=$? $(( $(date +%s) - t0 ))s $(cat /content/s_$tag/stats/val_step$((STEPS-1)).json 2>/dev/null) train: $(cat /content/s_$tag/stats/train_step$((STEPS-1))_rank0.json 2>/dev/null | head -c 200)" >> $LOG
done
echo SEG_DONE >> $LOG
