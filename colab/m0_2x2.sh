#!/usr/bin/env bash
# 2x2: {my trainer, official gsplat simple_trainer} x {087 only, all M0}; 7000 steps each; holdout eval.
set -uo pipefail
exec > /content/m0_2x2.log 2>&1
D=/content/m0; STEPS=${STEPS:-7000}
pip list 2>/dev/null | grep -qi "^tyro " || pip install -q tyro 2>&1 | tail -1
pip list 2>/dev/null | grep -qi torchmetrics || pip install -q torchmetrics 2>&1 | tail -1
mine(){ tag=$1; shift; s=$(date +%s); rm -rf /content/x_$tag
  python /content/code/colab/train_gs.py $D /content/x_$tag --steps $STEPS --down 2 --cap 1500000 --log_every 500 --diag_every $STEPS --ckpt_every 100000 "$@" > /content/x_$tag.out 2>&1
  echo "== mine $tag rc=$? $(( $(date +%s)-s ))s"; grep -E "EVAL|Error|Traceback" /content/x_$tag.out | tail -3; }
ref(){ tag=$1; only=$2; s=$(date +%s); rm -rf /content/r_$tag
  (cd /content/code/colab/ref && TOYO_ONLY=$only python simple_trainer.py mcmc --data_dir $D --data_factor 2 --result_dir /content/r_$tag \
     --disable_viewer --disable_video --max_steps $STEPS --eval_steps $STEPS --save_steps $STEPS --antialiased --strategy.cap-max 1500000) > /content/r_$tag.out 2>&1
  echo "== ref $tag rc=$? $(( $(date +%s)-s ))s"; grep -E "PSNR|Error|Traceback" /content/r_$tag.out | tail -3; cat /content/r_$tag/stats/val_step*.json 2>/dev/null; echo; }
ref 087 087_
mine 087 --only 087_
ref all ""
mine all
echo X2_DONE
