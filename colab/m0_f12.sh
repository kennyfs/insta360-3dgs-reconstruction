#!/usr/bin/env bash
# F1: official MCMC, noise_lr 5e4 (10x lower); F2: official default strategy. Both: all M0 (m0v2), scale-only norm,
# 0.4 m clamp, 7000 steps, run concurrently. Log: /content/m0_f12.log
D=/content/m0v2; STEPS=${STEPS:-7000}; LOG=/content/m0_f12.log
cd /content/code/colab/ref
run(){ tag=$1; shift; t0=$(date +%s)
  TOYO_NORM=scale TOYO_MAX_SCALE_M=0.4 python simple_trainer.py "$@" --data_dir $D --data_factor 2 --result_dir /content/f_$tag \
    --disable_viewer --disable_video --max_steps $STEPS --eval_steps $STEPS --save_steps $STEPS --antialiased > /content/f_$tag.out 2>&1
  echo "== $tag rc=$? $(( $(date +%s) - t0 ))s $(cat /content/f_$tag/stats/val_step$((STEPS-1)).json 2>/dev/null) $(cat /content/f_$tag/stats/train_step$((STEPS-1))_rank0.json 2>/dev/null | head -c 120)" >> $LOG; }
run f1 mcmc --strategy.cap-max 1500000 --strategy.noise-lr 50000 &
run f2 default &
wait
echo F12_DONE >> $LOG
