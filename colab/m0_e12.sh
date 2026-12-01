#!/usr/bin/env bash
# E1: default strategy, E2: MCMC + max_scale clamp; both on 086+087 (m0v2 export). Log: /content/m0_e12.log
D=/content/m0v2; STEPS=${STEPS:-7000}; LOG=/content/m0_e12.log
run(){ tag=$1; shift; t0=$(date +%s)
  python /content/code/colab/train_gs.py $D /content/x_$tag --steps $STEPS --down 2 --cap 1500000 --log_every 500 \
    --diag_every $STEPS --ckpt_every 100000 --only 086_,087_ "$@" > /content/x_$tag.out 2>&1
  echo "== $tag rc=$? $(( $(date +%s) - t0 ))s $(grep EVAL /content/x_$tag.out)" >> $LOG; }
run e1 --strategy default
run e2 --strategy mcmc --max_scale 0.05
echo E12_DONE >> $LOG
