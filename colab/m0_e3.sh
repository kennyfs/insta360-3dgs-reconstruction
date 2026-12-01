#!/usr/bin/env bash
# E3: own trainer, all of M0 (m0v2), MCMC + 0.4 m scale clamp, 7000 steps. Log: /content/x_e3.out
D=/content/m0v2
python /content/code/colab/train_gs.py $D /content/x_e3 --steps ${STEPS:-7000} --down 2 --cap 1500000 --log_every 500 \
  --diag_every 7000 --ckpt_every 100000 --strategy mcmc --max_scale_m 0.4 > /content/x_e3.out 2>&1
echo "E3_DONE rc=$?" >> /content/x_e3.out
