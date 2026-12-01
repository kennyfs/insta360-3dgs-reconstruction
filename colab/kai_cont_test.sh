#!/usr/bin/env bash
# Colab: short test of continued training (TOYO_INIT_CKPT + air clearing) on the data already in /content/kd.
# Log: /content/kai_cont_test.log
set -uo pipefail
WS=${WS_SSH:?}; export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
{
  mkdir -p /content/kai_test && rsync -a $WS:kai/train_v2/old_cams.npz /content/kai_test/
  cd /content/kai_code/colab/ref && TOYO_NORM=scale TOYO_MAX_SCALE_M=0.4 TOYO_ONLY=${TOYO_ONLY:-371_0088,371_0089} \
    TOYO_INIT_CKPT=/content/kr_v1/ckpts/ckpt_79999_rank0.pt TOYO_XFORM_IN=/content/kr_v1/toyo_transform.json \
    TOYO_OLD_CAMS=/content/kai_test/old_cams.npz TOYO_DROP_BEFORE=3151 TOYO_AIR_R_M=0.3 TOYO_AIR_EVERY=50 \
    python simple_trainer.py mcmc --data_dir /content/kd --data_factor 2 --result_dir /content/kai_test/out --disable_viewer \
    --disable_video --max_steps 300 --eval_steps 300 --save_steps 300 --antialiased --strategy.cap-max 4000000 --visible_adam
  echo "RC=$?"
} > /content/kai_cont_test.log 2>&1
echo TEST_DONE >> /content/kai_cont_test.log
