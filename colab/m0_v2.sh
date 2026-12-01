#!/usr/bin/env bash
# Train all of M0 on an alternative export (/content/m0v2: new scene.json/points.npy, images+masks symlinked).
D=/content/m0v2; STEPS=${STEPS:-7000}; TAG=${TAG:-v2}
mkdir -p $D; ln -sfn /content/m0/images $D/images; ln -sfn /content/m0/masks_train $D/masks_train
python /content/code/colab/train_gs.py $D /content/x_$TAG --steps $STEPS --down 2 --cap 1500000 --log_every 250 \
  --diag_every $STEPS --ckpt_every 100000 "$@" > /content/x_$TAG.out 2>&1
echo "V2_DONE rc=$?" >> /content/x_$TAG.out
