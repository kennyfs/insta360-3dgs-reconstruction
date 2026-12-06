#!/usr/bin/env bash
# On Colab (L4): bench + train M0 splat, export, eval, fly-through; push results to the workstation (rrsync) and Drive.
# Env: STEPS (30000) CAP (1500000) DOWN (2) TAG (m0_v1)
set -uo pipefail
exec > >(tee -a /content/m0_train.log) 2>&1
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes"
WS=${WS_SSH:?WS_SSH missing (vm.env)}
STEPS=${STEPS:-30000}; CAP=${CAP:-1500000}; DOWN=${DOWN:-2}; TAG=${TAG:-m0_v1}
D=/content/m0; O=/content/out_$TAG
bash /content/code/colab/setup_vm.sh
python -c "import gsplat" || { echo "gsplat missing"; exit 1; }
if [ ! -d $D/images ]; then s=$(date +%s); mkdir -p $D
  rclone copy ${GD:-gd:}work/m0/m0_images.tar /content/ -q --drive-chunk-size 128M 2>&1 | grep -v client_id; tar xf /content/m0_images.tar -C $D && rm /content/m0_images.tar
  echo "[pull images $(( $(date +%s)-s ))s]"; fi
rsync -a $WS:m0/scene/ $D/ && ls -la $D/scene.json $D/points.npy
[ -f $D/masks_train.tar ] && (cd $D && rm -rf masks_train && tar xf masks_train.tar && rm masks_train.tar && echo "masks_train: $(find masks_train -name '*.png' | wc -l)")
pip list 2>/dev/null | grep -qi torchmetrics || pip install -q torchmetrics 2>&1 | tail -1
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
if [ "${BENCH:-1}" = 1 ]; then
  python /content/code/colab/train_gs.py $D /content/bench_$TAG --bench 300 --cap $CAP --down $DOWN --log_every 100 2>&1 | grep -E "step|BENCH|Error|error"
fi
s=$(date +%s)
python /content/code/colab/train_gs.py $D $O --steps $STEPS --cap $CAP --down $DOWN --resume
echo "[train $(( $(date +%s)-s ))s]"
python /content/code/colab/render_path.py $D $O/ckpt.pt $O/flythrough.mp4 --frames_dir $O/stills
python /content/code/colab/render_path.py $D $O/ckpt.pt $O/flythrough_offpath.mp4 --offset_m 0.5 --yaw_deg 25 --sub 6
ls -la $O
rsync -a --exclude ckpt.pt $O/ $WS:m0/out_$TAG/ && echo "pushed to the workstation"
rclone copy $O ${GD:-gd:}work/m0/out_$TAG --transfers 4 -q 2>&1 | grep -v client_id; echo "pushed to Drive"
echo M0_TRAIN_DONE
