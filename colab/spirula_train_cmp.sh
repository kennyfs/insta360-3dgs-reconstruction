#!/usr/bin/env bash
# Spirula Studio trainer vs ours on one scene with the same poses, masks and holdout.
# Env: NAME (xfer spcmp/NAME: transforms.json, holdout.json, points.ply; ours: xfer spcmp/NAME/ours.ply), STEPS, CAP, EXTRA (spirula flags)
# Images: /content/m1/images (m1_images.tar from Drive), masks: masks_train.tar from the workstation.
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
WS=${WS_SSH:?}; D=/content/sp_$NAME; L=/content/spirula_train_$NAME.log
echo '{"file_format_version":"1.0.1","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0","api_version":"1.4.312"}}' > /etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=/usr/lib64-nvidia:$LD_LIBRARY_PATH XDG_RUNTIME_DIR=/tmp
B=/content/spirula/src/build_vulkan/spirula
{
  mkdir -p /content/m1 $D
  [ -d /content/m1/images ] || { rclone copy ${GD:-gd:}work/m1/m1_images.tar /content/ --drive-chunk-size 128M -q 2>&1 | grep -v client_id; tar xf /content/m1_images.tar -C /content/m1 && rm /content/m1_images.tar; }
  [ -d /content/m1/masks_train ] || { rsync -a $WS:m1/masks_train.tar /content/ && tar xf /content/masks_train.tar -C /content/m1 && rm /content/masks_train.tar; }
  rsync -a $WS:spcmp/$NAME/ $D/ && ln -sfn /content/m1/images $D/images && ln -sfn /content/m1/masks_train $D/masks
  ls $D; nvidia-smi --query-gpu=memory.used,memory.total --format=csv
  t=$(date +%s)
  $B train 3dgs --data $D --data-format nerfstudio --output-dir-prefix $D/outputs --output-dir-name run \
     --num-iterations ${STEPS:-45000} --cap-max ${CAP:-2500000} --mask-mode ignore --scene-center none $EXTRA --lang en 2>&1 | tr '\r' '\n' | grep -vE "^\s*$" | awk 'NR%200==1 || /rror|nan|NaN|psnr|PSNR|saved|Saved|xport|done|Done|ailed/'
  echo "train rc=${PIPESTATUS[0]} $(( $(date +%s)-t ))s"
  find $D/outputs -maxdepth 3 | head -30
  PLY=$(find $D/outputs -name "*.ply" -size +10M | sort | tail -1); echo PLY=$PLY
  cat $(find $D/outputs -name "scene_transform.json" | head -1) 2>/dev/null
  cd /content/code && python colab/eval_ply.py $PLY $D/holdout.json $D $D/eval_spirula.json --save_dir $D/cmp_spirula
  for o in ours ours_raw; do [ -f $D/$o.ply ] && python colab/eval_ply.py $D/$o.ply $D/holdout.json $D $D/eval_$o.json --save_dir $D/cmp_$o; done
  rsync -a --exclude images --exclude masks --exclude "outputs/*/ckpt*" $D/ $WS:spcmp/$NAME/result/ && echo pushed
} > $L 2>&1
echo SPIRULA_CMP_DONE >> $L
