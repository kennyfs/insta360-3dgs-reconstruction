#!/usr/bin/env bash
# Spirula Studio trainer on Kaigake with our poses, masks and holdout (comparison against gsplat, same evaluator).
# Env: NAME (scene export on the workstation: kai/spcmp/NAME with transforms.json, holdout.json, points.ply, optionally
#      ours.ply + xform_ours.json), STEPS (default 12000), CAP (default 4000000), EXTRA (more spirula flags),
#      ADD_VIEWS (extra image tars on Drive work/kai/, for densified scenes), MASKS (masks tar in kai/train_<tag>/, default v2).
# Builds Spirula master (Vulkan via the EGL ICD) if /content/spirula/src/build_vulkan/spirula is missing (~10 min).
# Log: /content/kai_spirula_$NAME.log, ends with KAI_SPIRULA_DONE. Results -> $WS:kai/spcmp/$NAME/result/
set -uo pipefail
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
WS=${WS_SSH:?}; NAME=${NAME:?}; D=/content/kai_sp_$NAME; K=/content/kd; S=/content/spirula; L=/content/kai_spirula_$NAME.log
exec > >(tee -a $L) 2>&1
t0=$(date +%s); el() { echo "[$1 $(( $(date +%s) - t0 ))s]"; }
bash /content/kai_code/colab/setup_vm.sh
B=$S/src/build_vulkan/spirula
if [ ! -x $B ]; then
  apt-get -qq update >/dev/null && apt-get -qq install -y libvulkan1 libvulkan-dev vulkan-tools ninja-build glslang-tools spirv-tools >/dev/null 2>&1
  mkdir -p $S && cd $S && [ -d src ] || git clone -q --depth 1 https://github.com/harry7557558/spirula-studio.git $S/src
  cd $S/src && git log --oneline -1 && bash build_develop.bash -DSS_BACKEND=vulkan -DSS_BUILD_GUI=OFF -DSS_ENABLE_PATENTED=ON --allow-warnings > $S/build.log 2>&1
  [ -x $B ] || { tail -30 $S/build.log; echo BUILD_FAILED; echo KAI_SPIRULA_DONE; exit 1; }
fi
el build
mkdir -p /etc/vulkan/icd.d
echo '{"file_format_version":"1.0.1","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0","api_version":"1.4.312"}}' > /etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-} XDG_RUNTIME_DIR=/tmp
mkdir -p $K $D
for g in L0 L1; do
  [ -d $K/images/${g}C ] && continue
  rclone copy gk:work/kai/views_$g.tar /content/ -q --multi-thread-streams 8 2>&1 | grep -v client_id
  tar xf /content/views_$g.tar -C $K && rm /content/views_$g.tar
done
for av in ${ADD_VIEWS:-}; do
  [ -f $K/.added_${av%.tar} ] && continue
  rclone copy gk:work/kai/$av /content/ -q --multi-thread-streams 8 2>&1 | grep -v client_id
  tar xf /content/$av -C $K && rm /content/$av && touch $K/.added_${av%.tar}
done
M=${MASKS:-v2}; MK=/content/kai_masks_$M
if [ ! -d $MK/masks_train ]; then
  mkdir -p $MK && rclone copy gk:work/kai/train_$M/masks_train.tar $MK -q 2>&1 | grep -v client_id
  [ -s $MK/masks_train.tar ] || rsync -a $WS:kai/train_$M/masks_train.tar $MK/
  tar xf $MK/masks_train.tar -C $MK && rm $MK/masks_train.tar
fi
rsync -a $WS:kai/spcmp/$NAME/ $D/ && ln -sfn $K/images $D/images && ln -sfn $MK/masks_train $D/masks
echo "images $(find -L $D/images -name '*.jpg' | wc -l), masks $(find -L $D/masks -name '*.png' | wc -l)"; free -g | head -2; nvidia-smi --query-gpu=memory.used,memory.total --format=csv
el data
$B train 3dgs --data $D --data-format nerfstudio --output-dir-prefix $D/outputs --output-dir-name run \
   --num-iterations ${STEPS:-12000} --cap-max ${CAP:-4000000} --mask-mode ignore --scene-center none ${EXTRA:-} --lang en 2>&1 \
   | tr '\r' '\n' | grep -vE "^\s*$" | awk 'NR%200==1 || /rror|nan|NaN|psnr|PSNR|saved|Saved|xport|done|Done|ailed|emory/'
echo "train rc=${PIPESTATUS[0]}"; el train
PLY=$(find $D/outputs -name "*.ply" -size +10M | sort | tail -1); echo PLY=$PLY
cd /content/kai_code
[ -n "$PLY" ] && python colab/eval_ply.py $PLY $D/holdout.json $D $D/eval_spirula.json --save_dir $D/cmp_spirula
[ -f $D/ours.ply ] && python colab/eval_ply.py $D/ours.ply $D/holdout.json $D $D/eval_ours.json --xform $D/xform_ours.json --save_dir $D/cmp_ours
el eval
rsync -a --exclude images --exclude masks --exclude ours.ply --exclude "outputs/*/ckpt*" $D/ $WS:kai/spcmp/$NAME/result/ && echo PUSHED
echo KAI_SPIRULA_DONE
