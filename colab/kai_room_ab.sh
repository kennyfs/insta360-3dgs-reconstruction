#!/usr/bin/env bash
# One-room A/B with Spirula: the same room data trained as VARIANTS (default "A B"; A = video only, B = video + photos +
# panorama views, see scripts/room_ab_set.py), then each model scored on the held-out photos/panorama views and on the
# room's video holdout with eval_ply.py (GT|render pairs saved for the photos).
# Input: $WS:kai/$SET/ (default room_ab). Output: $WS:kai/${SET}_out/<variant>/ (run.ply, eval_photo.json, eval_video.json,
# cmp_photo/), also on Drive gk:work/kai/${SET}_out/. Log: /content/kai_room_ab.log (ends with CHAIN_DONE).
# Env: STEPS (8000 = 10 passes), CAP (600000), VARIANTS, TAG (suffix for the output folders), SP_EXTRA.
# The ${SET}_out/ folder must exist on the workstation (rsync creates only the last level). Touches only /content/kai_* (borrowed sessions OK).
set -a; . /content/kai_code/vm.env; set +a
K=/content/kai_xfer_key; [ -s $K ] || K=/root/.ssh/xfer; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
export RCLONE_CONFIG=/content/kai_rclone.conf
SET=${SET:-room_ab}; STEPS=${STEPS:-8000}; CAP=${CAP:-600000}; W=/content/kai_ab; D=$W/data; LOG=/content/kai_room_ab.log
{
echo "[start $(date +%T)] SET=$SET STEPS=$STEPS CAP=$CAP VARIANTS=${VARIANTS:-A B}"
mkdir -p $W
for i in 1 2 3 4 5; do rsync -a $WS_SSH:kai/$SET/ $D/ && break; sleep 20; done
echo "data: $(find $D/images -name '*.jpg' | wc -l) images"
B=/content/kai_spirula/src/build_vulkan/spirula
mkdir -p /etc/vulkan/icd.d
[ -s /etc/vulkan/icd.d/nvidia_icd.json ] || echo '{"file_format_version":"1.0.1","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0","api_version":"1.4.312"}}' > /etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-} XDG_RUNTIME_DIR=/tmp
if [ ! -x $B ]; then
  rclone copy gk:work/kai/spirula_build.tar /content/kai_ab/ -q 2>&1 | grep -v client_id
  apt-get -qq update >/dev/null; apt-get -qq install -y libvulkan1 >/dev/null 2>&1
  mkdir -p /content/kai_spirula/src && tar xf /content/kai_ab/spirula_build.tar -C /content/kai_spirula/src && rm /content/kai_ab/spirula_build.tar
fi
$B --help > /dev/null 2>&1 || { echo SPIRULA_MISSING; echo CHAIN_DONE; exit 1; }
python -c "import gsplat" 2>/dev/null || pip install -q gsplat==1.5.3
for V in ${VARIANTS:-A B}; do
  O=$W/out_$V${TAG:-}; R=$W/runs; TL=/content/kai_train_ab$V${TAG:-}.log; rm -rf "/content/kai_ab/runs/${V:?}"; mkdir -p $O
  cp $D/transforms_$V.json $D/transforms.json
  echo "[$V train $(date +%T)] $(python -c "import json;print(len(json.load(open('$D/transforms.json'))['frames']))") frames"
  nohup python3 /content/kai_code/colab/kai_spguard.py $D 120 $TL > /content/kai_spguard_$V.log 2>&1 &
  $B train 3dgs --data $D --data-format nerfstudio --output-dir-prefix $R --output-dir-name $V \
     --num-iterations $STEPS --cap-max $CAP --mask-mode ignore --scene-center none \
     --background-transparency-suppression random --steps-per-save 100000 --disable-viewer 1 --keep-viewer-alive 0 \
     ${SP_EXTRA:-} --lang en 2>&1 | tr '\r' '\n' | grep -vE "^\s*$" \
     | awk 'NR%40==1 || /rror|nan|NaN|aved|xport|omplete|ailed|emory/ {print; fflush()}' > $TL
  echo "[$V TRAIN_RC=${PIPESTATUS[0]} $(date +%T)]"; tail -2 $TL
  PLY=$R/$V/run.ply; [ -s $PLY ] || PLY=$(find $R/$V -name "*.ply" -size +1M | sort | tail -1)
  [ -s "$PLY" ] || { echo "NO_PLY $V"; continue; }
  cp $PLY $O/run.ply
  cd /content/kai_code/colab
  python eval_ply.py $O/run.ply $D/holdout_photo.json $D $O/eval_photo.json --save_dir $O/cmp_photo --save_every 1 | tail -1
  python eval_ply.py $O/run.ply $D/holdout_video.json $D $O/eval_video.json | tail -1
  for i in 1 2 3 4 5; do rsync -a $O/ $WS_SSH:kai/${SET}_out/$V${TAG:-}/ && { echo "PUSHED_WS $V${TAG:-}"; break; }; sleep 30; done
  rclone copy $O gk:work/kai/${SET}_out/$V${TAG:-} -q --transfers 4 2>&1 | grep -v client_id
done
echo "[done $(date +%T)]"
echo CHAIN_DONE
} > $LOG 2>&1
