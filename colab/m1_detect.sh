#!/usr/bin/env bash
# M1 person detection on Colab: YOLO11l-seg + CLIP (person_masks2 detect), then ViT-L-14/v2 rescoring (adds p_max).
# Pulls gd:work/m1/m1_images.tar, pushes inst.tar to the workstation (xfer m1/). Log: /content/m1_detect.log
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
WS=${WS_SSH:?WS_SSH missing (vm.env)}; R=/content/m1
{
  export T=/content
  NEED_DETECT=1 bash /content/code/colab/setup_vm.sh
  s=$(date +%s)
  mkdir -p $R && [ -d $R/images ] || { rclone copy gd:work/m1/m1_images.tar /content/ --drive-chunk-size 128M -q 2>&1 | grep -v client_id; tar xf /content/m1_images.tar -C $R && rm /content/m1_images.tar; }
  echo "[pull+untar $(( $(date +%s)-s ))s] images $(find $R/images -name '*.jpg' | wc -l)"
  s=$(date +%s); python /content/code/scripts/person_masks2.py $R --mode detect --batch 16 || echo DETECT_FAILED
  echo "[detect $(( $(date +%s)-s ))s]"
  s=$(date +%s); python -c "import open_clip" 2>/dev/null || pip install -q open_clip_torch 2>&1 | tail -1
  cd /content/code && python scripts/rescore_people.py $R || echo RESCORE_FAILED
  echo "[rescore $(( $(date +%s)-s ))s]"
  cd $R && tar cf /content/m1_inst.tar inst && rsync -a /content/m1_inst.tar $WS:m1/ && echo pushed_ws
} > /content/m1_detect.log 2>&1
echo M1_DETECT_DONE >> /content/m1_detect.log
