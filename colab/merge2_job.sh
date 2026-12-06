#!/usr/bin/env bash
# Line-of-sight merge of the Toyosato parts on a Colab GPU (colab/merge2.py), then SOG v2 parts for the viewer.
# Inputs on Drive: work/train/<tar>_data.tar (scene data per part), work/merge_v2/in/<part>.ply (voted, scene coords),
# work/merge_v1/scene.ply (previous merge, for comparison). Env: CONFIG (colab/merge2_toyo.json), OUT_NAME (merge_v2),
# STAGES ("eval sweep carve eval2 sog"). Log: /content/m2_OUT_NAME.log; results to ${GD:-gd:}work/OUT_NAME/out and the workstation.
CFG=/content/code/${CONFIG:-colab/merge2_toyo.json}; ON=${OUT_NAME:-merge_v2}; M=/content/m2; O=$M/$ON
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
has() { [[ " ${STAGES:-eval sweep carve eval2 sog} " == *" $1 "* ]]; }
{ set -o pipefail
  bash /content/code/colab/setup_vm.sh
  python -c "import transformers" 2>/dev/null || pip install -q transformers
  mkdir -p $M/in $O
  for t in $(python -c "import json; print(' '.join(set(json.load(open('$CFG'))['data_tars'].values())))"); do
    D=/content/d_$t; [ -f $D/scene.json ] && continue
    ( mkdir -p $D && rclone copy ${GD:-gd:}work/train/${t}_data.tar /content/ --drive-chunk-size 128M -q 2>&1 | grep -v client_id
      tar xf /content/${t}_data.tar -C $D && rm /content/${t}_data.tar && echo "data $t ok" ) &
  done
  rclone copy ${GD:-gd:}work/merge_v2/in/ $M/in/ -q 2>&1 | grep -v client_id
  [ -f $M/v1.ply ] || rclone copyto ${GD:-gd:}work/merge_v1/scene.ply $M/v1.ply -q 2>&1 | grep -v client_id
  wait; ls $M/in
  [ -f /content/d_x1nd/masks_seg/_sheet.jpg ] || python /content/code/colab/sky_masks.py /content/d_x1nd --out masks_seg --min_prob 0.8 --erode 12 || exit 1
  cd /content/code/colab
  has eval && { python merge2.py $CFG $O eval --other_ply v1=$M/v1.ply || exit 1; }
  has sweep && { python merge2.py $CFG $O sweep || exit 1; }
  has carve && { python merge2.py $CFG $O carve || exit 1; }
  has eval2 && { python merge2.py $CFG $O eval --skip_ab --other_ply $ON=$O/scene.ply || exit 1; }
  rclone copy $O ${GD:-gd:}work/$ON/out/ --exclude stats.pt -q 2>&1 | grep -v client_id
  rsync -a --exclude stats.pt --exclude scene.ply $O/ $WS_SSH:train/out_$ON/ && echo pushed_ws
  has sog && { NAME=$ON PLY_GD=work/$ON/out/scene.ply bash /content/code/colab/sog_ply.sh; tail -3 /content/sogply_$ON.log; }
  echo MERGE2_DONE
} > /content/m2_$ON.log 2>&1
