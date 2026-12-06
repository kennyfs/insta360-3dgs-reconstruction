#!/usr/bin/env bash
# Exterior with sky segments: get the scene data, make sky masks (sky_masks.py), then train with Spirula
# (skybox + segment_and_ignore). Env: NAME (run name), DATA_TAR, STEPS, CAP. Log /content/sky_NAME.log, then sc_NAME.log
D=/content/s_${NAME:?}
{ bash /content/code/colab/setup_vm.sh
  python -c "import transformers" 2>/dev/null || pip install -q transformers
  mkdir -p $D; [ -f $D/scene.json ] || { rclone copy "${GD:-gd:}${DATA_TAR:?}" /content/ --drive-chunk-size 128M -q 2>&1 | grep -v client_id
    tar xf /content/$(basename $DATA_TAR) -C $D && rm /content/$(basename $DATA_TAR); }
  cd /content/code/colab && python sky_masks.py $D --out masks_seg ${SKY_ARGS:---min_prob 0.8 --erode 12} || exit 1
  rclone copy $D/masks_seg/_sheet.jpg ${GD:-gd:}work/train/out_$NAME/ -q 2>&1 | grep -v client_id; } > /content/sky_$NAME.log 2>&1
echo SKY_MASKS_JOB_DONE >> /content/sky_$NAME.log
MASK_DIR=masks_seg MASK_MODE=segment_and_ignore SKY=1 bash /content/code/colab/spirula_chain.sh
