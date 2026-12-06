#!/usr/bin/env bash
# Prepare a VM for M1 training: environment + M1 images from Drive (/content/m1/images). Log: /content/m1_prep.log
{
  bash /content/code/colab/setup_vm.sh
  mkdir -p /content/m1
  [ -d /content/m1/images ] || { s=$(date +%s); rclone copy ${GD:-gd:}work/m1/m1_images.tar /content/ --drive-chunk-size 128M -q 2>&1 | grep -v client_id
    tar xf /content/m1_images.tar -C /content/m1 && rm /content/m1_images.tar; echo "[pull+untar $(( $(date +%s) - s ))s] images $(find /content/m1/images -name '*.jpg' | wc -l)"; }
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
} > /content/m1_prep.log 2>&1
echo M1_PREP_DONE >> /content/m1_prep.log
