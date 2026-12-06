#!/usr/bin/env bash
# On Colab: pull M0 images from Drive, run training masks (YOLO + CLIP) on GPU, push results to the workstation.
set -uo pipefail
exec > >(tee -a /content/m0_detect.log) 2>&1
export T=/content RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes"
NEED_DETECT=1 bash /content/code/colab/setup_vm.sh
s=$(date +%s)
mkdir -p /content/m0 && [ -d /content/m0/images ] || { rclone copy ${GD:-gd:}work/m0/m0_images.tar /content/ -q 2>&1 | grep -v client_id; tar xf /content/m0_images.tar -C /content/m0 && rm /content/m0_images.tar; }
echo "[pull+untar $(( $(date +%s)-s ))s]"
s=$(date +%s)
rm -rf /content/m0/inst /content/m0/masks_train; python /content/code/scripts/person_masks2.py /content/m0 --mode detect --batch 16
echo "[masks2 $(( $(date +%s)-s ))s]"
cd /content/m0 && tar cf /content/m0_inst.tar inst && rsync -a /content/m0_inst.tar $WS_SSH:m0/ && echo "pushed to the workstation"
echo M0_DETECT_DONE
