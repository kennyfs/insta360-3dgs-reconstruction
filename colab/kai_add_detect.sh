#!/usr/bin/env bash
# Colab (T4 is best per CU for detection): YOLO11l-seg + CLIP B-32 person instances for ADDED frames (densification).
# Input $WS_SSH:kai/views_add_det.tar (images/<VIEW>/... of the new frames). Output $WS_SSH:kai/inst_add.tar.
# Log: /content/kai_add_detect.log
set -uo pipefail
exec > >(tee -a /content/kai_add_detect.log) 2>&1
export T=/content RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
NEED_DETECT=1 NO_GSPLAT=1 bash /content/kai_code/colab/setup_vm.sh
s=$(date +%s); mkdir -p /content/ka
rsync -a "${WS_SSH:?}:kai/views_add_det.tar" /content/ && tar xf /content/views_add_det.tar -C /content/ka && rm /content/views_add_det.tar
V=$(ls /content/ka/images | paste -sd,)
echo "[pull $(( $(date +%s)-s ))s] views $V: $(find /content/ka/images -name '*.jpg' | wc -l) images"
s=$(date +%s); python /content/kai_code/scripts/person_masks2.py /content/ka --mode detect --views "$V" --batch 16
echo "[detect $(( $(date +%s)-s ))s]"
cd /content/ka && tar cf /content/inst_add.tar inst && rsync -a /content/inst_add.tar "${WS_SSH:?}:kai/" && echo "PUSHED inst_add.tar"
echo KAI_ADD_DETECT_DONE
