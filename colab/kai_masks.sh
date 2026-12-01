#!/usr/bin/env bash
# Colab (L4): person instances for one view group of Kaigake, then CLIP re-scoring; push inst JSONs to the workstation.
#   detect : YOLO11l-seg + CLIP ViT-B-32 (v1 prompts)          -> inst/VIEW/*.json (boxes, polys, p_real)
#   rescore: ViT-B-32 v2, ViT-L-14 v1/v2 (rescore_people.py)    -> adds p_b32v2, p_l14v1, p_l14v2
# Env: GROUP=L0|L1 (views L0*/L1*). Input gk:work/kai/views_$GROUP.tar. Output $WS_SSH:kai/inst_$GROUP.tar (rrsync).
# Log: /content/kai_masks_$GROUP.log
set -uo pipefail
G=${GROUP:?GROUP=L0 or L1}
exec > >(tee -a /content/kai_masks_$G.log) 2>&1
export T=/content RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
NEED_DETECT=1 NO_GSPLAT=1 bash /content/kai_code/colab/setup_vm.sh
s=$(date +%s); mkdir -p /content/kai
rclone copy gk:work/kai/views_$G.tar /content/ -q --multi-thread-streams 8 2>&1 | grep -v client_id
[ -s /content/views_$G.tar ] || { echo "not on Drive, rsync from the workstation"; rsync -a "${WS_SSH:?}:kai/views_$G.tar" /content/; }
tar xf /content/views_$G.tar -C /content/kai && rm /content/views_$G.tar
V=$(ls /content/kai/images | grep "^$G" | paste -sd,)
echo "[pull $(( $(date +%s)-s ))s] views $V: $(find /content/kai/images -name '*.jpg' | wc -l) images"
s=$(date +%s); python /content/kai_code/scripts/person_masks2.py /content/kai --mode detect --views "$V" --batch 16
echo "[detect $(( $(date +%s)-s ))s]"
s=$(date +%s); cd /content/kai_code && python scripts/rescore_people.py /content/kai --views "$V"
echo "[rescore $(( $(date +%s)-s ))s]"
cd /content/kai && tar cf /content/inst_$G.tar inst && rsync -a /content/inst_$G.tar "${WS_SSH:?}:kai/" && echo "PUSHED inst_$G.tar"
echo KAI_MASKS_DONE
