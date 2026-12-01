#!/usr/bin/env bash
# Colab (same VM as kai_masks.sh, images + inst already in /content/kai): add p_l14v3 (v3 prompts with non-person classes)
# to every inst JSON of both view groups; push inst_v3.tar to the workstation. Log: /content/kai_v3.log
set -uo pipefail
exec > >(tee -a /content/kai_v3.log) 2>&1
export T=/content RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
s=$(date +%s); cd /content/kai_code && python scripts/rescore_people.py /content/kai --sets l14v3
echo "[v3 $(( $(date +%s)-s ))s]"
cd /content/kai && tar cf /content/inst_v3.tar inst && rsync -a /content/inst_v3.tar "${WS_SSH:?}:kai/" && echo "PUSHED inst_v3.tar"
echo KAI_V3_DONE
