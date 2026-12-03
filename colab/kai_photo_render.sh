#!/usr/bin/env bash
# Render a Kaigake model at the poses of localized photos (or any Nerfstudio-style frames.json) and score it:
# eval_ply.py writes masked PSNR / colour-corrected PSNR per image and a GT|render pair for every image.
# Input set: $WS:kai/$SET/ (frames.json, images/, masks/; made by scripts/photo_eval_set.py on the workstation).
# Model: Drive gk:work/kai/$PLY (default out_s4/spirula.ply, cached in /content/kai_pr).
# Output: $WS:kai/${SET}_out/ (eval.json, cmp/). Log: /content/kai_photo_render.log, ends with CHAIN_DONE.
# PREFETCH_ONLY=1: only download the model (and gsplat), to start the real run sooner.
# Works on a borrowed session: only /content/kai_* is touched; key /content/kai_xfer_key (colab_launch.sh NO_FILLER=1).
set -a; . /content/kai_code/vm.env; set +a
K=/content/kai_xfer_key; [ -s $K ] || K=/root/.ssh/xfer; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
export RCLONE_CONFIG=/content/kai_rclone.conf
SET=${SET:-none}; PLY=${PLY:-out_s4/spirula.ply}; W=/content/kai_pr; O=$W/${SET}_out; LOG=/content/kai_photo_render.log
{
echo "[start $(date +%T)] SET=$SET PLY=$PLY"
mkdir -p $W $O
M=$W/$(echo $PLY | tr / _)
[ -s $M ] || rclone copyto gk:work/kai/$PLY $M --multi-thread-streams 8 -q 2>&1 | grep -v client_id
ls -la $M || { echo NO_PLY; echo CHAIN_DONE; exit 1; }
python -c "import gsplat" 2>/dev/null || pip install -q gsplat==1.5.3
[ "${PREFETCH_ONLY:-0}" = 1 ] && { echo PREFETCHED; echo CHAIN_DONE; exit 0; }
for i in 1 2 3 4 5; do rsync -a $WS_SSH:kai/$SET/ $W/$SET/ && break; sleep 20; done
cd /content/kai_code/colab && python eval_ply.py $M $W/$SET/frames.json $W/$SET $O/eval.json --save_dir $O/cmp --save_every 1
echo "EVAL_RC=$?"
for i in 1 2 3 4 5; do rsync -a $O/ $WS_SSH:kai/${SET}_out/ && { echo PUSHED_WS; break; }; sleep 30; done
echo "[done $(date +%T)]"
echo CHAIN_DONE
} > $LOG 2>&1
