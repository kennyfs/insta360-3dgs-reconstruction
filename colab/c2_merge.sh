#!/usr/bin/env bash
# Merge the C2 parts: evidence sweep (merge2.py), start = carve 'through', opacity-only tune (m2_tune.py), review panels,
# SOG v2 viewer parts (sog_ply.sh). Parts' data must already be in /content/c2/d_<part> (c2_job.sh).
# Env: TAGS ("e1 g2 x1 f1": ${GD:-gd:}work/c2/out_<tag>/ hold the C2 PLYs), NAME (viewer source name, default toyo_c2),
#      STEPS (tune steps, 4000), DROP (start carve rules, through,sky,dup,unseen), EXTRA (more m2_tune args). Log /content/c2m_NAME.log; results ws train/out_NAME/.
set -a; . /content/code/vm.env; set +a
NAME=${NAME:-toyo_c2}; M=/content/c2/m_$NAME; F=/content/c2/final; I=/content/c2/in
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
q() { grep -v client_id; }
{ bash /content/code/colab/setup_vm.sh; mkdir -p $M $F
  PARTS= PREFETCH="f1d e1d g2d x1sky2 m0c08" TAG=mprep_$NAME bash /content/code/colab/c2_job.sh; tail -n 3 /content/c2_mprep_$NAME.log
  for t in $TAGS; do rclone copy ${GD:-gd:}work/c2/out_$t/ $F/ --include "*.ply" --include "*.json" -q 2>&1 | q; done
  [ -f $F/m0c08.ply ] || cp $I/m0c08.ply $F/; ls -la $F
  python3 - <<PY
import json; c=json.load(open("$I/c2.json"))
for p in c["parts"]: p["ply"]="$F/"+p["name"]+".ply"
json.dump(c,open("$M/cfg.json","w"),indent=1)
PY
  cd /content/code; C=$M/cfg.json
  [ -f $M/stats.pt ] && echo "sweep exists, reused" || { python3 colab/merge2.py $C $M sweep --sat 0.96 --ev_maxscale 1.0 --ev_far 60 > /content/c2m_sweep_$NAME.log 2>&1 || { echo SWEEP_FAILED; tail -5 /content/c2m_sweep_$NAME.log; exit 1; }; }
  python3 colab/m2_tune.py $C $M $M/start --steps 0 --drop ${DROP:-through,sky,dup,unseen} --zones 0 --workers 4 > /content/c2m_start_$NAME.log 2>&1
  python3 colab/m2_tune.py $C $M $M/tune --steps ${STEPS:-4000} --eval_every 1000 --prune_every 1000 --drop ${DROP:-through,sky,dup,unseen} --zones 0 \
    --lr_means 0 --lr_geo 0 --lr_col 0 --lr_opac 2e-2 --opac_decay 0.05 --batch 4 --workers 10 ${EXTRA:-} > /content/c2m_tune_$NAME.log 2>&1 || { echo TUNE_FAILED; exit 1; }
  rsync -a $M/tune/scene.ply $M/tune/tune_eval.json $WS_SSH:train/out_$NAME/ && echo pushed_ply  # Colab->Drive single files crawl (~2 MB/s)
  mkdir -p $M/panel
  for pv in "e1d U" "e1d D" "g2d D" "f1d U" "x1sky2 C" "m0c08 C" "g2d C"; do set -- $pv
    python3 colab/m2_cmp.py $C $M/start/start.ply,$M/tune/scene.ply $1 $M/panel 3 7 $2 2>&1 | tail -1; done
  mkdir -p $M/sup
  for st in start/start.ply tune/scene.ply; do tg=$(dirname $st)
    python3 - <<PY
import json; c=json.load(open("$M/cfg.json"))
for p in c["parts"]: p["ply"]="$M/$st"
json.dump(c,open("$M/cfg_$tg.json","w"),indent=1)
PY
    python3 colab/m2_support.py $M/cfg_$tg.json $M/sup --tag _${tg}_g2 --part g2d --side below --view D --box=-56,-18,10.1,12.7 2>&1 | tail -2
    python3 colab/m2_support.py $M/cfg_$tg.json $M/sup --tag _${tg}_f1 --part f1d --side above --view U --box=-56,-18,10.6,13.15 2>&1 | tail -2
    python3 colab/m2_support.py $M/cfg_$tg.json $M/sup --tag _${tg}_e13F --part e1d --side below --view D --box=-57.5,-51,7.2,12 2>&1 | tail -2
  done > $M/panel/support.txt
  cp /content/c2m_*_$NAME.log $M/tune/tune_eval.json $M/panel/; cp $M/sup/*.png $M/panel/ 2>/dev/null
  rsync -a $M/panel/ $WS_SSH:train/out_$NAME/panel/ && echo pushed_panel
  NAME=$NAME PLY_LOCAL=$M/tune/scene.ply bash /content/code/colab/sog_ply.sh; tail -3 /content/sogply_$NAME.log
  rsync -a $M/tune/tune_eval.json $WS_SSH:train/out_$NAME/ && echo pushed_eval
  echo C2M_DONE
} > /content/c2m_$NAME.log 2>&1
