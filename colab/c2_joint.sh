#!/usr/bin/env bash
# Joint training of the merged C2 parts after c2_merge.sh (same VM: its sweep stats and data): start = carve 'through',
# then all views train the union with densification (m2_tune.py --densify), capped scales, per-part colour affine.
# Env: NAME (as c2_merge), JN (result suffix, j), STEPS (8000), EXTRA. Log /content/c2j_NAME.log; results ws train/out_NAME_j/, Drive ${GD:-gd:}work/c2/m_NAME/joint/.
set -a; . /content/code/vm.env; set +a
NAME=${NAME:-toyo_c2}; JN=${JN:-j}; M=/content/c2/m_$NAME; J=$M/joint${JN#j}
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
{ cd /content/code; C=$M/cfg.json
  python3 colab/m2_tune.py $C $M $J --steps ${STEPS:-8000} --eval_every 2000 --prune_every 1000 --drop ${DROP:-through,sky,dup,unseen} --zones 0 \
    --densify 0.6 --cap 1.0 --lr_means 5e-5 --lr_opac 2e-2 --opac_decay 0.1 --batch 2 --workers 10 ${EXTRA:-} > /content/c2j_tune_$NAME.log 2>&1 || { echo JOINT_FAILED; tail -20 /content/c2j_tune_$NAME.log; exit 1; }
  rsync -a $J/scene.ply $J/tune_eval.json $WS_SSH:train/out_${NAME}_$JN/ && echo pushed_ply
  mkdir -p $J/panel $J/sup
  for pv in "e1d U" "e1d D" "g2d D" "f1d U" "x1sky2 C" "m0c08 C" "g2d C"; do set -- $pv
    python3 colab/m2_cmp.py $C $M/tune/scene.ply,$J/scene.ply $1 $J/panel 3 7 $2 2>&1 | tail -1; done
  python3 - <<PY
import json; c=json.load(open("$M/cfg.json"))
for p in c["parts"]: p["ply"]="$J/scene.ply"
json.dump(c,open("$M/cfg_$JN.json","w"),indent=1)
PY
  { python3 colab/m2_support.py $M/cfg_$JN.json $J/sup --tag _${JN}_g2 --part g2d --side below --view D --box=-56,-18,10.1,12.7 2>&1 | tail -2
    python3 colab/m2_support.py $M/cfg_$JN.json $J/sup --tag _${JN}_f1 --part f1d --side above --view U --box=-56,-18,10.6,13.15 2>&1 | tail -2
    python3 colab/m2_support.py $M/cfg_$JN.json $J/sup --tag _${JN}_e13F --part e1d --side below --view D --box=-57.5,-51,7.2,12 2>&1 | tail -2; } > $J/panel/support.txt
  cp /content/c2j_tune_$NAME.log $J/tune_eval.json $J/panel/
  rsync -a $J/panel/ $WS_SSH:train/out_${NAME}_$JN/panel/ && echo pushed_panel
  NAME=${NAME}_$JN PLY_LOCAL=$J/scene.ply bash /content/code/colab/sog_ply.sh; tail -3 /content/sogply_${NAME}_$JN.log
  echo C2J_DONE
} > /content/c2j_$NAME.log 2>&1
