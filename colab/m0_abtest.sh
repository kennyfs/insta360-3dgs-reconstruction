#!/usr/bin/env bash
set -uo pipefail
exec > >(tee -a /content/m0_ab.log) 2>&1
D=/content/m0
for cfg in "A --normalize 0" "B --normalize 1"; do
  set -- $cfg; tag=$1; shift
  rm -rf /content/ab_$tag
  python /content/code/colab/train_gs.py $D /content/ab_$tag --steps 30000 --bench 0 --cap 1500000 --down 2 --log_every 100 --diag_every 500 --ckpt_every 100000 "$@" 2>&1 | grep -v Warn &
  pid=$!
  # stop after 1500 steps
  until grep -q "^step 1500 " /content/ab_$tag/train.log 2>/dev/null; do sleep 5; kill -0 $pid 2>/dev/null || break; done
  kill $pid 2>/dev/null; sleep 3; pkill -P $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "== $tag done"
done
echo AB_DONE
