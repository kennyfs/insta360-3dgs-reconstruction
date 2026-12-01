#!/usr/bin/env bash
set -uo pipefail
exec > /content/m0_dbg2.log 2>&1
D=/content/m0; P=/content/code/colab/train_gs.py
run(){ tag=$1; shift; rm -rf /content/dbg_$tag; python $P $D /content/dbg_$tag --down 2 --cap 1500000 --ckpt_every 100000 "$@" > /content/dbg_$tag.out 2>&1; echo "== $tag rc=$?"; grep -E "^step|frames|Error" /content/dbg_$tag.out | tail -7; }
run S086 --only 086_ --steps 1500 --log_every 250 --diag_every 1500
run S088 --only 088_ --steps 1500 --log_every 250 --diag_every 1500
run S0878 --only 087_,088_ --steps 1500 --log_every 250 --diag_every 1500
echo DBG_DONE
