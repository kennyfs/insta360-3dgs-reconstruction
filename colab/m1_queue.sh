#!/usr/bin/env bash
# Run m1_chain.sh for several scenes one after another on this VM (after an optional chain already running).
# QUEUE="name:steps:cap,..."  WAIT_FOR=/content/m1_b1.log (waits for M1_CHAIN_DONE there first). Log: /content/m1_queue.log
{
  [ -n "${WAIT_FOR:-}" ] && until grep -q M1_CHAIN_DONE "$WAIT_FOR" 2>/dev/null; do sleep 30; done
  for q in ${QUEUE//,/ }; do
    IFS=: read -r n st cap <<< "$q"
    echo "$(date +%T) start $n steps $st cap $cap"
    NAME=$n STEPS=$st CAP=$cap bash /content/code/colab/m1_chain.sh
    echo "$(date +%T) done $n: $(grep -aE 'CHECK3K|EARLY_ABORT|TRAIN_RC|clean ckpt|pushed_ws' /content/m1_$n.log | tr '\n' ' ')"
  done
} > /content/m1_queue.log 2>&1
echo M1_QUEUE_DONE >> /content/m1_queue.log
