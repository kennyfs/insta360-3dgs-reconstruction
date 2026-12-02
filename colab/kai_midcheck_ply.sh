#!/usr/bin/env bash
# On the VM during a Spirula run: whenever a new PLY (>10 MB) appears under the run folder, copy it and score a holdout
# subset (every 5th view) with eval_ply.py; push the JSON to $WS:kai/midcheck_RUN_<step>.json. Ends when the chain ends.
set -a; . /content/kai_code/vm.env; set +a
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
RUN=$1; D=/content/kd; W=/content/kai_mid_$RUN; mkdir -p $W; seen=""
[ -f $W/holdout_sub.json ] || python3 -c "
import json; h=json.load(open('$D/holdout.json')); h['frames']=h['frames'][::5]; json.dump(h, open('$W/holdout_sub.json','w'))"
while ! grep -q CHAIN_DONE /content/kai_chain_$RUN.log 2>/dev/null; do
  P=$(find $D/outputs -name "*.ply" -size +10M -printf "%T@ %p\n" 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
  if [ -n "$P" ] && [ "$P:$(stat -c %Y "$P")" != "$seen" ]; then
    sleep 30; seen="$P:$(stat -c %Y "$P")"; cp "$P" $W/mid.ply
    st=$(echo "$P" | grep -oE 'step-?[0-9]+' | grep -oE '[0-9]+' | tail -1); st=${st:-$(date +%H%M)}
    cd /content/kai_code/colab && python eval_ply.py $W/mid.ply $W/holdout_sub.json $D $W/mid_$st.json > $W/mid_$st.log 2>&1
    python3 -c "import json; d=json.load(open('$W/mid_$st.json')); d.pop('frames'); d['ply']='$P'; json.dump(d, open('$W/mid_$st.json','w'))"
    for i in 1 2 3 4 5; do rsync -a $W/mid_$st.json $WS_SSH:kai/midcheck_${RUN}_$st.json && break; sleep 20; done  # rrsync allows one transfer at a time
  fi
  sleep 120
done
