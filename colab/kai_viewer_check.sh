#!/usr/bin/env bash
# Run colab/kai_viewer_check.py on the VM for the site staged at $WS:kai/SITE (default site_chk); pushes the screenshots
# to $WS:kai/SITE_shots/. Log /content/kai_chain_vchk.log (ends with CHAIN_DONE).
set -a; . /content/kai_code/vm.env; set +a
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
S=${SITE:-site_chk}; L=/content/kai_chain_vchk.log
{
echo "[vchk start $(date +%T)]"
rsync -a $WS_SSH:kai/$S/ /content/kai_$S/ || echo "PULL_FAILED"
python -c "import playwright" 2>/dev/null || pip install -q playwright
python -m playwright install --with-deps chromium > /content/kai_pw_install.log 2>&1 || tail -5 /content/kai_pw_install.log
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}
python /content/kai_code/colab/kai_viewer_check.py /content/kai_$S /content/kai_${S}_shots "${QUERY:-}"
for i in 1 2 3 4 5; do rsync -a /content/kai_${S}_shots/ $WS_SSH:kai/${S}_shots/ && { echo PUSHED_WS; break; }; sleep 20; done
echo "[vchk done $(date +%T)]"; echo CHAIN_DONE
} > $L 2>&1
