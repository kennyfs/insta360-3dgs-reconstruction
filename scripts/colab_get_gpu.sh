#!/usr/bin/env bash
# Try to get a Colab GPU session periodically (each attempt <= ~60 s, user rule). On success launch a job.
# Usage: [ONLY_ACCOUNTS="main"] colab_get_gpu.sh SESSION GPU[,GPU...] MAX_MIN INTERVAL_S colab/JOB.sh [ENV=VAL ...]  (GPUs tried in order each round)
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd); [ -f "$here/../local.env" ] && . "$here/../local.env"
S=$1; GPU=$2; MAXMIN=$3; IV=$4; JOB=$5; shift 5
[ -n "${ONLY_ACCOUNTS:-}" ] && COLAB_ACCOUNTS=$ONLY_ACCOUNTS  # local.env sets COLAB_ACCOUNTS; this overrides it per call
end=$(( $(date +%s) + MAXMIN*60 ))
while [ "$(date +%s)" -lt "$end" ]; do
  for g in ${GPU//,/ }; do
  for acct in ${COLAB_ACCOUNTS:?set COLAB_ACCOUNTS in local.env}; do
    out=$(COLAB_ACCOUNT=$acct COLAB_CLI_ASSIGN_RETRIES=0 COLAB_CLI_REQUEST_TIMEOUT=55 timeout 70 $here/colabw new -s "$S" --gpu "$g" 2>&1 | tail -1)
    echo "$(date +%H:%M:%S) $g $acct: ${out: -60}"
    if COLAB_ACCOUNT=$acct $here/colabw sessions 2>&1 | grep -q "\[$S\]"; then
      echo "GOT $g on $acct"; COLAB_ACCOUNT=$acct $here/colab_launch.sh "$S" "$JOB" "$@"; echo "ACCOUNT=$acct GPU=$g"; exit 0
    fi
  done
  done
  sleep "$IV"
done
echo "NO_GPU after $MAXMIN min"; exit 1
