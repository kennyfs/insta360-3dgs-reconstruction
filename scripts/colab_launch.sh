#!/usr/bin/env bash
# Upload credentials + code to a Colab session and launch a job script in the background on the VM.
# Usage: [SITE=<site>] [COLAB_ACCOUNT=<name>] colab_launch.sh SESSION colab/JOB.sh [ENV=VAL ...]
# The VM gets /content/rclone.conf ($RCLONE_CONFIG of the site), /content/xfer_key ($XFER_KEY) and /content/code.tar: the
# repo code (toyo, scripts, colab, sites/$SITE without its private files) plus vm.env (SITE, GD, WS_SSH) and launch.sh
# (exports vm.env and the quoted ENV=VAL args, runs the job). Nothing private is in the repo itself.
set -uo pipefail
S=$1; JOB=$2; shift 2
cd "$(dirname "$0")/.." && . ./env.sh
U=$T/colab_upload; mkdir -p "$U"
printf 'SITE=%s\nGD=%s\nWS_SSH=%s\n' "$SITE" "$GD" "${WS_SSH:?set WS_SSH in local.env}" > "$U/vm.env"
{ echo 'set -a; . /content/code/vm.env; set +a'
  for kv in "$@"; do printf 'export %q=%q\n' "${kv%%=*}" "${kv#*=}"; done
  printf 'bash /content/code/%q\n' "$JOB"; } > "$U/launch.sh"
tar cf "$U/code.tar" --exclude='*/local.env' --exclude='*/photos.csv' --exclude='sites/*/notes' toyo scripts colab "sites/$SITE" -C "$U" vm.env launch.sh
[ "${DRY_RUN:-0}" = 1 ] && { echo "dry run: $U/code.tar"; exit 0; }
for f in "$RCLONE_CONFIG:/content/rclone.conf" "$XFER_KEY:/content/xfer_key" "$U/code.tar:/content/code.tar"; do
  scripts/colabw upload -s "$S" "${f%%:*}" "${f##*:}" 2>&1 | tail -1
done
printf 'import subprocess\nsubprocess.Popen("rm -rf /content/code && mkdir -p /content/code && tar xf /content/code.tar -C /content/code && nohup bash /content/code/launch.sh > /dev/null 2>&1 &", shell=True)\nprint("launched %s")\n' "$JOB" | scripts/colabw exec -s "$S" --timeout 60 2>&1 | tail -1
