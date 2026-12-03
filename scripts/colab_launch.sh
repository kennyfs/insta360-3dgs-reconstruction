#!/usr/bin/env bash
# Upload credentials + code to a Colab session and launch a job script in the background on the VM.
# Usage: [COLAB_ACCOUNT=<name>] [NO_FILLER=1] colab_launch.sh SESSION colab/JOB.sh [ENV=VAL ...]
# NO_FILLER=1: leave any KataGo filler alone and upload the key as /content/kai_xfer_key (on a session borrowed from
# the other site; jobs for it read that key).
# Everything is namespaced kai_* on the VM so the other site's jobs can share the session.
# The VM gets /content/kai_rclone.conf ($RCLONE_CONFIG, remote gk), /content/xfer_key ($XFER_KEY) and /content/kai_code.tar: the
# repo code plus vm.env (WS_SSH, TOYO_DRIVE_ROOT from local.env) and launch.sh (exports vm.env and the quoted ENV=VAL
# args, stops the KataGo filler, runs the job, and restarts the filler if /content/katago_enabled exists; see
# scripts/colab_katago.sh). Nothing private is in the repo itself.
set -uo pipefail
S=$1; JOB=$2; shift 2
cd "$(dirname "$0")/.." && . ./env.sh
U=$T/colab_upload; mkdir -p "$U"
printf 'WS_SSH=%s\nTOYO_DRIVE_ROOT=%s\nRCLONE_CONFIG=/content/kai_rclone.conf\n' "${WS_SSH:?set WS_SSH in local.env}" "${TOYO_DRIVE_ROOT:-}" > "$U/vm.env"
{ echo 'set -a; . /content/kai_code/vm.env; set +a'
  [ "${NO_FILLER:-0}" = 1 ] || echo 'bash /content/kai_code/colab/katago_fill.sh stop'   # free the GPU from the KataGo filler, if any
  for kv in "$@"; do printf 'export %q=%q\n' "${kv%%=*}" "${kv#*=}"; done
  printf 'bash /content/kai_code/%q\n' "$JOB"
  [ "${NO_FILLER:-0}" = 1 ] || echo '[ -f /content/katago_enabled ] && bash /content/kai_code/colab/katago_fill.sh start'; } > "$U/launch.sh"
tar cf "$U/code.tar" toyo scripts colab data_inventory/lens_calib.json data_inventory/videos.json -C "$U" vm.env launch.sh
[ "${DRY_RUN:-0}" = 1 ] && { echo "dry run: $U/code.tar"; exit 0; }
KEY_DST=/content/xfer_key; [ "${NO_FILLER:-0}" = 1 ] && KEY_DST=/content/kai_xfer_key  # never overwrite the other site's key
for f in "$RCLONE_CONFIG:/content/kai_rclone.conf" "$XFER_KEY:$KEY_DST" "$U/code.tar:/content/kai_code.tar"; do
  scripts/colabw upload -s "$S" "${f%%:*}" "${f##*:}" 2>&1 | tail -1
done
printf 'import subprocess\nsubprocess.Popen("rm -rf /content/kai_code && mkdir -p /content/kai_code && tar xf /content/kai_code.tar -C /content/kai_code && nohup bash /content/kai_code/launch.sh > /dev/null 2>&1 &", shell=True)\nprint("launched %s")\n' "$JOB" | scripts/colabw exec -s "$S" --timeout 60 2>&1 | tail -1
