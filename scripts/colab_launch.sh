#!/usr/bin/env bash
# Upload credentials + code to a Colab session and launch a job script in the background on the VM.
# Usage: [COLAB_ACCOUNT=<name>] colab_launch.sh SESSION colab/JOB.sh [ENV=VAL ...]
# The VM gets: /content/rclone.conf ($RCLONE_CONFIG, remote gk), /content/xfer_key ($XFER_KEY), /content/code.tar
# (repo code + vm.env with WS_SSH). Jobs run with vm.env exported. Nothing private is in the repo itself.
set -uo pipefail
S=$1; JOB=$2; shift 2
cd "$(dirname "$0")/.." && . ./env.sh
mkdir -p "$T/colab_upload" && printf 'WS_SSH=%s\nTOYO_DRIVE_ROOT=%s\n' "$WS_SSH" "${TOYO_DRIVE_ROOT:-}" > "$T/colab_upload/vm.env"
tar cf "$T/colab_upload/code.tar" toyo scripts colab data_inventory/lens_calib.json data_inventory/videos.json -C "$T/colab_upload" vm.env
for f in "$RCLONE_CONFIG:/content/rclone.conf" "$XFER_KEY:/content/xfer_key" "$T/colab_upload/code.tar:/content/code.tar"; do
  scripts/colabw upload -s "$S" "${f%%:*}" "${f##*:}" 2>&1 | tail -1
done
ENVS="$*"
printf 'import subprocess\nsubprocess.Popen("rm -rf /content/code && mkdir -p /content/code && tar xf /content/code.tar -C /content/code && set -a && . /content/code/vm.env && set +a && %s nohup bash /content/code/%s > /dev/null 2>&1 &", shell=True)\nprint("launched %s")\n' "$ENVS" "$JOB" "$JOB" | scripts/colabw exec -s "$S" --timeout 60 2>&1 | tail -1
