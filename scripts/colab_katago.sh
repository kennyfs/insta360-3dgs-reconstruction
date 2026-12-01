#!/usr/bin/env bash
# Turn the KataGo filler (colab/katago_fill.sh) on or off on a Colab session we hold, from the workstation.
# Usage: [COLAB_ACCOUNT=<name>] colab_katago.sh SESSION on|off|status
#   on:  uploads ~/katago_username_password (line 1 username, line 2 password) and the filler, sets /content/katago_enabled
#        (so launch.sh restarts KataGo after each job) and starts it now.
#   off: clears the flag and stops KataGo.
# Our jobs always stop KataGo first (launch.sh), so the GPU is free for them.
set -uo pipefail
S=$1; CMD=${2:-status}
cd "$(dirname "$0")/.." || exit 1
case "$CMD" in
on)
  scripts/colabw upload -s "$S" "$HOME/katago_username_password" /content/katago_cred 2>&1 | tail -1
  scripts/colabw upload -s "$S" colab/katago_fill.sh /content/katago_fill.sh 2>&1 | tail -1
  py='import subprocess\nsubprocess.Popen("touch /content/katago_enabled && nohup bash /content/katago_fill.sh start > /content/katago_start.log 2>&1 &", shell=True)\nprint("katago on")\n' ;;
off)
  py='import subprocess\nprint(subprocess.run("rm -f /content/katago_enabled; bash /content/katago_fill.sh stop", shell=True, capture_output=True, text=True).stdout)\n' ;;
*)
  py='import subprocess\nprint(subprocess.run("cat /content/katago_start.log 2>/dev/null | tail -3; bash /content/katago_fill.sh status", shell=True, capture_output=True, text=True).stdout)\n' ;;
esac
printf "$py" | scripts/colabw exec -s "$S" --timeout 80 2>&1 | tail -8
