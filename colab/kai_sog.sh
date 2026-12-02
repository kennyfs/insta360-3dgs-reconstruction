#!/usr/bin/env bash
# Kaigake viewer files on the VM's GPU: pruned PLY -> scene parts (scripts/kai_scene_parts.sh: scene coords, room/box
# exclusion, OUT_SCALE, k-d split, PART_MAX 1M) -> PlayCanvas SOG per part (splat-transform over WebGPU/Vulkan; ~15 bytes a
# splat, and better holdout PSNR than SPZ: -0.33 vs -0.60 dB in the Toyosato test) -> $WS:kai/out_$RUN/sog/ and Drive.
# Env: RUN, THR (2.0), ROOM (/content/kd/room.json), PART_MAX, OUT_SCALE, WAIT_DONE=1 (wait for the chain's CHAIN_DONE).
# SOG version 2: splat-transform >= 3.13 writes v3 by default, which Spark 2.4 does not parse (splats render as streaks).
# Log: /content/kai_chain_${RUN}sog.log (ends with CHAIN_DONE, so scripts/kai_watch.sh SESSION ${RUN}sog can follow it).
set -a; . /content/kai_code/vm.env; set +a
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
RUN=${RUN:?}; THR=${THR:-2.0}; O=/content/kr_$RUN; G=$O/sog; LOG=/content/kai_chain_${RUN}sog.log
{
[ "${WAIT_DONE:-1}" = 1 ] && until grep -q CHAIN_DONE /content/kai_chain_$RUN.log 2>/dev/null; do sleep 30; done
echo "[sog start $(date +%T)]"
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-} XDG_RUNTIME_DIR=/tmp
command -v node >/dev/null || { curl -fsSL https://deb.nodesource.com/setup_22.x | bash - >/dev/null && apt-get -qq install -y nodejs >/dev/null; }
ST=/content/st/node_modules/.bin/splat-transform
[ -x $ST ] || { mkdir -p /content/st && cd /content/st && npm init -y >/dev/null && npm install --silent @playcanvas/splat-transform; }
rm -rf $G; mkdir -p $G
bash /content/kai_code/scripts/kai_scene_parts.sh $O/prune/pruned_$THR.ply $O/toyo_transform.json ${ROOM:-/content/kd/room.json} $G || { echo "PARTS_FAILED"; echo CHAIN_DONE; exit 1; }
for f in $G/part_*.ply; do i=${f##*_}; i=${i%.ply}; $ST -w --sog-version 2 $f $G/kaigake_${RUN}_$i.sog 2>&1 | tail -1 || { echo "SOG_FAILED $f"; echo CHAIN_DONE; exit 1; }; done
rm -f $G/part_*.ply $G/outscale.json; ls -la $G
for i in 1 2 3 4 5; do rsync -a $G/ $WS_SSH:kai/out_$RUN/sog/ && { echo PUSHED_WS; break; }; sleep 30; done
rclone copy $G gk:work/kai/out_$RUN/sog -q --transfers 4 2>&1 | grep -v client_id; echo "[sog done $(date +%T)]"
echo CHAIN_DONE
} > $LOG 2>&1
