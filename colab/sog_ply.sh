#!/usr/bin/env bash
# SOG v2 viewer parts for any scene-coordinate PLY on Drive (e.g. the merged school from scripts/merge_scenes.py):
# Drive PLY -> k-d split into parts of at most PART_MAX splats (scripts/ply_split.py) -> splat-transform per part on this
# VM's GPU -> /content/r_NAME/sog/{NAME_i.sog, part.json} -> rsync to the workstation's train/out_NAME/sog/.
# Env: NAME, PLY_GD (Drive path of the PLY) or PLY_LOCAL (a PLY already on this VM; kept), PART_MAX (1000000).
# Log: /content/sogply_NAME.log
NAME=${NAME:?}; O=/content/r_$NAME; S=$O/sog; mkdir -p $S
WS=${WS_SSH:?WS_SSH missing}
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
{ export LD_LIBRARY_PATH=/usr/lib64-nvidia:$LD_LIBRARY_PATH XDG_RUNTIME_DIR=/tmp
  # splat-transform -w needs a Vulkan driver for WebGPU (a VM that never built Spirula has none)
  [ -f /etc/vulkan/icd.d/nvidia_icd.json ] || { apt-get -qq update >/dev/null; apt-get -qq install -y libvulkan1 >/dev/null 2>&1; mkdir -p /etc/vulkan/icd.d
    echo '{"file_format_version":"1.0.1","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0","api_version":"1.4.312"}}' > /etc/vulkan/icd.d/nvidia_icd.json; }
  command -v node >/dev/null || { curl -fsSL https://deb.nodesource.com/setup_22.x | bash - >/dev/null && apt-get -qq install -y nodejs >/dev/null; }
  ST=/content/st/node_modules/.bin/splat-transform
  [ -x $ST ] || { mkdir -p /content/st && cd /content/st && npm init -y >/dev/null && npm install --silent @playcanvas/splat-transform; }
  if [ -n "${PLY_LOCAL:-}" ]; then P=$PLY_LOCAL; else
    rclone copy "${GD:-gd:}${PLY_GD:?}" $O/ --drive-chunk-size 128M -q 2>&1 | grep -v client_id; P=$O/$(basename $PLY_GD); fi
  cd /content/code
  N=$(grep -a -m1 '^element vertex' $P | awk '{print $3}'); PM=${PART_MAX:-1000000}; K=$(( (N + PM - 1) / PM ))
  rm -f $S/${NAME}_*.sog $S/part_*.ply
  python scripts/ply_split.py $P $K $S/part || exit 1
  for i in $(seq 0 $((K - 1))); do $ST -w --sog-version 2 $S/part_$i.ply $S/${NAME}_$i.sog 2>&1 | tail -1 || exit 1; done
  rm -f $S/part_*.ply; [ -z "${PLY_LOCAL:-}" ] && rm -f $P; ls -la $S
  rsync -a $S/ $WS:train/out_$NAME/sog/ && echo SOG_PLY_OK
} > /content/sogply_$NAME.log 2>&1
