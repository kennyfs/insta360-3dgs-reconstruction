#!/usr/bin/env bash
# One-off: convert a PLY to PlayCanvas SOG with splat-transform on the VM's GPU (Vulkan through the EGL ICD).
# Env: SRC (Drive dir with scene.ply), OUT (Drive dir). Log /content/sog_test.log
{ t=$(date +%s)
  command -v node >/dev/null || { curl -fsSL https://deb.nodesource.com/setup_22.x | bash - >/dev/null && apt-get -qq install -y nodejs >/dev/null; }
  node --version
  mkdir -p /content/st && cd /content/st && [ -x node_modules/.bin/splat-transform ] || { npm init -y >/dev/null; npm install --silent @playcanvas/splat-transform; }
  export LD_LIBRARY_PATH=/usr/lib64-nvidia:$LD_LIBRARY_PATH XDG_RUNTIME_DIR=/tmp
  rclone copy ${GD:-gd:}${SRC:?}/scene.ply /content/st/ -q 2>&1 | grep -v client_id
  node_modules/.bin/splat-transform --list-gpus 2>&1 | tail -3
  t1=$(date +%s); node_modules/.bin/splat-transform --sog-version 2 /content/st/scene.ply /content/st/out.sog 2>&1 | grep -v "^\s*$" | tail -6
  echo "convert $(( $(date +%s) - t1 ))s"; ls -la /content/st/out.sog
  rclone copy /content/st/out.sog ${GD:-gd:}${OUT:?}/ -q 2>&1 | grep -v client_id; rm -f /content/st/scene.ply
  echo "total $(( $(date +%s) - t ))s"; } > /content/sog_test.log 2>&1
echo SOG_TEST_DONE >> /content/sog_test.log
