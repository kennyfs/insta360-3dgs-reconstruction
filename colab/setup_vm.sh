#!/usr/bin/env bash
# Common Colab VM setup (idempotent). Expects /content/rclone.conf, /content/xfer_key, /content/code.tar (scripts/colab_launch.sh).
# vm.env gives SITE and GD (the site's rclone remote, e.g. ${GD:-gd:} or gk:).
set -uo pipefail
mkdir -p /root/.config/rclone && cp -f /content/rclone.conf /root/.config/rclone/rclone.conf; chmod 600 /root/.config/rclone/rclone.conf
[ -x /usr/local/bin/rclone ] || (cd /tmp && curl -fsSL -o rc.zip https://downloads.rclone.org/rclone-current-linux-amd64.zip && unzip -oq rc.zip && cp rclone-*-linux-amd64/rclone /usr/local/bin/)
mkdir -p /root/.ssh && cp /content/xfer_key /root/.ssh/xfer && chmod 600 /root/.ssh/xfer
mkdir -p /content/code && tar xf /content/code.tar -C /content/code
[ -f /content/code/vm.env ] && { set -a; . /content/code/vm.env; set +a; }
if [ "${NEED_DETECT:-0}" = 1 ]; then
  python -c "import ultralytics" 2>/dev/null || pip install -q ultralytics open_clip_torch 2>&1 | tail -1
  mkdir -p /content/models && [ -f /content/models/yolo11l-seg.pt ] || curl -fsSL -o /content/models/yolo11l-seg.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11l-seg.pt
fi
[ "${NO_GSPLAT:-0}" = 1 ] && { echo SETUP_OK; exit 0; }
python -c "import gsplat" 2>/dev/null || pip install -q gsplat==1.5.3 2>&1 | tail -1
# restore gsplat JIT cache (built on L4, sm_89, torch 2.14.1+cu130, py3.13) to skip the ~270 s compile
if [ ! -d /root/.cache/torch_extensions ] && nvidia-smi --query-gpu=name --format=csv,noheader | grep -q L4; then
  rclone copy ${GD:-gd:}work/env/torch_ext_gsplat_sm89.tgz /content/ -q 2>&1 | grep -v client_id; mkdir -p /root/.cache && tar xzf /content/torch_ext_gsplat_sm89.tgz -C /root/.cache
fi
python -c "import tyro, torchmetrics, tensorly" 2>/dev/null || pip install -q tyro torchmetrics ninja tensorly 2>&1 | tail -1  # simple_trainer deps (not in the Colab image)
echo SETUP_OK
