#!/usr/bin/env bash
# Common Colab VM setup (idempotent). Expects /content/kai_rclone.conf, /content/xfer_key, /content/kai_code.tar.
# Everything of ours on the VM is namespaced (kai_*), so another site's jobs can share the session: rclone reads
# RCLONE_CONFIG=/content/kai_rclone.conf (exported from vm.env), never /root/.config/rclone/rclone.conf.
set -uo pipefail
chmod 600 /content/kai_rclone.conf
[ -x /usr/local/bin/rclone ] || (cd /tmp && curl -fsSL -o rc.zip https://downloads.rclone.org/rclone-current-linux-amd64.zip && unzip -oq rc.zip && cp rclone-*-linux-amd64/rclone /usr/local/bin/)
mkdir -p /root/.ssh && cp /content/xfer_key /root/.ssh/xfer && chmod 600 /root/.ssh/xfer
mkdir -p /content/kai_code && tar xf /content/kai_code.tar -C /content/kai_code
if [ "${NEED_DETECT:-0}" = 1 ]; then
  python -c "import ultralytics" 2>/dev/null || pip install -q ultralytics open_clip_torch 2>&1 | tail -1
  mkdir -p /content/models && [ -f /content/models/yolo11l-seg.pt ] || curl -fsSL -o /content/models/yolo11l-seg.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11l-seg.pt
fi
[ "${NO_GSPLAT:-0}" = 1 ] && { echo SETUP_OK; exit 0; }
python -c "import gsplat" 2>/dev/null || pip install -q gsplat==1.5.3 2>&1 | tail -1
python -c "import tyro, torchmetrics" 2>/dev/null || pip install -q tyro torchmetrics ninja 2>&1 | tail -1
# restore gsplat JIT cache (built on L4, sm_89, torch 2.14.1+cu130, py3.13) to skip the ~270 s compile
if [ ! -d /root/.cache/torch_extensions ] && nvidia-smi --query-gpu=name --format=csv,noheader | grep -q L4; then
  rclone copy gk:work/env/torch_ext_gsplat_sm89.tgz /content/ -q 2>&1 | grep -v client_id; mkdir -p /root/.cache && tar xzf /content/torch_ext_gsplat_sm89.tgz -C /root/.cache
fi
echo SETUP_OK
