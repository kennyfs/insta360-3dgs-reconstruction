#!/usr/bin/env bash
# Runs ON the Colab VM (background). Builds a gsplat wheel for T4/A100/L4/G4, measures transfer paths.
# Expects /content/rclone.conf and /content/xfer_key uploaded beforehand.
set -uo pipefail
L=/content/build.log
exec > >(tee -a $L) 2>&1
t() { date +%s.%N; }
el() { echo "[$1: $(echo "$(t) - $2" | bc | cut -c1-6) s]"; }
WS=${WS_SSH:?WS_SSH missing (vm.env)}
echo "== hw"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | head -2; df -h /content | tail -1
python -c 'import torch,sys;print(sys.version.split()[0], torch.__version__, torch.version.cuda)'
which nvcc; nvcc --version | tail -2

echo "== rclone"
mkdir -p /root/.config/rclone && cp /content/rclone.conf /root/.config/rclone/ && chmod 600 /root/.config/rclone/rclone.conf
(cd /tmp && curl -fsSL -o rc.zip https://downloads.rclone.org/rclone-current-linux-amd64.zip && unzip -oq rc.zip && cp rclone-*-linux-amd64/rclone /usr/local/bin/)

echo "== ssh to the workstation (rrsync-restricted key)"
mkdir -p /root/.ssh && cp /content/xfer_key /root/.ssh/xfer && chmod 600 /root/.ssh/xfer
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
which rsync || (apt-get -qq update && apt-get -qq install -y rsync >/dev/null)
dd if=/dev/urandom of=/content/r512.bin bs=1M count=512 status=none
s=$(t); rsync -a /content/r512.bin $WS:probe/colab_push.bin && el "colab->the workstation rsync 512MB" $s || echo "colab->the workstation rsync FAILED"
s=$(t); rsync -a $WS:probe/colab_push.bin /content/pulled.bin && el "the workstation->colab rsync 512MB" $s || echo "the workstation->colab rsync FAILED"

echo "== colab->Drive upload, 4 parallel parts"
mkdir -p /content/parts && split -b 128M /content/r512.bin /content/parts/p_
s=$(t); rclone copy /content/parts ${GD:-gd:}work/_smoke/l4parts --transfers 4 --drive-chunk-size 128M -q 2>&1 | grep -v client_id; el "colab->Drive 4x128MB" $s

echo "== gsplat wheel"
pip install -q ninja 2>&1 | tail -1
mkdir -p /content/wheels
s=$(t)
TORCH_CUDA_ARCH_LIST="7.5;8.0;8.9;12.0" MAX_JOBS=$(nproc) pip wheel -q --no-build-isolation --no-deps gsplat==1.5.3 -w /content/wheels 2>&1 | tail -5
el "gsplat wheel build" $s
ls -la /content/wheels
pip install -q /content/wheels/gsplat-*.whl 2>&1 | tail -2
python - <<'EOF'
import time, torch, gsplat
t = time.time()
N, dev = 2000, "cuda"
means = torch.randn(N, 3, device=dev); quats = torch.nn.functional.normalize(torch.randn(N, 4, device=dev), dim=-1)
scales = torch.rand(N, 3, device=dev) * 0.1; opac = torch.rand(N, device=dev); colors = torch.rand(N, 3, device=dev)
vm = torch.eye(4, device=dev)[None].clone(); vm[0, 2, 3] = 5
K = torch.tensor([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]], device=dev)[None]
img, a, m = gsplat.rasterization(means, quats, scales, opac, colors, vm, K, 320, 240)
torch.cuda.synchronize()
print("gsplat toy OK", gsplat.__version__, tuple(img.shape), f"{time.time()-t:.2f}s", flush=True)
EOF
echo "== save wheel"
rsync -a /content/wheels/ $WS:env/wheels/ && echo "wheel -> the workstation ok"
rclone copy /content/wheels ${GD:-gd:}work/env/wheels -q 2>&1 | grep -v client_id; echo "wheel -> Drive done"
echo "BUILD_DONE"
