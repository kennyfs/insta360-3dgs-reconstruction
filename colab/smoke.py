# Colab smoke test: hardware, rclone <-> Drive throughput, gsplat build + toy rasterization.
import os
import subprocess
import time


def sh(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, executable="/bin/bash")
    print(f"$ {cmd}\n{r.stdout[-4000:]}{r.stderr[-3000:]}[{time.time() - t:.1f}s rc={r.returncode}]", flush=True)
    return r


sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; df -h /content | tail -1; free -g | head -2; nproc; python -V")
sh("python -c 'import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'")
sh("mkdir -p /root/.config/rclone && cp /content/rclone.conf /root/.config/rclone/rclone.conf && chmod 600 /root/.config/rclone/rclone.conf")
sh("cd /tmp && curl -fsSL -o rc.zip https://downloads.rclone.org/rclone-current-linux-amd64.zip && unzip -oq rc.zip && cp rclone-*-linux-amd64/rclone /usr/local/bin/ && rclone version | head -1")
sh("mkdir -p /content/dl && rclone copy gd:insta360_videos/VID_20250615_162242_00_080.insv /content/dl --drive-chunk-size 64M --multi-thread-streams 8 -q 2>&1 | grep -v client_id; ls -la /content/dl")
sh("dd if=/dev/urandom of=/content/up.bin bs=1M count=512 status=none && rclone copy /content/up.bin gd:work/_smoke/ --drive-chunk-size 64M -q 2>&1 | grep -v client_id; rclone lsl gd:work/_smoke/ 2>&1 | grep -v client_id")
import torch  # noqa: E402

tv = torch.__version__.split("+")[0]
pt = "pt" + "".join(tv.split(".")[:2])
cu = "cu" + torch.version.cuda.replace(".", "")
r = sh(f"pip install -q gsplat --index-url https://docs.gsplat.studio/whl/{pt}{cu} 2>&1 | tail -3; pip show gsplat | head -2")
if "Version" not in r.stdout:
    sh("pip install -q gsplat 2>&1 | tail -3; pip show gsplat | head -2")
t = time.time()
import gsplat  # noqa: E402

N = 2000
dev = "cuda"
means = torch.randn(N, 3, device=dev)
quats = torch.nn.functional.normalize(torch.randn(N, 4, device=dev), dim=-1)
scales = torch.rand(N, 3, device=dev) * 0.1
opac = torch.rand(N, device=dev)
colors = torch.rand(N, 3, device=dev)
viewmats = torch.eye(4, device=dev)[None].clone()
viewmats[0, 2, 3] = 5.0
K = torch.tensor([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]], device=dev)[None]
img, alpha, meta = gsplat.rasterization(means, quats, scales, opac, colors, viewmats, K, 320, 240)
torch.cuda.synchronize()
print("gsplat", gsplat.__version__, "toy render", tuple(img.shape), float(img.mean()), f"{time.time() - t:.1f}s (incl. JIT if any)", flush=True)
