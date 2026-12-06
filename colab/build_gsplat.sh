#!/usr/bin/env bash
# On Colab: build a compiled gsplat 1.5.3 wheel patched for torch 2.14 (C++20 headers). Push to the workstation + Drive.
set -uo pipefail
exec > >(tee -a /content/build_gsplat.log) 2>&1
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes"
ARCH=${ARCH:-"8.0;8.9;12.0"}
pip install -q ninja 2>&1 | tail -1
cd /content && rm -rf gsplat_src && mkdir gsplat_src && cd gsplat_src
pip download -q --no-deps --no-binary :all: gsplat==1.5.3 -d . 2>/dev/null || true
[ -f gsplat-1.5.3.tar.gz ] || curl -fsSL -o gsplat-1.5.3.tar.gz "$(python -c 'import json,urllib.request;d=json.load(urllib.request.urlopen("https://pypi.org/pypi/gsplat/1.5.3/json"));print([u["url"] for u in d["urls"] if u["packagetype"]=="sdist"][0])')"
tar xzf gsplat-1.5.3.tar.gz && cd gsplat-1.5.3
sed -i 's/"-std=c++17"/"-std=c++20"/' setup.py
sed -i 's/extra_compile_args = {"cxx": \["-O3"\]}/extra_compile_args = {"cxx": ["-O3", "-std=c++20"]}/' setup.py
grep -n 'c++20' setup.py
s=$(date +%s)
TORCH_CUDA_ARCH_LIST="$ARCH" MAX_JOBS=$(nproc) pip wheel -v --no-build-isolation --no-deps . -w /content/wheels > /content/wheel_build.log 2>&1
echo "[wheel build rc=$? $(( $(date +%s)-s ))s]"; grep -n " error" /content/wheel_build.log | head -5; ls -la /content/wheels
W=$(ls /content/wheels/gsplat-1.5.3-*.whl | grep -v none-any | head -1)
[ -n "$W" ] && mv "$W" "${W/gsplat-1.5.3-/gsplat-1.5.3+cu130sm89-}" 2>/dev/null; W=$(ls /content/wheels/gsplat-1.5.3*.whl | grep -v none-any | head -1)
echo "wheel: $W"
pip install -q --force-reinstall --no-deps "$W" 2>&1 | tail -1
python -c "
import time, torch, gsplat
t=time.time(); N=2000; d='cuda'
m=torch.randn(N,3,device=d); q=torch.nn.functional.normalize(torch.randn(N,4,device=d),dim=-1); s=torch.rand(N,3,device=d)*0.1
o=torch.rand(N,device=d); c=torch.rand(N,3,device=d); v=torch.eye(4,device=d)[None].clone(); v[0,2,3]=5
K=torch.tensor([[300.,0,160],[0,300.,120],[0,0,1]],device=d)[None]
img,a,_=gsplat.rasterization(m,q,s,o,c,v,K,320,240); torch.cuda.synchronize(); print('gsplat toy OK', tuple(img.shape), round(time.time()-t,2),'s')
"
rsync -a /content/wheels/ $WS_SSH:env/wheels/ && echo "wheel -> the workstation"
rclone copy /content/wheels ${GD:-gd:}work/env/wheels -q 2>&1 | grep -v client_id; echo "wheel -> Drive"
echo GSPLAT_BUILD_DONE
