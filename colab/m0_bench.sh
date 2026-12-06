#!/usr/bin/env bash
# On Colab: GPU throughput bench for GPU choice (same data/cap as M0 training). Prints BENCH lines, then M0_BENCH_DONE.
set -uo pipefail
exec > >(tee -a /content/m0_bench.log) 2>&1
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes"
WS=${WS_SSH:?WS_SSH missing (vm.env)}; D=/content/m0; CAP=${CAP:-1500000}; DOWN=${DOWN:-2}
nproc; free -g | head -2; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
s=$(date +%s); bash /content/code/colab/setup_vm.sh; echo "[setup $(( $(date +%s)-s ))s]"
s=$(date +%s); mkdir -p $D; rclone copy ${GD:-gd:}work/m0/m0_images.tar /content/ -q --drive-chunk-size 128M 2>&1 | grep -v client_id
tar xf /content/m0_images.tar -C $D && rm /content/m0_images.tar; rsync -a $WS:m0/scene/ $D/; (cd $D && tar xf masks_train.tar); echo "[data $(( $(date +%s)-s ))s]"
s=$(date +%s); python -c "
import torch,gsplat; d='cuda'; N=100
m=torch.randn(N,3,device=d); q=torch.nn.functional.normalize(torch.randn(N,4,device=d),dim=-1); s_=torch.rand(N,3,device=d)*0.1
v=torch.eye(4,device=d)[None].clone(); v[0,2,3]=5; K=torch.tensor([[300.,0,160],[0,300.,120],[0,0,1]],device=d)[None]
gsplat.rasterization(m,q,s_,torch.rand(N,device=d),torch.rand(N,3,device=d),v,K,320,240); print('gsplat ready')"; echo "[gsplat jit $(( $(date +%s)-s ))s]"
python /content/code/colab/train_gs.py $D /content/bench --bench 600 --cap $CAP --down $DOWN --log_every 100 2>&1 | grep -E "step|BENCH|Error|error|frames|points"
echo M0_BENCH_DONE
