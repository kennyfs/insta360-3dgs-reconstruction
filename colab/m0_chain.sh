#!/usr/bin/env bash
# M0 v3: new masks (CLIP union rule) -> train (m0_full.sh) -> floater prune -> renders -> push to the workstation.
# Log: /content/m0_chain.log (training log: /content/m0_v3.log)
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
WS=${WS_SSH:?WS_SSH missing (vm.env)}; D=/content/m0v3; O=/content/r_v3; THR=${PRUNE_THR:-2.0}
{
  mkdir -p $D && cd $D && ln -sfn /content/m0/images images && cp /content/m0v2/scene.json /content/m0v2/points.npy . \
    && rsync -a $WS:m0/scene3/masks_train.tar . && rm -rf masks_train && tar xf masks_train.tar && rm masks_train.tar \
    && echo "masks: $(find masks_train -name '*.png' | wc -l)"
  DATA=$D OUT=$O TAG=v3 LOG=/content/m0_v3.log bash /content/code/colab/m0_full.sh
  grep -a TRAIN_RC /content/m0_v3.log
  CK0=$(ls -t $O/ckpts/ckpt_*_rank0.pt | head -1)
  cd /content/code/colab && python prune_splats.py $D $CK0 $O/prune --thr $THR
  python - "$CK0" "$O/toyo_transform.json" "$O/prune/importance.pt" "$THR" "$O/ckpt_scene_pruned.pt" <<'PY'
import json, sys, numpy as np, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False); T = np.array(json.load(open(sys.argv[2]))["transform"])
s = float(np.cbrt(np.linalg.det(T[:3, :3]))); c = (-T[:3, 3] / s).tolist()
keep = torch.load(sys.argv[3])["max"] >= float(sys.argv[4])
torch.save({"step": ck["step"], "splats": {k: v[keep] for k, v in ck["splats"].items()}, "norm": {"c": c, "s": s}}, sys.argv[5])
print("pruned ckpt kept", int(keep.sum()))
PY
  python render_path.py $D $O/ckpt_scene_pruned.pt $O/flythrough.mp4 --frames_dir $O/stills
  python render_path.py $D $O/ckpt_scene_pruned.pt $O/flythrough_offpath.mp4 --offset_m 0.5 --yaw_deg 25 --sub 6
  rsync -a --exclude ckpts --exclude 'ckpt_scene*.pt' --exclude 'prune/importance.pt' $O/ $WS:m0/out_v3/ && echo pushed_the workstation
} > /content/m0_chain.log 2>&1
echo CHAIN_DONE >> /content/m0_chain.log
