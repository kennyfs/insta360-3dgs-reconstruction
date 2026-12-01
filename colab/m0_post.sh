#!/usr/bin/env bash
# After m0_full.sh: fly-through videos + stills from the latest checkpoint, push to the workstation. Log: /content/m0_post.log
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
D=${DATA:-/content/m0v2}; O=${OUT:-/content/r_full}; WS=${WS_SSH:?WS_SSH missing (vm.env)}
CK0=$(ls -t $O/ckpts/ckpt_*_rank0.pt | head -1); CK=$O/ckpt_scene.pt
{
  echo "ckpt $CK0"
  # official ckpt -> render_path format: add the scale-only normalization (training = s * (scene - c))
  python - "$CK0" "$O/toyo_transform.json" "$CK" <<'PY'
import json, sys, numpy as np, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False); T = np.array(json.load(open(sys.argv[2]))["transform"])
s = float(np.cbrt(np.linalg.det(T[:3, :3]))); c = (-T[:3, 3] / s).tolist()
torch.save({"step": ck["step"], "splats": ck["splats"], "norm": {"c": c, "s": s}}, sys.argv[3]); print("norm", s, c)
PY
  python /content/code/colab/render_path.py $D $CK $O/flythrough.mp4 --frames_dir $O/stills
  python /content/code/colab/render_path.py $D $CK $O/flythrough_offpath.mp4 --offset_m 0.5 --yaw_deg 25 --sub 6
  ls -la $O $O/stills | head -40
  rsync -a --exclude ckpts --exclude ckpt_scene.pt $O/ $WS:m0/out_${TAG:-full}/ && echo pushed_the workstation
} > /content/m0_post.log 2>&1
echo POST_DONE >> /content/m0_post.log
