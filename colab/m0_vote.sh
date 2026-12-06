#!/usr/bin/env bash
# M0: remove static people from the v3 splat by multi-view voting (person_vote.py), then renders; push to the workstation.
# Log: /content/m0_vote.log. Env: FRAC (person share to delete, default 0.5), PROBE ("x,y,z,r;..." scene coords).
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
WS=${WS_SSH:?WS_SSH missing (vm.env)}; D=/content/m0v3; O=/content/r_vote; FRAC=${FRAC:-0.5}; RULE=${RULE:-count}
{
  bash /content/code/colab/setup_vm.sh
  mkdir -p /content/m0 $D $O
  [ -d /content/m0/images ] || { rclone copy ${GD:-gd:}work/m0/m0_images.tar /content/ -q 2>&1 | grep -v client_id; tar xf /content/m0_images.tar -C /content/m0 && rm /content/m0_images.tar; }
  rclone copy ${GD:-gd:}work/m0/out_v3/ckpts/ckpt_39999_rank0.pt $O/ -q 2>&1 | grep -v client_id
  rclone copy ${GD:-gd:}work/m0/out_v3/toyo_transform.json $O/ -q 2>&1 | grep -v client_id
  cd $D && ln -sfn /content/m0/images images && rsync -a $WS:m0/scene2/scene.json $WS:m0/scene2/points.npy $WS:m0/scene3/masks_train.tar $WS:m0/scene4/masks_vote.tar . \
    && rm -rf masks_train masks_vote && tar xf masks_train.tar && tar xf masks_vote.tar && rm masks_train.tar masks_vote.tar \
    && echo "images $(ls /content/m0/images | wc -l) masks $(find masks_train -name '*.png' | wc -l) vote $(find masks_vote -name '*.png' | wc -l)"
  ls -la $O
  cd /content/code/colab && python person_vote.py $D $O/ckpt_39999_rank0.pt $O/vote --probe="${PROBE:-}" --rule $RULE --frac 0.4,0.5,0.6,0.7 || { echo VOTE_FAILED; echo VOTE_JOB_DONE; exit 1; }
  python - "$O/ckpt_39999_rank0.pt" "$O/toyo_transform.json" "$O/vote/keep_$FRAC.pt" "$O/ckpt_scene_clean.pt" <<'PY'
import json, sys, numpy as np, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False); T = np.array(json.load(open(sys.argv[2]))["transform"])
s = float(np.cbrt(np.linalg.det(T[:3, :3]))); c = (-T[:3, 3] / s).tolist()
keep = torch.load(sys.argv[3])
torch.save({"step": ck["step"], "splats": {k: v[keep] for k, v in ck["splats"].items()}, "norm": {"c": c, "s": s}}, sys.argv[4])
print("clean ckpt kept", int(keep.sum()))
PY
  python render_path.py $D $O/ckpt_scene_clean.pt $O/flythrough.mp4 --frames_dir $O/stills
  python render_path.py $D $O/ckpt_scene_clean.pt $O/flythrough_offpath.mp4 --offset_m 0.5 --yaw_deg 25 --sub 6
  rsync -a --exclude 'ckpt*' $O/ $WS:m0/out_vote/ && echo pushed_ws
} > /content/m0_vote.log 2>&1
echo VOTE_JOB_DONE >> /content/m0_vote.log
