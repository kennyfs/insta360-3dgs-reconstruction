#!/usr/bin/env bash
# Test: Spirula PLY -> ckpt -> person vote -> clean ckpt -> stills, on g2 (old frames) with the 12k snapshot. Log /content/test_adapter.log
D=/content/m1s_g2f; O=/content/r_test_adapter; mkdir -p $O
{
  cd /content/code/colab
  python ply_to_ckpt.py /content/sp_g2_12k.ply $D $O/ckpt_raw.pt $O/toyo_transform.json --step 12000
  python person_vote.py $D $O/ckpt_raw.pt $O/vote --rule count --frac 0.4,0.5,0.6 || echo VOTE_FAILED
  python - "$O/ckpt_raw.pt" "$O/toyo_transform.json" "$O/vote/keep_0.5.pt" "$O/ckpt_scene_clean.pt" <<'PY'
import json, sys, numpy as np, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False); T = np.array(json.load(open(sys.argv[2]))["transform"])
s = float(np.cbrt(np.linalg.det(T[:3, :3]))); c = (-T[:3, 3] / s).tolist()
keep = torch.load(sys.argv[3])
torch.save({"step": ck["step"], "splats": {k: v[keep] for k, v in ck["splats"].items()}, "norm": {"c": c, "s": s}}, sys.argv[4])
print("clean ckpt kept", int(keep.sum()), "of", len(keep))
PY
  python render_path.py $D $O/ckpt_scene_clean.pt $O/flythrough.mp4 --frames_dir $O/stills --sub 30
  ls $O $O/stills | head -20
} > /content/test_adapter.log 2>&1
echo TEST_ADAPTER_DONE >> /content/test_adapter.log
