#!/usr/bin/env bash
# Fly-through of a merged scene (merged frame PLY) along every part's capture path (L1C frames, merged frame, by frame key).
# Env: NAME (output name), PLY (merged-frame PLY on this VM; fetched from Drive path PLY_GD if given). Parts' data in /content/c2/d_<part> (c2_job.sh).
# Log /content/c2v_NAME.log; result ws train/out_NAME/video/{flythrough.mp4, stills/}.
set -a; . /content/code/vm.env; set +a
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
NAME=${NAME:?}; V=/content/c2/vid_$NAME; mkdir -p $V/stills
{ cd /content/code/colab
  [ -n "${PLY_GD:-}" ] && { rclone copyto "gd:$PLY_GD" "$PLY" -q 2>&1 | grep -v client_id; ls -la $PLY; }
  python3 - <<PY
import json, glob, os, numpy as np
fr = {}; base = None
for d in sorted(glob.glob("/content/c2/d_*")):
    sj = json.load(open(d + "/scene.json")); base = base or sj
    for f in sj["frames"]:
        if f["view"] == "L1C" and f["frame_key"] not in fr: g = dict(f); g["image"] = os.path.join(d, "images", f["image"]); fr[f["frame_key"]] = g
out = {k: v for k, v in base.items() if k not in ("frames", "transform")}; out["frames"] = [fr[k] for k in sorted(fr)]
json.dump(out, open("$V/scene.json", "w")); print("path frames", len(fr))
import sys; sys.path.insert(0, "/content/code/scripts"); from gs_xform import read_ply
G = read_ply("$PLY")[2]; i = np.random.default_rng(0).choice(len(G), min(200000, len(G)), replace=False)
np.save("$V/points.npy", np.c_[G[i, :3], np.clip(0.5 + 0.28209479 * G[i, 3:6], 0, 1)].astype(np.float32))
PY
  python3 ply_to_ckpt.py $PLY $V $V/ckpt.pt $V/toyo_transform.json || exit 1
  python3 render_path.py $V $V/ckpt.pt $V/flythrough.mp4 --frames_dir $V/stills --up 0,0,1 --sub 8 || exit 1
  rsync -a --exclude ckpt.pt --exclude points.npy $V/ $WS_SSH:train/out_$NAME/video/ && echo pushed_video
  echo C2V_DONE
} > /content/c2v_$NAME.log 2>&1
