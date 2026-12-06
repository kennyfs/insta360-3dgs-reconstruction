#!/usr/bin/env bash
# One scene with Spirula Studio: train -> PLY -> gsplat checkpoint (ply_to_ckpt.py) -> person vote + floater prune
# -> clean checkpoint -> holdout eval -> fly-through -> push to the workstation (xfer train/out_NAME). Log: /content/sc_NAME.log
# Env: NAME; DATA_TAR (Drive path of NAME_data.tar: scene.json, points.npy, images/, masks_train/, masks_vote/);
#   STEPS (15000), CAP (2500000), FRAC (vote share, 0.5), SP_EXTRA (extra spirula flags),
#   SKY=1 -> --background-mode skybox (exterior scenes only; the viewer must then draw sky.webp);
#   MASK_DIR (masks_train), MASK_MODE (ignore): e.g. masks_seg + segment_and_ignore from colab/sky_masks.py.
# Same post steps and output layout as m1_chain.sh (ckpt_scene_clean.pt, vote/, stills/, flythrough.mp4).
# Resumable: checkpoints every SAVE (500) steps, synced to Drive work/train/out_NAME/sp_run every 5 min (sync_run.sh);
# relaunching on a fresh VM copies that run back and passes --resume (Colab may reclaim a VM mid-training).
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
WS=${WS_SSH:?WS_SSH missing (vm.env)}; NAME=${NAME:?}; STEPS=${STEPS:-15000}; CAP=${CAP:-2500000}; FRAC=${FRAC:-0.5}
D=/content/s_$NAME; O=/content/r_$NAME; LOG=/content/sc_$NAME.log
B=/content/spirula/src/build_vulkan/spirula
{
  bash /content/code/colab/setup_vm.sh
  # Spirula (Vulkan through the EGL ICD; GLX gives VK_ERROR_INCOMPATIBLE_DRIVER on Colab)
  echo '{"file_format_version":"1.0.1","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0","api_version":"1.4.312"}}' > /etc/vulkan/icd.d/nvidia_icd.json 2>/dev/null \
    || { mkdir -p /etc/vulkan/icd.d && echo '{"file_format_version":"1.0.1","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0","api_version":"1.4.312"}}' > /etc/vulkan/icd.d/nvidia_icd.json; }
  export LD_LIBRARY_PATH=/usr/lib64-nvidia:$LD_LIBRARY_PATH XDG_RUNTIME_DIR=/tmp
  [ -x $B ] || bash /content/code/colab/spirula_build.sh || { echo SPIRULA_BUILD_FAILED; exit 1; }
  mkdir -p $D $O
  [ -f $D/scene.json ] || { t=$(date +%s); rclone copy "${GD:-gd:}${DATA_TAR:?}" /content/ --drive-chunk-size 128M -q 2>&1 | grep -v client_id
    tar xf /content/$(basename $DATA_TAR) -C $D && rm /content/$(basename $DATA_TAR); echo "data $(( $(date +%s)-t ))s"; }
  cd /content/code && python scripts/to_nerfstudio.py $D $D --mask_prefix ${MASK_DIR:-masks_train}/
  # skybox: transparency suppression must be off, or the random per-step background replaces the sky everywhere except
  # on mask segments (none with --mask-mode ignore) and the sky never trains (x1nd: a flat 128-gray background.webp)
  SKYF="--background-transparency-suppression random"
  [ "${SKY:-0}" = 1 ] && SKYF="--background-mode skybox --background-transparency-suppression none"
  RES=""
  if [ ! -d $D/outputs/run ] && rclone lsf ${GD:-gd:}work/train/out_$NAME/sp_run/ -q 2>/dev/null | grep -q .; then
    mkdir -p $D/outputs/run && rclone copy ${GD:-gd:}work/train/out_$NAME/sp_run $D/outputs/run -q 2>&1 | grep -v client_id; echo "restored run from Drive"
  fi
  # a resumable checkpoint is run.tar (save-only-latest) or step-*.ckpt folders
  { [ -f $D/outputs/run/run.tar ] || ls -d $D/outputs/run/step-* >/dev/null 2>&1; } && RES="--resume $D/outputs/run" && echo "RESUME from $D/outputs/run"
  NAME=$NAME nohup bash /content/code/colab/sync_run.sh > /content/sync_$NAME.log 2>&1 &
  t=$(date +%s)
  # Spirula keeps running after "Training complete" for its web viewer unless --keep-viewer-alive 0 (seen on m0d);
  # guard anyway: stop it 3 min after that line
  ( until grep -qs "Training complete" $(ls -t $D/logs/*.log 2>/dev/null | head -1) 2>/dev/null && [ $(( $(date +%s) - t )) -gt 120 ]; do
      sleep 30; pgrep -f -- "--data $D --data-format" >/dev/null || exit 0; done
    sleep 180; pgrep -f -- "--data $D --data-format" >/dev/null && { echo "spirula still running 3 min after Training complete: stopping it"
      pkill -f -- "--data $D --data-format"; } ) &   # this run only: several runs may share the VM
  $B train 3dgs --data $D --data-format nerfstudio --output-dir-prefix $D/outputs --output-dir-name run $RES --steps-per-save ${SAVE:-500} \
     --num-iterations $STEPS --cap-max $CAP --mask-mode ${MASK_MODE:-ignore} --scene-center none \
     --disable-viewer 1 --keep-viewer-alive 0 $SKYF ${SP_EXTRA:-} --lang en 2>&1 | tr '\r' '\n' | grep -vE "^\s*$" \
     | awk 'NR%200==1 || /rror|nan|NaN|psnr|PSNR|aved|xport|one|ailed/'
  echo "TRAIN_RC=${PIPESTATUS[0]} train $(( $(date +%s)-t ))s"
  PLY=$D/outputs/run/run.ply; [ -f $PLY ] || PLY=$(find $D/outputs -name "*.ply" -size +10M | sort | tail -1); echo "PLY=$PLY"
  [ -f "$PLY" ] || { echo "NO_PLY: training failed, skipping post steps"; exit 1; }
  cp $PLY $O/spirula.ply; cp $D/outputs/run/*.json $O/ 2>/dev/null; cp $D/outputs/run/background.webp $O/sky.webp 2>/dev/null
  cd /content/code/colab
  python eval_ply.py $O/spirula.ply $D/holdout.json $D $O/eval_holdout.json --save_dir $O/holdout_cmp
  python ply_to_ckpt.py $O/spirula.ply $D $O/ckpt_raw.pt $O/toyo_transform.json --step $STEPS
  python person_vote.py $D $O/ckpt_raw.pt $O/vote --rule count --frac 0.4,0.5,0.6 || echo VOTE_FAILED
  python - "$O/ckpt_raw.pt" "$O/toyo_transform.json" "$O/vote/keep_$FRAC.pt" "$O/ckpt_scene_clean.pt" <<'PY'
import json, sys, numpy as np, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False); T = np.array(json.load(open(sys.argv[2]))["transform"])
s = float(np.cbrt(np.linalg.det(T[:3, :3]))); c = (-T[:3, 3] / s).tolist()
keep = torch.load(sys.argv[3])
torch.save({"step": ck["step"], "splats": {k: v[keep] for k, v in ck["splats"].items()}, "norm": {"c": c, "s": s}}, sys.argv[4])
print("clean ckpt kept", int(keep.sum()), "of", len(keep))
PY
  python render_path.py $D $O/ckpt_scene_clean.pt $O/flythrough.mp4 --frames_dir $O/stills
  NAME=$NAME FRAC=$FRAC bash /content/code/colab/sog_parts.sh || echo SOG_FAILED   # viewer files (parts as SOG)
  rsync -a --exclude 'ckpt_*.pt' --exclude spirula.ply $O/ $WS:train/out_$NAME/ && echo pushed_ws
  rclone copy $O ${GD:-gd:}work/train/out_$NAME --include "*.pt" --include "spirula.ply" -q 2>&1 | grep -v client_id; echo pushed_drive
} > $LOG 2>&1
echo SPIRULA_CHAIN_DONE >> $LOG
