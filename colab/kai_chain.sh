#!/usr/bin/env bash
# Kaigake one-shot job on a Colab L4: pull data from Drive -> train (official gsplat MCMC + visible_adam) ->
# floater pruning -> fly-through renders -> push results to the workstation (rrsync) and Drive.
# TRAINER=spirula: Spirula Studio at full resolution instead of gsplat (STEPS, CAP, SP_EXTRA; one Spirula step covers
#      about views/800 images (--max-batch-per-epoch 800), so size STEPS by dataset passes: 800 steps = 1 pass; CMP_RUN=v3 also evaluates that
#      run's pruned PLY on the same holdout), then the same post steps from its PLY via ply_to_ckpt.py.
# Densified data: ADD_VIEWS="a.tar b.tar" (Drive work/kai/ or $WS:kai/) with images/<VIEW>/... of added frames. Continue from a Drive checkpoint:
#      INIT_DRIVE=work/kai/out_<tag>/ckpts/ckpt_<step>_rank0.pt; train_<tag>/xform.json (the old run's training transform)
#      is used as TOYO_XFORM_IN. Add EXTRA="--means_lr 1.6e-6 --sh_degree_interval 1" so the converged model is not shaken.
# Continued training: pass TOYO_INIT_CKPT, TOYO_XFORM_IN, TOYO_OLD_CAMS (e.g. $D/old_cams.npz from train_<tag>),
#      TOYO_DROP_BEFORE, TOYO_AIR_R_M (see the [toyo] block in colab/ref/simple_trainer.py); they reach the trainer
#      through the environment.
# Env: DATA_RUN (which train_<tag> inputs to use, default RUN), SAVE (checkpoint steps, default STEPS),
#      PRUNE_LIST (thresholds to evaluate and export as PLY, default 1,$PRUNE_THR,4; each PLY is ~250 B per Gaussian),
#      FACTOR (image downsampling, default 2; 1 = full 1440² views), RUN (tag, default v1), PATH_VIEW (forward view for fly-throughs, default L0D), STEPS (40000), CAP (2000000), PRUNE_THR (2.0), MAXS (0.4), TOYO_ONLY (frame-subset
#      substrings for smoke runs), EXTRA (more simple_trainer flags), EVAL ("7000 20000 STEPS").
# Inputs on Drive (fallback: rsync from $WS:kai/): views_L0.tar, views_L1.tar (images/, valid/), train_$RUN/{scene.json,points.npy,masks_train.tar,room.json}
# room.json (optional, scene coords): Gaussians inside are dropped before the renders (privacy exclusion, scripts/room_exclude.py).
# Outputs: $WS_SSH:kai/out_$RUN/ (stats, renders, pruned PLY, transform), gk:work/kai/out_$RUN/ (same + checkpoint)
# Log: /content/kai_chain_$RUN.log (trainer log: /content/kai_train_$RUN.log)
set -uo pipefail
RUN=${RUN:-v1}; DR=${DATA_RUN:-$RUN}; STEPS=${STEPS:-40000}; CAP=${CAP:-2000000}; THR=${PRUNE_THR:-2.0}
D=/content/kd; O=/content/kr_$RUN; WS=${WS_SSH:?WS_SSH missing (vm.env)}
EVAL=${EVAL:-"7000 20000 $STEPS"}
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
LOG=/content/kai_chain_$RUN.log
{
  t0=$(date +%s); el() { echo "[$1 $(( $(date +%s) - t0 ))s]"; }
  bash /content/kai_code/colab/setup_vm.sh
  # status file pushed to the workstation every 2 min ($WS:kai/status_$RUN.txt): monitoring without a live exec connection
  nohup bash /content/kai_code/colab/kai_status.sh $RUN 120 > /dev/null 2>&1 &
  mkdir -p $D
  for g in L0 L1; do
    [ -d $D/images/${g}C ] && continue
    rclone copy gk:work/kai/views_$g.tar /content/ -q --multi-thread-streams 8 2>&1 | grep -v client_id
    [ -s /content/views_$g.tar ] || { echo "views_$g not on Drive, rsync from the workstation"; rsync -a $WS:kai/views_$g.tar /content/; }
    tar xf /content/views_$g.tar -C $D && rm /content/views_$g.tar
  done
  for av in ${ADD_VIEWS:-}; do  # extra frames' images (densification); Drive gk:work/kai/ first, else the workstation
    [ -f $D/.added_${av%.tar} ] && continue
    rclone copy gk:work/kai/$av /content/ -q --multi-thread-streams 8 2>&1 | grep -v client_id
    [ -s /content/$av ] || rsync -a $WS:kai/$av /content/
    tar xf /content/$av -C $D && rm /content/$av && touch $D/.added_${av%.tar}
  done
  if [ -n "${INIT_DRIVE:-}" ] && [ ! -s /content/kai_init.pt ]; then  # checkpoint to continue from (Drive path)
    rclone copyto "gk:$INIT_DRIVE" /content/kai_init.pt -q 2>&1 | grep -v client_id
  fi
  rm -f $D/scene.json $D/points.npy $D/room.json $D/masks_train.tar $D/old_cams.npz $D/xform.json
  rclone copy gk:work/kai/train_$DR $D -q 2>&1 | grep -v client_id
  [ -s $D/masks_train.tar ] && [ -s $D/scene.json ] || { echo "train_$DR not on Drive, rsync from the workstation"; rsync -a $WS:kai/train_$DR/ $D/; }
  cd $D && rm -rf masks_train && tar xf masks_train.tar && rm masks_train.tar
  echo "images $(find $D/images -name '*.jpg' | wc -l), masks $(find $D/masks_train -name '*.png' | wc -l)"; el data
  [ -s /content/kai_init.pt ] && [ -n "${INIT_DRIVE:-}" ] && export TOYO_INIT_CKPT=${TOYO_INIT_CKPT:-/content/kai_init.pt}
  [ -s $D/xform.json ] && export TOYO_XFORM_IN=${TOYO_XFORM_IN:-$D/xform.json}
  echo "init ckpt: ${TOYO_INIT_CKPT:-none}, xform in: ${TOYO_XFORM_IN:-none}"
  if [ "${TRAINER:-gsplat}" = spirula ]; then
    # Spirula Studio (full resolution, streams images from disk), then its PLY -> gsplat ckpt in our training coords
    B=/content/spirula/src/build_vulkan/spirula
    mkdir -p /etc/vulkan/icd.d
    echo '{"file_format_version":"1.0.1","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0","api_version":"1.4.312"}}' > /etc/vulkan/icd.d/nvidia_icd.json
    export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-} XDG_RUNTIME_DIR=/tmp
    if [ ! -x $B ]; then  # reuse a cached build from Drive (the build takes ~20 min), else build and cache it
      rclone copy gk:work/kai/spirula_build.tar /content/ -q 2>&1 | grep -v client_id
      if [ -s /content/spirula_build.tar ]; then
        apt-get -qq update >/dev/null; apt-get -qq install -y libvulkan1 >/dev/null 2>&1
        mkdir -p /content/spirula/src && tar xf /content/spirula_build.tar -C /content/spirula/src && rm /content/spirula_build.tar; echo "spirula from Drive cache"
      fi
      [ -x $B ] && $B --help >/dev/null 2>&1 || { bash /content/kai_code/colab/spirula_build.sh || { echo SPIRULA_BUILD_FAILED; exit 1; }
        (cd /content/spirula/src && tar cf /content/spirula_build.tar --exclude='*.o' --exclude='CMakeFiles' --exclude='*.a' build_vulkan/spirula $(cd /content/spirula/src && find build_vulkan -maxdepth 1 -name '*.so*') 2>/dev/null && rclone copy /content/spirula_build.tar gk:work/kai/ -q 2>&1 | grep -v client_id; rm -f /content/spirula_build.tar) & }
    fi
    tail -1 /content/spirula/build.log 2>/dev/null; el build
    cd /content/kai_code && python scripts/to_nerfstudio.py $D $D --mask_prefix masks_train/
    mkdir -p $O/ckpts
    # resumable: checkpoints every ${SP_SAVE:-500} steps, synced to Drive every 5 min; a restart resumes from Drive
    RES=""
    if [ ! -d $D/outputs/run ] && rclone lsf gk:work/kai/out_$RUN/sp_run/ 2>/dev/null | grep -q .; then
      mkdir -p $D/outputs/run && rclone copy gk:work/kai/out_$RUN/sp_run $D/outputs/run -q --transfers 8 2>&1 | grep -v client_id
    fi
    # save-only-latest keeps the resumable checkpoint as outputs/run/run.tar (no step-* folders)
    { [ -s $D/outputs/run/run.tar ] || [ -n "$(find $D/outputs/run -maxdepth 1 -name 'step-*' 2>/dev/null | head -1)" ]; } \
      && RES="--resume $D/outputs/run" && echo "resuming: $(ls $D/outputs/run | tr '\n' ' ')"
    ( while sleep 300; do [ -d $D/outputs/run ] && rclone sync $D/outputs/run gk:work/kai/out_$RUN/sp_run -q --transfers 8 2>&1 | grep -v client_id; done ) & SYNC=$!
    nohup python3 /content/kai_code/colab/kai_spguard.py $D 180 > /content/kai_spguard.log 2>&1 &  # in case it lingers after training
    nohup bash /content/kai_code/colab/kai_midcheck_ply.sh $RUN > /content/kai_midcheck.log 2>&1 &  # holdout subset per checkpoint
    $B train 3dgs --data $D --data-format nerfstudio --output-dir-prefix $D/outputs --output-dir-name run \
       --num-iterations $STEPS --cap-max $CAP --mask-mode ignore --scene-center none \
       --background-transparency-suppression random --steps-per-save ${SP_SAVE:-500} --disable-viewer 1 --keep-viewer-alive 0 $RES ${SP_EXTRA:-} --lang en 2>&1 | tr '\r' '\n' | grep -vE "^\s*$" \
       | awk 'NR%20==1 || /rror|nan|NaN|aved|xport|one|ailed|emory/ {print; fflush()}' > /content/kai_train_$RUN.log
    echo "TRAIN_RC=${PIPESTATUS[0]}"; kill $SYNC 2>/dev/null; tail -3 /content/kai_train_$RUN.log; el train
    PLY=$D/outputs/run/run.ply; [ -f $PLY ] || PLY=$(find $D/outputs -name "*.ply" -size +10M | sort | tail -1)
    [ -n "$PLY" ] && [ -s "$PLY" ] || { echo "NO_PLY: training wrote no PLY; stopping"; echo CHAIN_DONE; exit 1; }
    cp $PLY $O/spirula.ply; cp $D/outputs/run/*.json $O/ 2>/dev/null
    cd /content/kai_code/colab
    python eval_ply.py $O/spirula.ply $D/holdout.json $D $O/eval_holdout.json --save_dir $O/holdout_cmp
    if [ -n "${CMP_RUN:-}" ]; then  # the same holdout with an earlier gsplat run's pruned PLY (training coords)
      rclone copy gk:work/kai/out_$CMP_RUN/prune/pruned_${THR}.ply /content/cmp_$CMP_RUN/ -q 2>&1 | grep -v client_id
      rclone copy gk:work/kai/out_$CMP_RUN/toyo_transform.json /content/cmp_$CMP_RUN/ -q 2>&1 | grep -v client_id
      python3 -c "import json,sys; json.dump({'T': json.load(open(sys.argv[1]))['transform']}, open(sys.argv[2],'w'))" /content/cmp_$CMP_RUN/toyo_transform.json /content/cmp_$CMP_RUN/xf.json
      python eval_ply.py /content/cmp_$CMP_RUN/pruned_${THR}.ply $D/holdout.json $D $O/eval_holdout_$CMP_RUN.json --xform /content/cmp_$CMP_RUN/xf.json --save_dir $O/holdout_cmp_$CMP_RUN
    fi
    python ply_to_ckpt.py $O/spirula.ply $D $O/ckpts/ckpt_${STEPS}_rank0.pt $O/toyo_transform.json --step $STEPS; el eval
  else
    cd /content/kai_code/colab/ref && TOYO_NORM=scale TOYO_XFORM_OUT=$O/toyo_transform.json TOYO_MAX_SCALE_M=${MAXS:-0.4} \
      python simple_trainer.py mcmc --data_dir $D --data_factor ${FACTOR:-2} --result_dir $O --disable_viewer --disable_video \
      --max_steps $STEPS --eval_steps $EVAL --save_steps ${SAVE:-$STEPS} --save_ply --ply_steps $STEPS --antialiased \
      --strategy.cap-max $CAP --visible_adam ${EXTRA:-} > /content/kai_train_$RUN.log 2>&1
    echo "TRAIN_RC=$?"; tail -3 /content/kai_train_$RUN.log; ls $O/stats; el train
  fi
  CK0=$(ls -t $O/ckpts/ckpt_*_rank0.pt | head -1)
  cd /content/kai_code/colab && python prune_splats.py $D $CK0 $O/prune --thr ${PRUNE_LIST:-1,$THR,4}; el prune
  python - "$CK0" "$O/toyo_transform.json" "$O/prune/importance.pt" "$THR" "$O/ckpt_scene_pruned.pt" <<'PY'
import json, sys, numpy as np, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False); T = np.array(json.load(open(sys.argv[2]))["transform"])
s = float(np.cbrt(np.linalg.det(T[:3, :3]))); c = (-T[:3, 3] / s).tolist()
keep = torch.load(sys.argv[3])["max"] >= float(sys.argv[4])
import os
rp = os.path.join(os.path.dirname(os.path.dirname(sys.argv[5])), "kd", "room.json")
if os.path.exists(rp):  # privacy: drop Gaussians inside the excluded room (box in scene coords; ckpt is in training coords)
    room = json.load(open(rp)); o = np.array(room["origin"]); A = np.stack([room["u"], room["v"], room["z"]])
    xs = ck["splats"]["means"].numpy().astype(np.float64) / s + np.array(c)
    loc = (xs - o) @ A.T
    lo = np.array([room["u_range"][0], room["v_range"][0], room["z_range"][0]]); hi = np.array([room["u_range"][1], room["v_range"][1], room["z_range"][1]])
    inside = torch.from_numpy(np.all((loc >= lo) & (loc <= hi), axis=1))
    print("room exclusion: dropped", int((keep & inside).sum()), "Gaussians inside the room box")
    keep &= ~inside
torch.save({"step": ck["step"], "splats": {k: v[keep] for k, v in ck["splats"].items()}, "norm": {"c": c, "s": s}}, sys.argv[5])
print("pruned ckpt kept", int(keep.sum()), "of", int(keep.numel()))
PY
  python render_path.py $D $O/ckpt_scene_pruned.pt $O/flythrough.mp4 --view ${PATH_VIEW:-L0D} --frames_dir $O/stills
  python render_path.py $D $O/ckpt_scene_pruned.pt $O/flythrough_offpath.mp4 --view ${PATH_VIEW:-L0D} --offset_m 0.5 --yaw_deg 25 --sub 6
  el render
  for i in 1 2 3 4 5; do  # rrsync on the workstation allows one transfer at a time (the status pusher may hold it)
    rsync -a --exclude ckpts --exclude 'ckpt_scene*.pt' --exclude 'prune/importance.pt' --exclude 'ply' $O/ $WS:kai/out_$RUN/ && { echo PUSHED_WS; break; }; sleep 30; done
  rclone copy $O gk:work/kai/out_$RUN --transfers 8 -q --exclude 'ckpt_scene*.pt' 2>&1 | grep -v client_id; echo PUSHED_DRIVE; el push
} > $LOG 2>&1
echo CHAIN_DONE >> $LOG
