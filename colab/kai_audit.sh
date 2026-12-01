#!/usr/bin/env bash
# Colab: privacy audit renders from the pruned, room-excluded checkpoint of run $RUN (default v1).
# Looks sideways from the corridor at the excluded room (both sides, plus a closer pass), and around the adjacent room.
# Then runs the people audit (YOLO + CLIP) on all stills, including the fly-through stills.
# Outputs: /content/kr_$RUN/audit/{*.mp4, <name>/still_*.jpg, people/} -> $WS_SSH:kai/out_$RUN/audit/. Log: /content/kai_audit_$RUN.log
set -uo pipefail
RUN=${RUN:-v1}; D=/content/kd; O=/content/kr_$RUN; A=$O/audit; WS=${WS_SSH:?WS_SSH missing (vm.env)}
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
{
  mkdir -p $A; cd /content/kai_code/colab
  CK=$O/ckpt_scene_pruned.pt
  r() { n=$1; shift; python render_path.py $D $CK $A/$n.mp4 --view ${PATH_VIEW:-L0D} --frames_dir $A/$n --sub 4 --still_every 8 "$@" 2>&1 | tail -1; }
  r room_left   --frange ${ROOM_FRANGE:-5856-6336} --yaw_deg -90
  r room_right  --frange ${ROOM_FRANGE:-5856-6336} --yaw_deg 90
  r room_left_close  --frange ${ROOM_FRANGE:-5856-6336} --yaw_deg -90 --offset_m -0.7
  r room_right_close --frange ${ROOM_FRANGE:-5856-6336} --yaw_deg 90 --offset_m 0.7
  r room_left_45  --frange ${ROOM_FRANGE:-5856-6336} --yaw_deg -45
  r room_left_135 --frange ${ROOM_FRANGE:-5856-6336} --yaw_deg -135
  for y in 0 90 180 270; do r adj_$y --frange ${ADJ_FRANGE:-6288-6864} --yaw_deg $y; done
  echo "stills: $(find $A -name 'still_*.jpg' | wc -l)"
  python -c "import ultralytics, open_clip" 2>/dev/null || pip install -q ultralytics open_clip_torch 2>&1 | tail -1
  mkdir -p /content/models; [ -f /content/models/yolo11l-seg.pt ] || curl -fsSL -o /content/models/yolo11l-seg.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11l-seg.pt
  mkdir -p $A/all && for d in $A/room_* $A/adj_* ; do [ -d $d ] && for f in $d/still_*.jpg; do ln -sf $f $A/all/$(basename $d)_$(basename $f); done; done
  for f in $O/stills/still_*.jpg; do ln -sf $f $A/all/fly_$(basename $f); done
  cd /content/kai_code && T=/content python scripts/audit_people.py $A/all $A/people --conf 0.25 --p_real 0.0 2>&1 | tail -3
  rsync -a --exclude all $A/ $WS:kai/out_$RUN/audit/ && echo PUSHED_AUDIT
} > /content/kai_audit_$RUN.log 2>&1
echo AUDIT_DONE >> /content/kai_audit_$RUN.log
