#!/usr/bin/env bash
# Person detection for any image set on the workstation (env SITE: pulls xfer SITE/SITE_images.tar, or DRIVE_TAR from Drive) on Colab: YOLO11l-seg + CLIP (person_masks2 detect), then ViT-L-14/v2 rescoring (adds p_max).
# Safe on a VM shared with the Kaigake session (own venv, own paths). Pushes SITE_inst.tar to xfer SITE/. Log: /content/${SITE}_detect.log
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
WS=${WS_SSH:?WS_SSH missing (vm.env)}; SITE=${SITE:?}; R=/content/$SITE
{
  export T=/content
  bash /content/code/colab/setup_vm.sh
  # detection deps go into a venv over the system packages, so a VM shared with the other site keeps its Python intact
  # (Colab's Python has no ensurepip: make the venv without pip and use the system pip from inside it)
  [ -f /content/toyo_venv/.ok ] || { rm -rf /content/toyo_venv && python -m venv --system-site-packages --without-pip /content/toyo_venv \
    && /content/toyo_venv/bin/python -m pip install -q ultralytics open_clip_torch 2>&1 | tail -1 \
    && /content/toyo_venv/bin/python -c "import ultralytics, open_clip" && touch /content/toyo_venv/.ok; }
  [ -f /content/toyo_venv/.ok ] || { echo VENV_FAILED; exit 1; }
  mkdir -p /content/models && [ -f /content/models/yolo11l-seg.pt ] || curl -fsSL -o /content/models/yolo11l-seg.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11l-seg.pt
  PY=/content/toyo_venv/bin/python
  s=$(date +%s)
  # images: DRIVE_TAR (rclone path, faster for big sets) or xfer SITE/SITE_images.tar on the workstation
  if [ -n "$DRIVE_TAR" ]; then
    mkdir -p $R && [ -d $R/images ] || { rclone copy "$DRIVE_TAR" /content/ --drive-chunk-size 128M -q 2>&1 | grep -v client_id; tar xf /content/$(basename "$DRIVE_TAR") -C $R && rm /content/$(basename "$DRIVE_TAR"); }
  else
    mkdir -p $R && [ -d $R/images ] || { rsync -a $WS:$SITE/${SITE}_images.tar /content/ && tar xf /content/${SITE}_images.tar -C $R && rm /content/${SITE}_images.tar; }
  fi
  echo "[pull+untar $(( $(date +%s)-s ))s] images $(find $R/images -name '*.jpg' | wc -l)"
  s=$(date +%s); $PY /content/code/scripts/person_masks2.py $R --mode detect --batch 16 || echo DETECT_FAILED
  echo "[detect $(( $(date +%s)-s ))s]"
  s=$(date +%s); cd /content/code && $PY scripts/rescore_people.py $R || echo RESCORE_FAILED
  echo "[rescore $(( $(date +%s)-s ))s]"
  cd $R && tar cf /content/${SITE}_inst.tar inst && rsync -a /content/${SITE}_inst.tar $WS:$SITE/ && echo pushed_ws
} > /content/${SITE}_detect.log 2>&1
echo DETECT_DONE >> /content/${SITE}_detect.log
