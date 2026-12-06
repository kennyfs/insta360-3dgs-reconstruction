#!/usr/bin/env bash
# C2: per-part compact retraining at the corrected placements (colab/m2_compact.py), one part after another.
# Inputs on Drive ${GD:-gd:}work/c2/in/: c2.json (config, merged frame, sim3 = I), <part>.ply (start, merged frame),
# <part>_scene.json (cameras, merged frame), <part>.args (m2_compact arguments). Data tars from ${GD:-gd:}work/train/.
# Env: PARTS ("e1d g2d"), PREFETCH (parts whose data to fetch only), TAG (output name, default c2). Log /content/c2_TAG.log; results ${GD:-gd:}work/c2/out_TAG/, ws train/out_c2_TAG/.
set -a; . /content/code/vm.env; set +a
TAG=${TAG:-c2}; O=/content/c2/out_$TAG; I=/content/c2/in
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
q() { grep -v client_id; }
{ bash /content/code/colab/setup_vm.sh
  mkdir -p $I $O; rclone copy ${GD:-gd:}work/c2/in/ $I/ -q 2>&1 | q; ls $I
  declare -A TAR=([f1d]=f1d [e1d]=e1d [g2d]=g2d [x1sky2]=x1nd [m0c08]=m0d)
  for p in $PARTS $PREFETCH; do t=${TAR[$p]}; D=/content/d_$t
    [ -f $D/scene.json ] || { mkdir -p $D && rclone copy ${GD:-gd:}work/train/${t}_data.tar /content/ --drive-chunk-size 128M -q 2>&1 | q
                              tar xf /content/${t}_data.tar -C $D && rm /content/${t}_data.tar && echo "data $t ok"; }
    if [ $t = x1nd ] && [ ! -f $D/masks_seg/_sheet.jpg ]; then python -c "import transformers" 2>/dev/null || pip install -q transformers
      python /content/code/colab/sky_masks.py $D --out masks_seg --min_prob 0.8 --erode 12 || exit 1; fi
    C=/content/c2/d_$p; mkdir -p $C; for s in $D/*; do [ "$(basename $s)" = scene.json ] || ln -sfn $s $C/; done
    [ -f $I/${p}_scene.json ] && cp $I/${p}_scene.json $C/scene.json
  done
  cd /content/code
  for p in $PARTS; do
    echo "=== $p $(date +%H:%M)"; python colab/m2_compact.py $I/c2.json $p $O $(cat $I/$p.args) 2>&1 | grep --line-buffered -v Warning
    rclone copy $O ${GD:-gd:}work/c2/out_$TAG/ -q 2>&1 | q; rsync -a $O/ $WS_SSH:train/out_c2_$TAG/ && echo "pushed $p"
  done
  echo C2_DONE
} > /content/c2_$TAG.log 2>&1
