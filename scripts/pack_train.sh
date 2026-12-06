#!/usr/bin/env bash
# Pack one training scene for Colab (spirula_chain.sh): scene.json, points.npy, and exactly the images, training masks and
# vote masks its frames use, as NAME_data.tar; upload to Drive work/train/ and delete the local tar after a size check.
# Usage: pack_train.sh SCENE_DIR ROOT NAME   (ROOT holds images/, masks_train/, masks_vote/)
set -euo pipefail
cd "$(dirname "$0")/.." && . ./env.sh
SC=$1; ROOT=$2; NAME=$3; OUT=$XFER/train; mkdir -p $OUT
L=$OUT/${NAME}_list.txt
python3 - "$SC" "$ROOT" > $L <<'PY'
import json, os, sys
sc, root = sys.argv[1], sys.argv[2]; miss = 0
for f in json.load(open(os.path.join(sc, "scene.json")))["frames"]:
    for p in (f"images/{f['image']}", f"masks_train/{f['mask']}", f"masks_vote/{f['mask']}"):
        if os.path.exists(os.path.join(root, p)): print(p)
        else: miss += 1
print(f"missing files: {miss}", file=sys.stderr)
PY
echo "$(wc -l < $L) files"
S=$(mktemp -d -p $OUT); cp -L $SC/scene.json $SC/points.npy $S/
tar cf $OUT/${NAME}_data.tar -C $ROOT -T $L -C $S scene.json points.npy; rm -rf $S
ls -la $OUT/${NAME}_data.tar
t=$(date +%s); rclone copy $OUT/${NAME}_data.tar ${GD:-gd:}work/train/ --drive-chunk-size 128M --transfers 1 -q 2>&1 | grep -v client_id || true
r=$(rclone lsl ${GD:-gd:}work/train/${NAME}_data.tar 2>/dev/null | grep -v client_id | awk '{print $1}'); l=$(stat -c %s $OUT/${NAME}_data.tar)
echo "upload $(( $(date +%s)-t ))s, local $l drive $r"
[ "$r" = "$l" ] && rm -f $OUT/${NAME}_data.tar && echo "PACK_OK ${GD:-gd:}work/train/${NAME}_data.tar"
