#!/usr/bin/env bash
# Export one M1 part model to a training scene: gravity transform x metric scale -> scene.json/points.npy in $XFER/m1/scene_NAME
# Usage: [ROOT=$T/m1] m1_export.sh NAME MODEL_DIR GRAVITY_JSON SCALE [EXPORT_ARGS...]  (ROOT holds images/ and masks/)
set -euo pipefail
cd "$(dirname "$0")/.." && . ./env.sh
NAME=$1; MODEL=$2; GRAV=$3; S=$4; shift 4
O=$XFER/m1/scene_$NAME; mkdir -p "$O"
python3 - "$GRAV" "$S" "$O/transform.json" <<'PY'
import json, sys, numpy as np
T = np.array(json.load(open(sys.argv[1]))["T"]); s = float(sys.argv[2])
T[:3, :] *= s
json.dump({"T": T.tolist(), "scale": s}, open(sys.argv[3], "w"))
PY
OMP_NUM_THREADS=8 python scripts/export_scene.py "$MODEL" "${ROOT:-$T/m1}" "$O" --transform "$O/transform.json" "$@"
OMP_NUM_THREADS=8 python scripts/sfm_check.py "$MODEL" "$O/transform.json" "$O/check.png" | tee "$O/check.log"
