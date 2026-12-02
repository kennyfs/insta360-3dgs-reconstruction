#!/usr/bin/env bash
# Viewer files for a Spirula run, on the VM's GPU: spirula.ply minus voted people/floaters (vote/keep_FRAC.pt) -> k-d split
# into parts of at most PART_MAX splats (scripts/ply_split.py) -> PlayCanvas SOG per part (splat-transform; ~15 bytes a
# splat, and better holdout PSNR than SPZ: m0c08 -0.33 dB vs SPZ -0.60 dB) -> /content/r_NAME/sog/{NAME_i.sog, part.json}.
# SOG v2: splat-transform 3.13 writes v3 by default, which Spark 2.4 draws as long streaks (it parses v1/v2 only).
# Env: NAME, FRAC (0.5), PART_MAX (1000000). Called by spirula_chain.sh; can also run alone after it.
set -o pipefail
NAME=${NAME:?}; FRAC=${FRAC:-0.5}; O=/content/r_$NAME; S=$O/sog; mkdir -p $S
export LD_LIBRARY_PATH=/usr/lib64-nvidia:$LD_LIBRARY_PATH XDG_RUNTIME_DIR=/tmp
command -v node >/dev/null || { curl -fsSL https://deb.nodesource.com/setup_22.x | bash - >/dev/null && apt-get -qq install -y nodejs >/dev/null; }
ST=/content/st/node_modules/.bin/splat-transform
[ -x $ST ] || { mkdir -p /content/st && cd /content/st && npm init -y >/dev/null && npm install --silent @playcanvas/splat-transform; }
cd /content/code
echo '{"transform": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}' > $S/identity.json
python scripts/ply_unnormalize.py $O/spirula.ply $S/identity.json $S/scene.ply $O/vote/keep_$FRAC.pt || exit 1
N=$(grep -a -m1 '^element vertex' $S/scene.ply | awk '{print $3}'); PM=${PART_MAX:-1000000}; K=$(( (N + PM - 1) / PM ))
rm -f $S/${NAME}_*.sog $S/part_*.ply
python scripts/ply_split.py $S/scene.ply $K $S/part || exit 1
for i in $(seq 0 $((K - 1))); do $ST -w --sog-version 2 $S/part_$i.ply $S/${NAME}_$i.sog 2>&1 | tail -1 || exit 1; done
rm -f $S/part_*.ply $S/scene.ply $S/identity.json
ls -la $S; echo SOG_PARTS_OK
