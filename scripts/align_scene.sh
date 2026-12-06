#!/usr/bin/env bash
# Alignment review scene: every part of a merge config, uncarved, in the merged frame, one SPZ chunk per part, installed in
# the test viewer as scene ID (each chunk = one part, so a viewer can toggle or tint them; parts[i].part names it).
# Usage: scripts/align_scene.sh CONFIG.json ID "NAME" [VIEWER]   (CPU; viewer pose/waypoints copied from toyo_all2)
# A config's part may carry "ply_merged" (already in the merged frame, e.g. m2_warp output) instead of ply + sim3.
set -euo pipefail
source "$(dirname "$0")/../env.sh"  # T: work dir
CFG=$1; ID=$2; NAME=$3; V=${4:-$T/viewer}
W=$T/align/scene_$ID; mkdir -p "$W" "$V/scenes"
cd "$REPO"
python3 - "$CFG" "$W" <<'PY'
import json, os, sys
import numpy as np
sys.path.insert(0, "scripts"); from gs_xform import read_ply, write_ply, transform_gaussians
cfg, w = json.load(open(sys.argv[1])), sys.argv[2]; box = []
for p in cfg["parts"]:
    hd, _, A = read_ply(p["ply"]); A = transform_gaussians(A, p["sim3"])
    write_ply(os.path.join(w, p["name"] + ".ply"), hd, A)
    box.append({"part": p["name"], "n": len(A), "min": A[:, :3].min(0).tolist(), "max": A[:, :3].max(0).tolist()})
    print(p["name"], len(A), flush=True)
json.dump(box, open(os.path.join(w, "part.json"), "w"))
PY
for f in "$W"/*.ply; do n=$(basename "$f" .ply); (cd $ENVD/tools/spz && node ply2spz.mjs "$f" "$V/scenes/${ID}_$n.spz"); rm -f "$f"; done
python3 - "$V/scenes.json" "$W/part.json" "$ID" "$NAME" "$V" <<'PY'
import json, os, sys
import numpy as np
p, pj, sid, name, v = sys.argv[1:6]
cur = json.load(open(p)); base = [c for c in cur if c["id"] == "toyo_all2"][0]
m = {k: base[k] for k in ("quat", "pos", "start", "waypoints", "bounds", "path_len_m") if k in base}; m.update(id=sid, name=name)
x, y, z, w = m["quat"]
R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
              [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
m["parts"] = []
for b in json.load(open(pj)):
    c = np.array([[b["min"][0] if i == 0 else b["max"][0], b["min"][1] if j == 0 else b["max"][1], b["min"][2] if k == 0 else b["max"][2]]
                  for i in (0, 1) for j in (0, 1) for k in (0, 1)]) @ R.T + np.array(m["pos"])
    f = f"scenes/{sid}_{b['part']}.spz"
    m["parts"].append({"url": f, "part": b["part"], "bytes": os.path.getsize(os.path.join(v, f)), "n": b["n"],
                       "min": c.min(0).round(2).tolist(), "max": c.max(0).round(2).tolist()})
m["bytes"] = sum(q["bytes"] for q in m["parts"])
cur = [c for c in cur if c["id"] != sid] + [m]; json.dump(cur, open(p, "w"), ensure_ascii=False)
print(sid, len(m["parts"]), "parts", round(m["bytes"] / 1e6, 1), "MB")
PY
