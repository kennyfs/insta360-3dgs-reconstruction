#!/usr/bin/env python3
"""Split a 3DGS PLY into K compact parts of about equal size (for per-file size limits, e.g. 25 MB on Cloudflare
Pages, and for loading parts on demand in the viewer).
k-d split: cut at the count median along the longest extent, recursively, so the parts are boxes also in a branching
building. The viewer sorts the splats of all loaded parts together, so any partition renders the same.
Usage: ply_split.py IN.ply K OUT_PREFIX
  -> OUT_PREFIX_0.ply ... OUT_PREFIX_{K-1}.ply (then ply2spz.mjs each part)
  -> OUT_PREFIX.json: [{"n": count, "min": [x,y,z], "max": [x,y,z]}, ...] in the PLY's coordinates
     (0.5-99.5 percentile box, so a few floaters do not inflate it).
"""
import json
import re
import sys

import numpy as np

src, k, prefix = sys.argv[1], int(sys.argv[2]), sys.argv[3]
raw = open(src, "rb").read()
end = raw.index(b"end_header\n") + len(b"end_header\n")
hdr = raw[:end].decode()
props = [l.split()[-1] for l in hdr.splitlines() if l.startswith("property")]
assert all(l.split()[1] == "float" for l in hdr.splitlines() if l.startswith("property")), "expects float properties"
n = int([l for l in hdr.splitlines() if l.startswith("element vertex")][0].split()[-1])
d = np.frombuffer(raw[end:], dtype=np.float32, count=n * len(props)).reshape(n, len(props))
xyz = d[:, [props.index(c) for c in "xyz"]]


def split(idx, k):
    if k <= 1:
        return [idx]
    lo, hi = np.percentile(xyz[idx], [1, 99], axis=0)
    ax = int(np.argmax(hi - lo))
    order = idx[np.argsort(xyz[idx, ax], kind="stable")]
    kl = k // 2
    cut = len(order) * kl // k
    return split(order[:cut], kl) + split(order[cut:], k - kl)


meta = []
for i, idx in enumerate(split(np.arange(n), k)):
    part = d[np.sort(idx)]
    out = f"{prefix}_{i}.ply"
    open(out, "wb").write(re.sub(r"element vertex \d+\n", f"element vertex {len(part)}\n", hdr).encode() + part.tobytes())
    lo, hi = np.percentile(xyz[idx], [0.5, 99.5], axis=0)
    meta.append({"n": int(len(part)), "min": [round(float(v), 3) for v in lo], "max": [round(float(v), 3) for v in hi]})
    print(f"{out}: {len(part)} gaussians, box {meta[-1]['min']} .. {meta[-1]['max']}")
assert sum(m["n"] for m in meta) == n
json.dump(meta, open(prefix + ".json", "w"))
