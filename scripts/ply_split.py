#!/usr/bin/env python3
"""Split a 3DGS PLY into K parts of equal size along its longest extent (for per-file size limits,
e.g. 25 MB on Cloudflare Pages). The viewer loads all parts of a scene ("urls" in scenes.json) and sorts them together,
so any partition renders the same; a spatial one keeps the door open for loading parts on demand.
Usage: ply_split.py IN.ply K OUT_PREFIX   -> OUT_PREFIX_0.ply ... (then ply2spz.mjs each part)
"""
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
lo, hi = np.percentile(xyz, [1, 99], axis=0)
ax = int(np.argmax(hi - lo))
order = np.argsort(xyz[:, ax], kind="stable")
for i, idx in enumerate(np.array_split(order, k)):
    part = d[np.sort(idx)]
    out = f"{prefix}_{i}.ply"
    open(out, "wb").write(hdr.replace(f"element vertex {n}\n", f"element vertex {len(part)}\n").encode() + part.tobytes())
    print(f"{out}: {len(part)} gaussians, {'xyz'[ax]} in [{xyz[idx, ax].min():.2f}, {xyz[idx, ax].max():.2f}]")
