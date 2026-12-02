#!/usr/bin/env python3
"""Map a 3DGS PLY from training coords back to scene coords.
Training coords = T @ scene coords with T = [[s*I, -s*c], [0, 1]] (translate + uniform scale only; see
colab/ref/datasets/colmap.py TOYO_NORM=scale). So: xyz -> xyz/s + c, log-scales -> log-scales - log(s).
Rotations (quats) and SH coefficients are unchanged because the axes are not rotated.
Usage: ply_unnormalize.py IN.ply toyo_transform.json OUT.ply [KEEP.pt]
  KEEP.pt: optional bool tensor (len = #gaussians, same order as the PLY), e.g. keep_<frac>.pt from colab/person_vote.py.
"""
import json
import re
import sys

import numpy as np

src, xf, dst = sys.argv[1:4]
keep_path = sys.argv[4] if len(sys.argv) > 4 else None
T = np.array(json.load(open(xf))["transform"], dtype=np.float64)
s = float(np.cbrt(np.linalg.det(T[:3, :3])))
if not np.allclose(T[:3, :3], s * np.eye(3), atol=1e-9):
    sys.exit("transform has a rotation part; this script only handles translate + uniform scale")
c = -T[:3, 3] / s
raw = open(src, "rb").read()
end = raw.index(b"end_header\n") + len(b"end_header\n")
hdr = raw[:end].decode()
props = [l.split()[-1] for l in hdr.splitlines() if l.startswith("property")]
assert all(l.split()[1] == "float" for l in hdr.splitlines() if l.startswith("property")), "expects float properties"
n = int([l for l in hdr.splitlines() if l.startswith("element vertex")][0].split()[-1])
d = np.frombuffer(raw[end:], dtype=np.float32, count=n * len(props)).reshape(n, len(props)).copy()
ix = [props.index(k) for k in ("x", "y", "z")]
d[:, ix] = d[:, ix] / s + c
for k in ("scale_0", "scale_1", "scale_2"):
    d[:, props.index(k)] -= np.log(s)
if keep_path:
    import torch
    keep = torch.load(keep_path).numpy().astype(bool)
    assert keep.shape == (n,), f"keep mask has {keep.shape}, PLY has {n} gaussians"
    d = d[keep]
    hdr = re.sub(r"element vertex \d+\n", f"element vertex {len(d)}\n", hdr)  # Spirula zero-pads the count
    print(f"kept {len(d)} of {n}")
    n = len(d)
open(dst, "wb").write(hdr.encode() + d.astype(np.float32).tobytes())
print(f"{n} gaussians, s={s:.5f}, c={np.round(c, 3).tolist()} -> {dst}")
