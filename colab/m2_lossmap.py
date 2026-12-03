#!/usr/bin/env python3
"""Where a fine-tune changed each part: opacity x area before (START.ply) and after (TUNED.ply), per part and size class.
Both PLYs are traced to their parts by position (means must be unchanged, as in carve / opacity-only tuning).
Usage: m2_lossmap.py CONFIG.json START.ply TUNED.ply  -> table on stdout
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, transform_gaussians  # noqa: E402
P = json.load(open(sys.argv[1]))["parts"]; names = [p["name"] for p in P]
key = lambda M: np.round(M.astype(np.float64) * 1e4).astype(np.int64) @ np.array([1, 1 << 21, 1 << 42], np.int64)
src_k, src_p = [], []
for k, p in enumerate(P):
    src_k.append(key(transform_gaussians(read_ply(p["ply"])[2], p["sim3"])[:, 0:3])); src_p.append(np.full(len(src_k[-1]), k))
src_k = np.concatenate(src_k); src_p = np.concatenate(src_p); o = np.argsort(src_k); src_k, src_p = src_k[o], src_p[o]
S = read_ply(sys.argv[2])[2]; T = read_ply(sys.argv[3])[2]
ks, kt = key(S[:, :3]), key(T[:, :3])
pid = src_p[np.clip(np.searchsorted(src_k, ks), 0, len(src_k) - 1)]
os_ = np.argsort(kt); j = np.clip(np.searchsorted(kt[os_], ks), 0, len(kt) - 1); hit = kt[os_][j] == ks
op_s = 1 / (1 + np.exp(-S[:, 51])); op_t = np.zeros(len(S)); op_t[hit] = 1 / (1 + np.exp(-T[os_[j[hit]], 51]))
sc = np.exp(S[:, 52:55]); area = np.sort(sc, 1)[:, 1:].prod(1); mx = sc.max(1)
bins = [("<0.3m", mx < 0.3), ("0.3-1m", (mx >= 0.3) & (mx < 1)), (">1m", mx >= 1)]
print(f"{'part':8s} {'size':7s} {'n':>8s} {'pruned':>8s} {'op*area before':>15s} {'after':>10s} {'kept %':>7s} {'mean op before->after':>22s}")
for k, nm in enumerate(names):
    for bn, b in bins:
        m = (pid == k) & b
        if not m.any(): continue
        w0 = (op_s * area)[m].sum(); w1 = (op_t * area)[m].sum()
        print(f"{nm:8s} {bn:7s} {m.sum():8d} {(~hit & m).sum():8d} {w0:15.1f} {w1:10.1f} {100 * w1 / max(w0, 1e-9):7.1f} "
              f"{op_s[m].mean():10.3f} -> {op_t[m].mean():.3f}")
