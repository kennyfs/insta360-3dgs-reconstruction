#!/usr/bin/env python3
"""Hard keep/drop decisions taken from an opacity-only tune, applied to its start (no half-faded Gaussians).

A Gaussian counts as rejected by the tune when the tune pruned it or left it below --ratio of its start opacity.
Modes (all write merged-frame PLYs at start opacity):
  all     drop every rejected Gaussian
  big     drop only rejected Gaussians larger than --big (m); every compact one keeps its start opacity
  nobig   only part --part, without its Gaussians larger than --big (is the part's look carried by its huge ones?)
Usage: m2_surgery.py CONFIG.json START.ply TUNED.ply MODE OUT.ply [--ratio 0.3] [--big 1.0] [--part f1d]
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, write_ply, transform_gaussians  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("start"); ap.add_argument("tuned")
ap.add_argument("mode", choices=["all", "big", "nobig"]); ap.add_argument("out")
ap.add_argument("--ratio", type=float, default=0.3); ap.add_argument("--big", type=float, default=1.0); ap.add_argument("--part", default="f1d")
a = ap.parse_args()
P = json.load(open(a.config))["parts"]; names = [p["name"] for p in P]
key = lambda M: np.round(M.astype(np.float64) * 1e4).astype(np.int64) @ np.array([1, 1 << 21, 1 << 42], np.int64)
src_k, src_p = [], []
for k, p in enumerate(P):
    src_k.append(key(transform_gaussians(read_ply(p["ply"])[2], p["sim3"])[:, 0:3])); src_p.append(np.full(len(src_k[-1]), k))
src_k = np.concatenate(src_k); src_p = np.concatenate(src_p); o = np.argsort(src_k); src_k, src_p = src_k[o], src_p[o]
hd, _, S = read_ply(a.start); T = read_ply(a.tuned)[2]
ks, kt = key(S[:, :3]), key(T[:, :3])
pid = src_p[np.clip(np.searchsorted(src_k, ks), 0, len(src_k) - 1)]
ot = np.argsort(kt); j = np.clip(np.searchsorted(kt[ot], ks), 0, len(kt) - 1); hit = kt[ot][j] == ks
sig = lambda x: 1 / (1 + np.exp(-x))
op_s = sig(S[:, 51]); op_t = np.zeros(len(S)); op_t[hit] = sig(T[ot[j[hit]], 51])
rej = op_t < a.ratio * op_s; big = np.exp(S[:, 52:55]).max(1) > a.big
for k, nm in enumerate(names):
    m = pid == k
    print(nm, "rejected compact", int((rej & ~big & m).sum()), "of", int((~big & m).sum()),
          "| of those already < 0.005 at start", int((rej & ~big & m & (op_s < 0.005)).sum()),
          "| rejected big", int((rej & big & m).sum()), "of", int((big & m).sum()), flush=True)
if a.mode == "all": keep = ~rej
elif a.mode == "big": keep = ~(rej & big)
else: keep = (pid == names.index(a.part)) & ~big
print("keep", int(keep.sum()), "of", len(S), flush=True)
write_ply(a.out, hd, S[keep])
