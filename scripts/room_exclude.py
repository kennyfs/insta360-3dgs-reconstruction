#!/usr/bin/env python3
"""Exclude a room's interior (e.g. an office in use, seen only through glass) from the reconstruction.
All coordinates are in the exported scene frame (export_scene.py --transform T.json: gravity-aligned, +Z up, scaled).

  probe  MODEL T.json OUT_DIR --t0 S --t1 S [--side_view L1R] [--ref L1C] [--fps 24]
         Local frame of the corridor next to the room: u = path direction over [t0, t1], n = horizontal normal towards
         the side the side view looks at, z = up. Writes probe.png (top-down points, path with time labels, histogram of
         offsets along n) and probe.json (origin, axes, suggested wall offset).
  make   PROBE.json ROOM.json --u U0,U1 --v V0,V1 --z Z0,Z1
         Box in the probe's local frame. V0 should sit just behind the wall plane (wall offset + ~0.05).
  masks  SCENE.json ROOM.json MODEL T.json OUT_DIR [--near_frames 12] [--max_dist 15]
         Flags every image that observes an SfM point inside the box (tracks), plus same-view neighbours within
         --near_frames, plus views not used in SfM whose rig frame is flagged; for flagged images whose camera is
         outside the box, writes OUT_DIR/<view>/<image>.png = projection of the (near-clipped) box, 255 = exclude.
         Fails closed: the whole box footprint is excluded, including the wall's frames and frosted panels.
  points POINTS.npy ROOM.json OUT.npy [--margin 0.05]      drop initial points inside the box
  ply    IN.ply ROOM.json OUT.ply [--margin 0.05]          drop Gaussians whose centre is inside the box
"""
import argparse
import json
import os
import sys

import numpy as np


def box_frame(room):
    o, U, V, Z = (np.array(room[k], float) for k in ("origin", "u", "v", "z"))
    return o, np.stack([U, V, Z])  # local = A (x - o)


def inside(x, room, margin=0.0):
    o, A = box_frame(room)
    loc = (x - o) @ A.T
    lo = np.array([room["u_range"][0], room["v_range"][0], room["z_range"][0]]) - margin
    hi = np.array([room["u_range"][1], room["v_range"][1], room["z_range"][1]]) + margin
    return np.all((loc >= lo) & (loc <= hi), axis=1)


def corners(room):
    o, A = box_frame(room)
    c = np.array([[u, v, z] for u in room["u_range"] for v in room["v_range"] for z in room["z_range"]])
    return c @ A + o  # world


EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]


def project_box(room, w2c, K, W, H, near=0.05):
    """Polygon (Nx2) of the box's image footprint after clipping at the near plane, or None."""
    pc = corners(room) @ w2c[:3, :3].T + w2c[:3, 3]
    pts = [p for p in pc if p[2] > near]
    for i, j in EDGES:
        zi, zj = pc[i, 2], pc[j, 2]
        if (zi - near) * (zj - near) < 0:
            t = (near - zi) / (zj - zi)
            pts.append(pc[i] + t * (pc[j] - pc[i]))
    if len(pts) < 3:
        return None
    pts = np.array(pts)
    fx, fy, cx, cy = K
    uv = np.stack([fx * pts[:, 0] / pts[:, 2] + cx, fy * pts[:, 1] / pts[:, 2] + cy], 1)
    import cv2
    hull = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)
    if hull[:, 0].max() < 0 or hull[:, 1].max() < 0 or hull[:, 0].min() > W or hull[:, 1].min() > H:
        return None
    return hull


def fnum(name):
    return int(name.split("/")[1].split("_")[1].split(".")[0])


def load_model(model, Tpath):
    import pycolmap
    r = pycolmap.Reconstruction(model)
    Tw = np.array(json.load(open(Tpath))["T"])
    s = np.cbrt(np.linalg.det(Tw[:3, :3]))
    return r, Tw, s


def cmd_probe(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r, Tw, s = load_model(a.model, a.T)
    tr = lambda x: x @ Tw[:3, :3].T + Tw[:3, 3]  # noqa: E731
    C, Dside, ts = [], [], []
    for img in r.images.values():
        if not img.has_pose:
            continue
        v = img.name.split("/")[0]
        t = fnum(img.name) / a.fps
        if not (a.t0 <= t <= a.t1):
            continue
        cw = img.cam_from_world()
        R, tt = cw.rotation.matrix(), np.asarray(cw.translation)
        c = tr(-R.T @ tt)
        if v == a.ref:
            C.append(c); ts.append(t)
        if v == a.side_view:
            Dside.append(Tw[:3, :3] @ R.T @ np.array([0, 0, 1.0]))
    C, ts = np.array(C), np.array(ts)
    o = C.mean(0)
    H = C[:, :2] - o[:2]
    u2 = np.linalg.svd(H, full_matrices=False)[2][0]
    if (C[np.argmax(ts), :2] - C[np.argmin(ts), :2]) @ u2 < 0:
        u2 = -u2
    U = np.array([u2[0], u2[1], 0.0]); Z = np.array([0, 0, 1.0])
    N = np.cross(Z, U)
    ds = np.array(Dside).mean(0)
    if ds @ N < 0:
        N = -N
    pts = list(r.points3D.values())
    P = tr(np.array([p.xyz for p in pts]))
    loc = (P - o) @ np.stack([U, N, Z]).T
    hl = np.zeros(len(P), bool)
    if a.highlight:
        h0, h1 = [float(x) for x in a.highlight.split(",")]
        ids = {img.image_id for img in r.images.values()
               if img.name.startswith(a.side_view + "/") and h0 <= fnum(img.name) / a.fps <= h1}
        hl = np.array([any(e.image_id in ids for e in p.track.elements) for p in pts])
    Lc = (C - o) @ np.stack([U, N, Z]).T
    L = Lc[:, 0].max() - Lc[:, 0].min()
    sel = (loc[:, 0] > Lc[:, 0].min() - 0.5 * L) & (loc[:, 0] < Lc[:, 0].max() + 0.5 * L) & (np.abs(loc[:, 1]) < 1.5 * L)
    zc = Lc[:, 2].mean()
    zl, zh = ([float(x) for x in a.zband.split(",")] if a.zband else (-2 * L, 2 * L))
    band = sel & (loc[:, 2] > zc + zl) & (loc[:, 2] < zc + zh)
    hv, ev = np.histogram(loc[band, 1], bins=np.linspace(0, 1.5 * L, 151))
    mid = (ev[:-1] + ev[1:]) / 2
    ok = mid > 0.05 * L
    wall = float(mid[ok][np.argmax(hv[ok])])
    os.makedirs(a.out, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(24, 8), gridspec_kw={"width_ratios": [1.3, 1.3, 0.8]})
    sc = ax[0].scatter(loc[band, 0], loc[band, 1], c=loc[band, 2] - zc, s=0.5, cmap="coolwarm", vmin=-L / 2, vmax=L / 2)
    hb = band & hl
    ax[0].scatter(loc[hb, 0], loc[hb, 1], c="k", s=1.5)
    ax[0].plot(Lc[:, 0], Lc[:, 1], "k-", lw=1)
    for k in range(0, len(ts), max(1, len(ts) // 12)):
        ax[0].annotate(f"{ts[k]:.0f}s", Lc[k, :2], fontsize=8)
    ax[0].axhline(wall, c="g", lw=0.8); ax[0].set_aspect("equal"); ax[0].set_title("top-down (u, n), colour = z - cam z")
    ax[0].grid(alpha=0.3); plt.colorbar(sc, ax=ax[0])
    side = band & (loc[:, 1] > 0)
    ax[1].scatter(loc[side, 0], loc[side, 2] - zc, c=loc[side, 1], s=0.5, cmap="viridis", vmin=0, vmax=1.5 * L)
    ax[1].plot(Lc[:, 0], Lc[:, 2] - zc, "k-", lw=1); ax[1].set_aspect("equal"); ax[1].grid(alpha=0.3)
    ax[1].set_title("side elevation (u, z - cam z), room side only, colour = n")
    ax[2].barh(mid, hv, height=mid[1] - mid[0]); ax[2].axhline(wall, c="g"); ax[2].set_title("points per n offset")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "probe.png"), dpi=90); plt.close(fig)
    res = {"origin": o.tolist(), "u": U.tolist(), "v": N.tolist(), "z": Z.tolist(), "t0": a.t0, "t1": a.t1,
           "side_view": a.side_view, "path_len": float(L), "cam_z_local": float(zc), "wall_v_suggested": wall,
           "path_u_range": [float(Lc[:, 0].min()), float(Lc[:, 0].max())], "path_v_range": [float(Lc[:, 1].min()), float(Lc[:, 1].max())]}
    json.dump(res, open(os.path.join(a.out, "probe.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


def cmd_make(a):
    p = json.load(open(a.probe))
    f = lambda s: [float(x) for x in s.split(",")]  # noqa: E731
    room = {k: p[k] for k in ("origin", "u", "v", "z")}
    room.update({"u_range": f(a.u), "v_range": f(a.v), "z_range": f(a.z), "note": a.note})
    json.dump(room, open(a.room_out, "w"), indent=1)
    print(json.dumps(room, indent=1))


def cmd_masks(a):
    import cv2
    sc = json.load(open(a.scene))
    room = json.load(open(a.room))
    r, Tw, s = load_model(a.model, a.T)
    pid = list(r.points3D.keys())
    P = np.array([r.points3D[k].xyz for k in pid]) @ Tw[:3, :3].T + Tw[:3, 3]
    ins = inside(P, room)
    name_of = {img.image_id: img.name for img in r.images.values()}
    flagged, n_obs = set(), {}
    for k, ok in zip(pid, ins):
        if ok:
            for e in r.points3D[k].track.elements:
                nm = name_of[e.image_id]
                flagged.add(nm); n_obs[nm] = n_obs.get(nm, 0) + 1
    sfm_views = {n.split("/")[0] for n in name_of.values()}
    print(f"points inside box: {int(ins.sum())}; images observing them: {len(flagged)}")
    frames = sc["frames"]
    by_view = {}
    for f in frames:
        by_view.setdefault(f["view"], []).append(fnum(f["image"]))
    flag_v = {}
    for nm in flagged:
        flag_v.setdefault(nm.split("/")[0], []).append(fnum(nm))
    flag_frames = {fnum(nm) for nm in flagged}
    o, A = box_frame(room)
    cen = corners(room).mean(0)
    # in-box points per image (for the hull mode): only "core" points, at least --hull_core inside every face, so points
    # on an adjacent room's side of a shared wall (noise near the box face) never drive a mask there
    ins_core = inside(P, room, margin=-a.hull_core)
    pts_of = {}
    for k, ok in zip(pid, ins_core):
        if ok:
            for e in r.points3D[k].track.elements:
                pts_of.setdefault(name_of[e.image_id], []).append(k)
    Pd = dict(zip(pid, P))
    by_vk = {}
    for nm, ks in pts_of.items():
        by_vk.setdefault(nm.split("/")[0], []).append((fnum(nm), ks))
    out, inside_cams, rows, modes = 0, [], [], {"footprint": 0, "hull": 0, "other_floor": 0}
    for f in frames:
        v, k = f["view"], fnum(f["image"])
        w2c = np.array(f["w2c"]); Cc = -w2c[:3, :3].T @ w2c[:3, 3]
        cl = A @ (Cc - o)
        if inside(Cc[None], room)[0]:
            inside_cams.append(f["image"])
        if v in sfm_views:
            fl = f["image"] in flagged or any(abs(k - j) <= a.near_frames for j in flag_v.get(v, []))
        else:
            fl = any(abs(k - j) <= a.near_frames for j in flag_frames)
        if not fl or np.linalg.norm(Cc - cen) > a.max_dist:
            continue
        if cl[2] > room["z_range"][1] + 0.3 or cl[2] < room["z_range"][0] - 0.3:
            modes["other_floor"] += 1
            continue  # another floor: the room is behind a floor/ceiling
        m = np.zeros((f["h"], f["w"]), np.uint8)
        if cl[1] < room["v_range"][0]:  # in front of the glass wall (corridor side): whole footprint, fail closed
            hull = project_box(room, w2c, f["K"], f["w"], f["h"])
            if hull is None:
                continue
            cv2.fillPoly(m, [np.round(hull).astype(np.int32)], 255)
            mode = "footprint"
        else:  # beside/behind the room (e.g. an adjacent room seeing in through a door): hull of observed in-box points
            ks = [kk for (j, kl) in by_vk.get(v, []) if abs(j - k) <= a.near_frames for kk in kl]
            if not ks:
                continue
            X = np.array([Pd[kk] for kk in set(ks)])
            pc = X @ w2c[:3, :3].T + w2c[:3, 3]
            pc = pc[pc[:, 2] > 0.05]
            if len(pc) < 3:
                continue
            fx, fy, cx, cy = f["K"]
            uv = np.stack([fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy], 1).astype(np.float32)
            dm = np.linalg.norm(uv - np.median(uv, 0), axis=1)  # robust: drop stray points far from the cluster (the opening)
            uv = uv[dm <= 3 * np.median(dm) + 30]
            if len(uv) < 3:
                continue
            cv2.fillPoly(m, [np.round(cv2.convexHull(uv).reshape(-1, 2)).astype(np.int32)], 255)
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.hull_dilate + 1, 2 * a.hull_dilate + 1)))
            mode = "hull"
        modes[mode] += 1
        if a.dilate > 0:
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.dilate + 1, 2 * a.dilate + 1)))
        if not m.any():
            continue
        os.makedirs(os.path.join(a.out, v), exist_ok=True)
        cv2.imwrite(os.path.join(a.out, v, os.path.basename(f["image"]) + ".png"), m)
        out += 1
        rows.append({"image": f["image"], "t": round(k / a.fps, 2), "frac": round(float(m.mean() / 255), 4),
                     "n_inside_obs": n_obs.get(f["image"], 0), "mode": mode})
    json.dump({"room": room, "n_masks": out, "inside_cams": inside_cams, "images": rows},
              open(os.path.join(a.out, "room_masks.json"), "w"), indent=1)
    ts = sorted({rw["t"] for rw in rows})
    print(f"masks written: {out}; time span {ts[0] if ts else None}-{ts[-1] if ts else None} s; "
          f"cameras inside the box: {len(inside_cams)}; modes {modes}")
    if inside_cams:
        print("WARNING: cameras inside the box (did the video enter the room?):", inside_cams[:10], file=sys.stderr)


def cmd_points(a):
    X = np.load(a.inp)
    room = json.load(open(a.room))
    ins = inside(X[:, :3].astype(float), room, a.margin)
    np.save(a.outp, X[~ins])
    print(f"points: {len(X)} -> {int((~ins).sum())} (removed {int(ins.sum())} inside the room)")


def cmd_ply(a):  # binary little-endian float-only 3DGS ply (gsplat export), same parsing as ply_unnormalize.py
    raw = open(a.inp, "rb").read()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    hdr = raw[:end].decode()
    props = [ln.split()[-1] for ln in hdr.splitlines() if ln.startswith("property")]
    assert all(ln.split()[1] == "float" for ln in hdr.splitlines() if ln.startswith("property")), "expects float properties"
    n = int([ln for ln in hdr.splitlines() if ln.startswith("element vertex")][0].split()[-1])
    d = np.frombuffer(raw[end:], dtype=np.float32, count=n * len(props)).reshape(n, len(props))
    X = d[:, [props.index(k) for k in ("x", "y", "z")]].astype(float)
    ins = inside(X, json.load(open(a.room)), a.margin)
    hdr2 = hdr.replace(f"element vertex {n}\n", f"element vertex {int((~ins).sum())}\n")
    open(a.outp, "wb").write(hdr2.encode() + d[~ins].astype(np.float32).tobytes())
    print(f"gaussians: {n} -> {int((~ins).sum())} (removed {int(ins.sum())} inside the room)")


ap = argparse.ArgumentParser()
sp = ap.add_subparsers(dest="cmd", required=True)
p = sp.add_parser("probe"); p.add_argument("model"); p.add_argument("T"); p.add_argument("out")
p.add_argument("--t0", type=float, required=True); p.add_argument("--t1", type=float, required=True)
p.add_argument("--side_view", default="L1R"); p.add_argument("--ref", default="L1C"); p.add_argument("--fps", type=float, default=24.0)
p.add_argument("--zband", default="", help="lo,hi: keep points with z - cam z in this range (e.g. one floor)")
p.add_argument("--highlight", default="", help="t0,t1: draw in black the points seen by --side_view in this time window")
p = sp.add_parser("make"); p.add_argument("probe"); p.add_argument("room_out")
p.add_argument("--u", required=True); p.add_argument("--v", required=True); p.add_argument("--z", required=True)
p.add_argument("--note", default="")
p = sp.add_parser("masks"); p.add_argument("scene"); p.add_argument("room"); p.add_argument("model"); p.add_argument("T")
p.add_argument("out"); p.add_argument("--near_frames", type=int, default=12); p.add_argument("--max_dist", type=float, default=15.0)
p.add_argument("--dilate", type=int, default=12); p.add_argument("--fps", type=float, default=24.0)
p.add_argument("--hull_dilate", type=int, default=40)
p.add_argument("--hull_core", type=float, default=0.4, help="hull mode uses only points at least this far inside the box")
p = sp.add_parser("points"); p.add_argument("inp"); p.add_argument("room"); p.add_argument("outp")
p.add_argument("--margin", type=float, default=0.05)
p = sp.add_parser("ply"); p.add_argument("inp"); p.add_argument("room"); p.add_argument("outp")
p.add_argument("--margin", type=float, default=0.05)
a = ap.parse_args()
{"probe": cmd_probe, "make": cmd_make, "masks": cmd_masks, "points": cmd_points, "ply": cmd_ply}[a.cmd](a)
