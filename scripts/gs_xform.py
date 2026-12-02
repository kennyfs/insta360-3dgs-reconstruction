"""3DGS PLY I/O and similarity transforms, shared by the merge tools.

Column layout after read_ply (Spirula's unused normals are dropped so Spirula and gsplat exports match):
    0:3 xyz | 3:6 f_dc | 6:51 f_rest (channel-major, 15 per channel) | 51 opacity (logit) | 52:55 log-scale | 55:59 rot (wxyz)
"""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

C1 = 0.4886025119029199
C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658,
      1.445305721320277, -0.5900435899266435]


def sh_basis(d):
    """3DGS / gsplat real SH basis, coefficients 1..15, for unit directions d (N, 3)."""
    x, y, z = d[:, 0], d[:, 1], d[:, 2]; xx, yy, zz = x * x, y * y, z * z
    return np.stack([-C1 * y, C1 * z, -C1 * x,
                     C2[0] * x * y, C2[1] * y * z, C2[2] * (2 * zz - xx - yy), C2[3] * x * z, C2[4] * (xx - yy),
                     C3[0] * y * (3 * xx - yy), C3[1] * x * y * z, C3[2] * y * (4 * zz - xx - yy),
                     C3[3] * z * (2 * zz - 3 * xx - 3 * yy), C3[4] * x * (4 * zz - xx - yy), C3[5] * z * (xx - yy),
                     C3[6] * x * (xx - 3 * yy)], 1)


def sh_rot(R):
    """15x15 block-diagonal M with Y(d') M = Y(R^T d'), so rotated coefficients = M @ old coefficients."""
    d = np.random.default_rng(0).normal(size=(4000, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    Yn, Yo = sh_basis(d), sh_basis(d @ R)  # d @ R = (R^T d) per row
    M = np.zeros((15, 15))
    for a, b in ((0, 3), (3, 8), (8, 15)):
        M[a:b, a:b] = np.linalg.lstsq(Yn[:, a:b], Yo[:, a:b], rcond=None)[0]
    return M


def read_ply(p):
    """Returns (header text, column names, float32 array (N, 59))."""
    f = open(p, "rb"); h = b""
    while not h.endswith(b"end_header\n"): h += f.readline()
    hd = h.decode(); n = int(hd.split("element vertex ")[1].split()[0])
    names = [l.split()[-1] for l in hd.splitlines() if l.startswith("property float")]
    A = np.frombuffer(f.read(n * len(names) * 4), np.float32).reshape(n, len(names))
    if "nx" in names:  # Spirula writes normals that nothing uses
        keep = [i for i, nm in enumerate(names) if nm not in ("nx", "ny", "nz")]
        hd = "".join(l + "\n" for l in hd.splitlines() if l not in ("property float nx", "property float ny", "property float nz"))
        names = [names[i] for i in keep]; A = A[:, keep]
    assert len(names) == 59, names
    return hd, names, np.ascontiguousarray(A)


def write_ply(p, hd, A):
    hd = hd.replace(hd.split("element vertex ")[1].split("\n")[0], str(len(A)), 1)
    with open(p, "wb") as f:
        f.write(hd.encode()); f.write(np.ascontiguousarray(A, np.float32).tobytes())


def split_sim3(S):
    S = np.asarray(S, float); sc = float(np.cbrt(np.linalg.det(S[:3, :3]))); return sc, S[:3, :3] / sc, S[:3, 3]


def transform_gaussians(A, S):
    """Move Gaussians by the similarity S (4x4, new <- old): positions, rotations, log-scales and SH bands 1-3."""
    sc, R, t = split_sim3(S); A = A.copy()
    A[:, 0:3] = sc * A[:, 0:3] @ R.T + t
    q = A[:, 55:59].astype(float); q /= np.linalg.norm(q, axis=1, keepdims=True)
    qn = (Rot.from_matrix(R) * Rot.from_quat(q[:, [1, 2, 3, 0]])).as_quat()
    A[:, 55:59] = qn[:, [3, 0, 1, 2]]
    A[:, 52:55] += np.log(sc)
    M = sh_rot(R)
    for ch in range(3):
        A[:, 6 + 15 * ch: 6 + 15 * (ch + 1)] = A[:, 6 + 15 * ch: 6 + 15 * (ch + 1)] @ M.T
    return A


def transform_w2c(W, S):
    """World-to-camera (OpenCV, 4x4) of a camera whose world is moved by S (new <- old): same image, new world."""
    sc, R, t = split_sim3(S); W = np.asarray(W, float)
    Rcw, tcw = W[:3, :3], W[:3, 3]; c = -Rcw.T @ tcw
    c2 = sc * R @ c + t; Rcw2 = Rcw @ R.T
    W2 = np.eye(4); W2[:3, :3] = Rcw2; W2[:3, 3] = -Rcw2 @ c2
    return W2
