"""Procedural head as a signed distance field (SDF), for ground-truth tests.

Coordinates in metres: y up, z out of the face, x to the subject's left.
The field is negative inside. It is built from ellipsoids, tapered capsules and smooth
unions, so it is only an approximate distance away from the surface, but its zero level set
(the surface) is exact by construction, and that is all the ground truth needs.

The proportions are a generic adult (head breadth ~15 cm, length ~20 cm, chin to crown ~23 cm)
with the details that make head scanning hard: a nose, eye sockets, lips, ears with a concave
bowl, a chin overhanging the neck, and a hair region where the depth sensor will be poor.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- primitives


def _len(v):
    return np.sqrt(np.sum(v * v, axis=-1))


def ellipsoid(p, c, r):
    q = (p - c) / r
    k0 = _len(q)
    k1 = _len(q / r)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-12)


def capsule(p, a, b, ra, rb):
    pa = p - a
    ba = np.asarray(b) - np.asarray(a)
    h = np.clip(np.sum(pa * ba, axis=-1) / np.dot(ba, ba), 0.0, 1.0)
    return _len(pa - h[..., None] * ba) - (ra + (rb - ra) * h)


def capped_ellipse_cylinder_y(p, c, rx, rz, y0, y1):
    q = p - c
    d_rad = ellipsoid(np.stack([q[..., 0], np.zeros_like(q[..., 0]), q[..., 2]], -1),
                      np.zeros(3), np.array([rx, 1.0, rz]))
    d_y = np.maximum(y0 - p[..., 1], p[..., 1] - y1)
    return np.maximum(d_rad, d_y)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def rot_y(p, c, ang):
    """Rotate points about a vertical axis through c (used to tilt the ears)."""
    q = p - c
    ca, sa = np.cos(ang), np.sin(ang)
    x = ca * q[..., 0] + sa * q[..., 2]
    z = -sa * q[..., 0] + ca * q[..., 2]
    return np.stack([x, q[..., 1], z], -1) + c


def _ear(p, side):
    c = np.array([side * 0.079, 0.072, -0.008])
    q = rot_y(p, c, side * 0.35)
    outer = ellipsoid(q, c, np.array([0.011, 0.031, 0.019]))
    bowl = ellipsoid(q, c + np.array([side * 0.010, -0.004, 0.003]), np.array([0.008, 0.017, 0.011]))
    ear = smax(outer, -bowl, 0.002)
    root = capsule(p, c - np.array([side * 0.012, 0.0, 0.0]), c, 0.009, 0.006)
    return smin(ear, root, 0.006)


def head_sdf(p: np.ndarray) -> np.ndarray:
    """Signed distance (approximate off-surface) for points p (..., 3) in metres."""
    A = np.array
    d = ellipsoid(p, A([0.0, 0.100, -0.012]), A([0.074, 0.094, 0.097]))               # cranium
    d = smin(d, ellipsoid(p, A([0.0, 0.052, 0.022]), A([0.064, 0.070, 0.074])), 0.020)  # face mass
    d = smin(d, ellipsoid(p, A([0.0, 0.000, 0.040]), A([0.050, 0.040, 0.052])), 0.020)  # jaw
    d = smin(d, ellipsoid(p, A([0.0, -0.022, 0.067]), A([0.022, 0.018, 0.018])), 0.012)  # chin
    for s in (-1, 1):                                                                    # cheekbones
        d = smin(d, ellipsoid(p, A([s * 0.047, 0.062, 0.063]), A([0.020, 0.014, 0.020])), 0.010)
    d = smin(d, capsule(p, A([-0.036, 0.096, 0.083]), A([0.036, 0.096, 0.083]), 0.010, 0.010), 0.012)  # brow
    for s in (-1, 1):                                                                    # eye sockets
        d = smax(d, -ellipsoid(p, A([s * 0.031, 0.079, 0.100]), A([0.017, 0.012, 0.014])), 0.006)
        d = smin(d, ellipsoid(p, A([s * 0.031, 0.079, 0.083]), A([0.012, 0.012, 0.012])), 0.003)
    d = smin(d, capsule(p, A([0.0, 0.088, 0.092]), A([0.0, 0.050, 0.112]), 0.007, 0.011), 0.010)  # nose
    d = smin(d, ellipsoid(p, A([0.0, 0.045, 0.098]), A([0.019, 0.010, 0.013])), 0.010)  # nostril wings
    d = smin(d, ellipsoid(p, A([0.0, 0.016, 0.090]), A([0.023, 0.010, 0.011])), 0.006)  # lips
    d = smax(d, -ellipsoid(p, A([0.0, 0.016, 0.103]), A([0.021, 0.0016, 0.014])), 0.002)  # mouth line
    d = smin(d, _ear(p, 1), 0.004)
    d = smin(d, _ear(p, -1), 0.004)
    neck = capped_ellipse_cylinder_y(p, A([0.0, 0.0, -0.018]), 0.052, 0.050, -0.13, 0.06)
    d = smin(d, neck, 0.018)
    return d


def hair_mask(p: np.ndarray) -> np.ndarray:
    """True where a surface point is covered by hair (poor depth returns)."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    hairline = 0.150 - 0.060 * np.clip((0.060 - z) / 0.080, 0.0, 1.0)
    top = y > hairline
    back = (z < -0.045) & (y > 0.025)
    sides = (np.abs(x) > 0.066) & (y > 0.098) & (z < 0.040)
    return top | back | sides


BBOX = (np.array([-0.115, -0.125, -0.130]), np.array([0.115, 0.215, 0.145]))


def make_ground_truth_mesh(voxel: float = 0.0007):
    """Mesh the SDF with marching cubes. Returns (vertices, faces) in metres."""
    from skimage.measure import marching_cubes

    lo, hi = BBOX
    n = np.ceil((hi - lo) / voxel).astype(int) + 1
    xs, ys, zs = (np.linspace(lo[i], lo[i] + (n[i] - 1) * voxel, n[i]) for i in range(3))
    vol = np.empty((n[0], n[1], n[2]), dtype=np.float32)
    Y, Z = np.meshgrid(ys, zs, indexing="ij")
    for i, x in enumerate(xs):  # one x slab at a time keeps memory small
        P = np.stack([np.full_like(Y, x), Y, Z], -1)
        vol[i] = head_sdf(P)
    # pad so the bottom of the neck closes
    vol = np.pad(vol, 1, constant_values=1.0)
    v, f, _, _ = marching_cubes(vol, 0.0, spacing=(voxel,) * 3)
    v = v - voxel + lo
    return v.astype(np.float64), f.astype(np.int64)
