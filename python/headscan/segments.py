"""Align short segments of a scan to each other, so the start and the end agree.

Frame-to-model tracking keeps neighbouring frames consistent (interleaved halves of a real scan
agree to 0.2-0.5 mm) but not distant ones: slow drift, and the person shifting, leave the first
and second half of a scan 1-2 mm apart, and re-aligning single frames to the already blurred
model (refine.py) does not undo that. Here every ~3 s of frames becomes its own small model
of the head, all models are aligned to each other at once (point-to-surface, one rigid
correction per segment), and the corrections are interpolated over time onto the frames.

Twin of ios/Fusion/SegmentAlign.swift.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from .icp import exp_so3, log_so3
from .tsdf import TSDFVolume

SECONDS = 3.0            # length of a segment
MAX_SEGMENTS = 24        # longer scans get longer segments
MIN_FRAMES = 5           # a segment with fewer usable frames gets no model (its neighbours' correction)
FRAMES_PER_SEGMENT = 24  # fused per segment, evenly spaced
VIEWS = 4                # ray casts that sample a segment's surface
POINTS = 4000            # surface samples per segment
VOXEL, HALF, TRUNC = 0.002, 0.15, 0.006   # the segment models: 30 cm cube at 2 mm
MIN_PAIR = 200           # overlapping samples two segments need to be compared
SIGMA = 0.0015           # expected disagreement of two segments at a point
CORRELATED = 20.0        # neighbouring samples are not independent: this many count as one
ROBUST = 0.002           # Cauchy scale: hair and edges count less
PRIOR_ROT, PRIOR_POS = np.radians(2.0), 0.006   # how far a segment is expected to be off
MAX_ROT, MAX_POS = np.radians(10.0), 0.020      # a larger correction is a failed solve: use none
UNSEEN = -128


def segment_ids(t, n):
    """Segment of each frame time: n equal spans of the scan."""
    t = np.asarray(t, float)
    span = max(t[-1] - t[0], 1e-9)
    return np.minimum(((t - t[0]) / span * n).astype(int), n - 1)


def segment_count(duration, seconds=SECONDS):
    return min(MAX_SEGMENTS, int(duration / seconds + 0.5))


def pack(vol: TSDFVolume):
    """One byte per voxel: distance / trunc * 127, or UNSEEN where hardly observed."""
    q = np.rint(np.clip(vol.tsdf, -1, 1) * 127).astype(np.int8)
    q[vol.weight <= 2.0] = UNSEEN
    return q


@njit(inline="always")
def _sample(q, x, y, z):
    """(seen, value, gradient per voxel) by trilinear interpolation of the 8 corners."""
    nx, ny, nz = q.shape
    if not (x >= 0 and y >= 0 and z >= 0 and x < nx - 1 and y < ny - 1 and z < nz - 1):
        return False, 0.0, 0.0, 0.0, 0.0
    i, j, k = int(x), int(y), int(z)
    a, b, c = x - i, y - j, z - k
    v000, v001, v010, v011 = q[i, j, k], q[i, j, k + 1], q[i, j + 1, k], q[i, j + 1, k + 1]
    v100, v101, v110, v111 = q[i + 1, j, k], q[i + 1, j, k + 1], q[i + 1, j + 1, k], q[i + 1, j + 1, k + 1]
    if min(v000, v001, v010, v011, v100, v101, v110, v111) == UNSEEN:
        return False, 0.0, 0.0, 0.0, 0.0
    # along z, then y, then x
    e00, e01 = v000 + (v001 - v000) * c, v010 + (v011 - v010) * c
    e10, e11 = v100 + (v101 - v100) * c, v110 + (v111 - v110) * c
    f0, f1 = e00 + (e01 - e00) * b, e10 + (e11 - e10) * b
    gx = f1 - f0
    gy = (e01 - e00) * (1 - a) + (e11 - e10) * a
    gz = (((v001 - v000) * (1 - b) + (v011 - v010) * b) * (1 - a)
          + ((v101 - v100) * (1 - b) + (v111 - v110) * b) * a)
    return True, (f0 + (f1 - f0) * a) / 127.0, gx, gy, gz


@njit(cache=True)
def _pair(P, q, Rk, dk, Rl, dl, half, voxel, trunc):
    """Normal equations of segment k's samples against segment l's surface, for a small motion
    (rotation about the head centre, translation) of k; l gets the opposite sign.
    P: (n, 6) points relative to the head centre and normals. Returns 28 sums
    (21 upper triangle, 6 right-hand side, count)."""
    out = np.zeros(28)
    J = np.empty(6)
    for s in range(P.shape[0]):
        # k's sample in the world (relative to the centre), then in l's own frame
        wx = Rk[0, 0] * P[s, 0] + Rk[0, 1] * P[s, 1] + Rk[0, 2] * P[s, 2] + dk[0]
        wy = Rk[1, 0] * P[s, 0] + Rk[1, 1] * P[s, 1] + Rk[1, 2] * P[s, 2] + dk[1]
        wz = Rk[2, 0] * P[s, 0] + Rk[2, 1] * P[s, 1] + Rk[2, 2] * P[s, 2] + dk[2]
        x, y, z = wx - dl[0], wy - dl[1], wz - dl[2]
        lx = Rl[0, 0] * x + Rl[1, 0] * y + Rl[2, 0] * z
        ly = Rl[0, 1] * x + Rl[1, 1] * y + Rl[2, 1] * z
        lz = Rl[0, 2] * x + Rl[1, 2] * y + Rl[2, 2] * z
        seen, f, g0, g1, g2 = _sample(q, (lx + half) / voxel - 0.5, (ly + half) / voxel - 0.5, (lz + half) / voxel - 0.5)
        if not seen or abs(f) >= 0.9:
            continue
        gn = np.sqrt(g0 * g0 + g1 * g1 + g2 * g2)
        if gn < 1e-6:
            continue
        nx = (Rl[0, 0] * g0 + Rl[0, 1] * g1 + Rl[0, 2] * g2) / gn
        ny = (Rl[1, 0] * g0 + Rl[1, 1] * g1 + Rl[1, 2] * g2) / gn
        nz = (Rl[2, 0] * g0 + Rl[2, 1] * g1 + Rl[2, 2] * g2) / gn
        mx = Rk[0, 0] * P[s, 3] + Rk[0, 1] * P[s, 4] + Rk[0, 2] * P[s, 5]
        my = Rk[1, 0] * P[s, 3] + Rk[1, 1] * P[s, 4] + Rk[1, 2] * P[s, 5]
        mz = Rk[2, 0] * P[s, 3] + Rk[2, 1] * P[s, 4] + Rk[2, 2] * P[s, 5]
        if nx * mx + ny * my + nz * mz < 0.7:
            continue
        r = f * trunc
        w = 1.0 / (1.0 + (r / ROBUST) ** 2) / (SIGMA * SIGMA * CORRELATED)
        J[0], J[1], J[2] = wy * nz - wz * ny, wz * nx - wx * nz, wx * ny - wy * nx
        J[3], J[4], J[5] = nx, ny, nz
        c = 0
        for a in range(6):
            for b in range(a, 6):
                out[c] += w * J[a] * J[b]
                c += 1
        for a in range(6):
            out[21 + a] += w * J[a] * r
        out[27] += 1.0
    return out


@njit(parallel=True, cache=True)
def _all_pairs(P, start, Q, R, d, half, voxel, trunc):
    n = len(start) - 1
    out = np.zeros((n * n, 28))
    for kl in prange(n * n):
        k, l = kl // n, kl % n
        if k != l:
            out[kl] = _pair(P[start[k]:start[k + 1]], Q[l], R[k], d[k], R[l], d[l], half, voxel, trunc)
    return out


def solve(points, volumes, iters=20):
    """Rigid corrections (R, d) per segment, x -> R (x - centre) + d + centre, that bring the
    segments' surfaces together; the first segment stays where it is. points: per segment (n, 6)
    samples relative to the head centre; volumes: packed segment models. None if it fails."""
    n = len(points)
    start = np.r_[0, np.cumsum([len(p) for p in points])]
    P, Q = np.concatenate(points).astype(np.float64), np.stack(volumes)
    R, d = np.stack([np.eye(3)] * n), np.zeros((n, 3))
    prior = np.r_[np.full(3, PRIOR_ROT ** -2), np.full(3, PRIOR_POS ** -2)]
    iu = np.triu_indices(6)
    for _ in range(iters):
        S = _all_pairs(P, start, Q, R, d, HALF, VOXEL, TRUNC)
        A, b = np.zeros((6 * n, 6 * n)), np.zeros(6 * n)
        for k in range(n):
            s = slice(6 * k, 6 * k + 6)
            A[s, s] += np.diag(prior * (1e8 if k == 0 else 1.0))
            b[s] += prior * np.r_[log_so3(R[k]), d[k]]
            for l in range(n):
                v = S[k * n + l]
                if v[27] < MIN_PAIR:
                    continue
                H = np.zeros((6, 6))
                H[iu] = v[:21]
                H = H + np.triu(H, 1).T
                q = slice(6 * l, 6 * l + 6)
                A[s, s] += H
                A[q, q] += H
                A[s, q] -= H
                A[q, s] -= H
                b[s] += v[21:27]
                b[q] -= v[21:27]
        x = -np.linalg.solve(A, b).reshape(n, 6)
        for k in range(n):
            dR = exp_so3(x[k, :3])
            R[k], d[k] = dR @ R[k], dR @ d[k] + x[k, 3:]
        if np.abs(x[:, :3]).max() < 5e-5 and np.abs(x[:, 3:]).max() < 1e-5:
            break
    rot = np.array([np.linalg.norm(log_so3(r)) for r in R])
    if not np.isfinite(d).all() or rot.max() > MAX_ROT or np.linalg.norm(d, axis=1).max() > MAX_POS:
        return None
    return R, d


def interpolate(t, tc, R, d):
    """Correction at time t from those at the segment times tc (held constant beyond the ends)."""
    if t <= tc[0]:
        return R[0], d[0]
    if t >= tc[-1]:
        return R[-1], d[-1]
    i = int(np.searchsorted(tc, t, side="right")) - 1
    u = (t - tc[i]) / (tc[i + 1] - tc[i])
    return exp_so3(u * log_so3(R[i + 1] @ R[i].T)) @ R[i], (1 - u) * d[i] + u * d[i + 1]


def align_segments(times, poses, use, centre, read, intr, z_near, z_far, seconds=SECONDS, fuse_opts=None):
    """times, poses (world <- camera) and use per frame, in time order; read(k): the k-th frame's
    depth ready to fuse. Returns (corrected poses, info); the poses unchanged if there is nothing
    to align or the solve fails."""
    same = [np.array(T) for T in poses]
    use = np.asarray(use, bool)
    if use.sum() < 2 * MIN_FRAMES:
        return same, dict(segments=0)
    t = np.asarray(times, float)
    n = segment_count(t[-1] - t[0], seconds)
    if n < 2:
        return same, dict(segments=0)
    seg = segment_ids(t, n)
    dim = int(round(2 * HALF / VOXEL))
    points, volumes, tc = [], [], []
    for s in range(n):
        ks = np.nonzero(use & (seg == s))[0]
        if len(ks) < MIN_FRAMES:
            continue
        ks = ks[::-(-len(ks) // FRAMES_PER_SEGMENT)]
        vol = TSDFVolume(centre - HALF, VOXEL, (dim,) * 3, TRUNC)
        for k in ks:
            vol.integrate(read(k), intr, same[k], **(fuse_opts or {}))
        pts = []
        for v in range(VIEWS):
            T = same[ks[(2 * v + 1) * len(ks) // (2 * VIEWS)]]
            V, N = vol.raycast(intr.scaled(0.25), T, z_near=z_near, z_far=z_far)
            m = (np.abs(N @ T[:3, 2]) > 0.45) & (np.linalg.norm(V - centre, axis=-1) < HALF)
            pts.append(np.c_[V[m] - centre, N[m]])
        pts = np.concatenate(pts)
        if len(pts) < MIN_PAIR:
            continue
        points.append(pts[::-(-len(pts) // POINTS)])
        volumes.append(pack(vol))
        tc.append(t[ks].mean())
    if len(points) < 2:
        return same, dict(segments=0)
    sol = solve(points, volumes)
    if sol is None:
        return same, dict(segments=len(points), failed=True)
    R, d = sol
    out = []
    for T, tk in zip(same, t):
        Rk, dk = interpolate(tk, tc, R, d)
        C = np.eye(4)
        C[:3, :3] = Rk @ T[:3, :3]
        C[:3, 3] = Rk @ (T[:3, 3] - centre) + dk + centre
        out.append(C)
    return out, dict(segments=len(points), max_mm=float(np.linalg.norm(d, axis=1).max() * 1e3),
                     max_deg=float(np.degrees(max(np.linalg.norm(log_so3(r)) for r in R))))
