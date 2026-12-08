"""Which never-seen space is inside the head: the "enclosed" test used by the closing rule.

The old rule made every never-seen voxel solid. That closes the back of the head, but also
turns every unseen corner of the volume (beyond the exclusion distance, behind the chair,
outside the orbit) into solid walls joined to the head: the model ends up in a box.

Now an unseen voxel is solid only if it is enclosed by what the camera saw. On a grid of
cells (~4.5 mm), each unseen cell casts rays along the 26 grid directions. A ray "hits" if it
reaches an observed surface-or-inside cell before it reaches confidently empty space, the edge
of the volume or `max_dist`. The cell is solid if at least `frac` of the rays hit.

Why that separates inside from outside: from a point outside a closed object, the object
covers less than half of all directions, so an outside point never reaches frac = 0.6 (and
rays that cross the observed empty space around the head count as misses anyway). From a
point inside, every ray hits, except those through a part of the surface that was never seen;
the cell stays solid unless that hole covers more than 40% of its view.

Written as explicit per-element loops: this is the reference for the Metal kernels
classify_cells / enclosed_cells in ios/Fusion/FusionShaders.swift.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

UNSEEN, FREE, HIT = 0, 1, 2
FREE_W = 2.0   # empty space counts as observed from this weight (free-space votes weigh 0.5 per frame)

# the 26 neighbour directions, unit length, in a fixed order shared with the Metal kernel
_D = np.array([(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
               if (dx, dy, dz) != (0, 0, 0)], dtype=np.float32)
DIRS = (_D / np.linalg.norm(_D, axis=1, keepdims=True)).astype(np.float32)


def cell_factor(voxel: float, cell_m: float = 0.0045) -> int:
    return max(1, int(round(cell_m / voxel)))


@njit(parallel=True, cache=True)
def classify_cells(tsdf, weight, min_w, free_w, f):
    """Cell state from its voxels: HIT if any observed voxel is near or inside the surface
    (tsdf < 0.5), else FREE if any voxel is confidently empty (tsdf >= 0.99, weight >= free_w),
    else UNSEEN."""
    nx, ny, nz = tsdf.shape
    cx, cy, cz = (nx + f - 1) // f, (ny + f - 1) // f, (nz + f - 1) // f
    C = np.zeros((cx, cy, cz), np.int8)
    for a in prange(cx):
        for b in range(cy):
            for c in range(cz):
                state = UNSEEN
                for i in range(a * f, min(a * f + f, nx)):
                    for j in range(b * f, min(b * f + f, ny)):
                        for k in range(c * f, min(c * f + f, nz)):
                            w = weight[i, j, k]
                            if w >= min_w:
                                t = tsdf[i, j, k]
                                if t < 0.5:
                                    state = HIT
                                elif t >= 0.99 and w >= free_w and state == UNSEEN:
                                    state = FREE
                C[a, b, c] = state
    return C


@njit(parallel=True, cache=True)
def enclosed_cells(C, dirs, max_steps):
    """Fraction of the 26 rays from each cell that hit observed surface first. Defined for
    every cell (HIT cells: 1, FREE cells: 0) so it can be interpolated between cells."""
    cx, cy, cz = C.shape
    out = np.zeros((cx, cy, cz), np.float32)
    for a in prange(cx):
        for b in range(cy):
            for c in range(cz):
                if C[a, b, c] != UNSEEN:
                    out[a, b, c] = 1.0 if C[a, b, c] == HIT else 0.0
                    continue
                hits = 0
                for d in range(dirs.shape[0]):
                    for s in range(1, max_steps + 1):
                        qa = int(np.floor(a + s * dirs[d, 0] + 0.5))
                        qb = int(np.floor(b + s * dirs[d, 1] + 0.5))
                        qc = int(np.floor(c + s * dirs[d, 2] + 0.5))
                        if qa < 0 or qa >= cx or qb < 0 or qb >= cy or qc < 0 or qc >= cz:
                            break
                        st = C[qa, qb, qc]
                        if st == HIT:
                            hits += 1
                            break
                        if st == FREE:
                            break
                out[a, b, c] = hits / dirs.shape[0]
    return out


@njit(parallel=True, cache=True)
def closed_unseen(H, f, frac, nx, ny, nz):
    """Per-voxel field for unobserved space: the hit fraction H interpolated trilinearly from
    cell centres, mapped so that frac is the zero level (-1 solid ... +1 empty, slope 1/0.15).
    Interpolating keeps the closed-over surface smooth instead of 4.5 mm steps."""
    cx, cy, cz = H.shape
    out = np.empty((nx, ny, nz), np.float32)
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                x = (i + 0.5) / f - 0.5
                y = (j + 0.5) / f - 0.5
                z = (k + 0.5) / f - 0.5
                x0 = min(max(int(np.floor(x)), 0), cx - 1)
                y0 = min(max(int(np.floor(y)), 0), cy - 1)
                z0 = min(max(int(np.floor(z)), 0), cz - 1)
                x1 = min(x0 + 1, cx - 1)
                y1 = min(y0 + 1, cy - 1)
                z1 = min(z0 + 1, cz - 1)
                tx = min(max(x - x0, 0.0), 1.0)
                ty = min(max(y - y0, 0.0), 1.0)
                tz = min(max(z - z0, 0.0), 1.0)
                h = ((H[x0, y0, z0] * (1 - tz) + H[x0, y0, z1] * tz) * (1 - ty)
                     + (H[x0, y1, z0] * (1 - tz) + H[x0, y1, z1] * tz) * ty) * (1 - tx) \
                    + ((H[x1, y0, z0] * (1 - tz) + H[x1, y0, z1] * tz) * (1 - ty)
                       + (H[x1, y1, z0] * (1 - tz) + H[x1, y1, z1] * tz) * ty) * tx
                out[i, j, k] = min(max((frac - h) / 0.15, -1.0), 1.0)
    return out


def observed(tsdf, weight, min_w=0.5, free_w=FREE_W):
    """Voxels whose fused value is trusted. Empty space needs more evidence than surface: a
    single mis-tracked frame (weight 0.5) can carve straight through the head, and on a real
    scan (20261207-220024) did."""
    return (weight >= min_w) & ((tsdf < 0.99) | (weight >= free_w))


def unseen_field(tsdf, weight, voxel, min_w=0.5, free_w=FREE_W, cell_m=0.0045, max_dist=0.25, frac=0.6):
    """Field values (-1 solid .. +1 empty) for the voxels that observed() rejects."""
    f = cell_factor(voxel, cell_m)
    C = classify_cells(tsdf, weight, np.float32(min_w), np.float32(free_w), f)
    H = enclosed_cells(C, DIRS, int(round(max_dist / (f * voxel))))
    return closed_unseen(H, f, np.float32(frac), *tsdf.shape)
