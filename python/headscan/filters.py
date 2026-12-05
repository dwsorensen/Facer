"""Image-space depth kernels (numba). Written as one-pixel-per-thread loops so they map
directly onto Metal compute kernels later."""
from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def bilateral_depth(depth, radius, sigma_px, sigma_m):
    """Edge-preserving smoothing of a depth map (metres, 0 = invalid). Invalid stays invalid."""
    h, w = depth.shape
    out = np.zeros_like(depth)
    inv_s2 = 1.0 / (2.0 * sigma_px * sigma_px)
    inv_r2 = 1.0 / (2.0 * sigma_m * sigma_m)
    for v in prange(h):
        for u in range(w):
            d0 = depth[v, u]
            if d0 <= 0.0:
                continue
            acc = 0.0
            wsum = 0.0
            for dv in range(-radius, radius + 1):
                vv = v + dv
                if vv < 0 or vv >= h:
                    continue
                for du in range(-radius, radius + 1):
                    uu = u + du
                    if uu < 0 or uu >= w:
                        continue
                    d = depth[vv, uu]
                    if d <= 0.0:
                        continue
                    dd = d - d0
                    wt = np.exp(-(du * du + dv * dv) * inv_s2 - dd * dd * inv_r2)
                    acc += wt * d
                    wsum += wt
            out[v, u] = acc / wsum
    return out


@njit(parallel=True, cache=True)
def downsample_depth(depth, max_jump):
    """2x2 block mean of valid pixels whose depth is within max_jump of the block's first valid
    pixel (so we don't average across a silhouette edge)."""
    h, w = depth.shape
    h2, w2 = h // 2, w // 2
    out = np.zeros((h2, w2), dtype=depth.dtype)
    for v in prange(h2):
        for u in range(w2):
            ref = 0.0
            acc = 0.0
            n = 0
            for dv in range(2):
                for du in range(2):
                    d = depth[2 * v + dv, 2 * u + du]
                    if d <= 0.0:
                        continue
                    if n == 0:
                        ref = d
                    if abs(d - ref) < max_jump:
                        acc += d
                        n += 1
            if n > 0:
                out[v, u] = acc / n
    return out


@njit(parallel=True, cache=True)
def invalidate_edges(depth, rel_jump, radius, invalid_is_edge):
    """Drop pixels within `radius` of a depth discontinuity larger than rel_jump * depth.
    Mixed pixels at silhouettes are the main source of fused 'skirts' and fins."""
    h, w = depth.shape
    edge = np.zeros((h, w), dtype=np.bool_)
    for v in prange(h):
        for u in range(w):
            d = depth[v, u]
            if d <= 0.0:
                continue
            for dv in range(-1, 2):
                for du in range(-1, 2):
                    vv = v + dv
                    uu = u + du
                    if vv < 0 or vv >= h or uu < 0 or uu >= w:
                        continue
                    dn = depth[vv, uu]
                    if dn <= 0.0:
                        if invalid_is_edge:
                            edge[v, u] = True
                    elif abs(dn - d) > rel_jump * d:
                        edge[v, u] = True
    out = depth.copy()
    for v in prange(h):
        for u in range(w):
            if out[v, u] <= 0.0:
                continue
            hit = False
            for dv in range(-radius, radius + 1):
                for du in range(-radius, radius + 1):
                    vv = v + dv
                    uu = u + du
                    if 0 <= vv < h and 0 <= uu < w and edge[vv, uu]:
                        hit = True
            if hit:
                out[v, u] = 0.0
    return out


@njit(parallel=True, cache=True)
def vertex_normal_maps(depth, fx, fy, cx, cy, max_jump):
    """Back-project depth into a camera-frame vertex map, and normals from neighbour differences."""
    h, w = depth.shape
    V = np.zeros((h, w, 3), dtype=np.float32)
    N = np.zeros((h, w, 3), dtype=np.float32)
    for v in prange(h):
        for u in range(w):
            d = depth[v, u]
            if d > 0.0:
                V[v, u, 0] = (u - cx) / fx * d
                V[v, u, 1] = (v - cy) / fy * d
                V[v, u, 2] = d
    for v in prange(1, h - 1):
        for u in range(1, w - 1):
            d = depth[v, u]
            if d <= 0.0:
                continue
            dl = depth[v, u - 1]
            dr = depth[v, u + 1]
            du_ = depth[v - 1, u]
            dd = depth[v + 1, u]
            if dl <= 0 or dr <= 0 or du_ <= 0 or dd <= 0:
                continue
            if abs(dl - d) > max_jump or abs(dr - d) > max_jump or abs(du_ - d) > max_jump or abs(dd - d) > max_jump:
                continue
            ax = V[v, u + 1, 0] - V[v, u - 1, 0]
            ay = V[v, u + 1, 1] - V[v, u - 1, 1]
            az = V[v, u + 1, 2] - V[v, u - 1, 2]
            bx = V[v + 1, u, 0] - V[v - 1, u, 0]
            by = V[v + 1, u, 1] - V[v - 1, u, 1]
            bz = V[v + 1, u, 2] - V[v - 1, u, 2]
            nx = ay * bz - az * by
            ny = az * bx - ax * bz
            nz = ax * by - ay * bx
            nn = np.sqrt(nx * nx + ny * ny + nz * nz)
            if nn <= 0:
                continue
            nx /= nn
            ny /= nn
            nz /= nn
            # face the camera
            if nx * V[v, u, 0] + ny * V[v, u, 1] + nz * V[v, u, 2] > 0:
                nx, ny, nz = -nx, -ny, -nz
            N[v, u, 0] = nx
            N[v, u, 1] = ny
            N[v, u, 2] = nz
    return V, N
