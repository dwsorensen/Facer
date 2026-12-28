"""Truncated signed distance field (TSDF) volume: integration and ray casting.

The volume stores, per voxel, a running weighted average of the signed distance to the nearest
observed surface along the camera ray, divided by the truncation distance and clipped to
[-1, 1] (+1 = in front of the surface / empty, -1 = behind it), plus the accumulated weight.
Voxels never observed keep weight 0 and value +1 during scanning.

Both kernels loop one voxel (or one pixel) per thread, so they port one-to-one to Metal
compute shaders.

Depth input convention for integrate(): metres; 0 = no data (no update);
negative = "free space out to |value|" (a valid return beyond the scan range, e.g. the wall).
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange


class TSDFVolume:
    def __init__(self, origin, voxel, dims, trunc, max_weight=64.0):
        self.origin = np.asarray(origin, np.float64)
        self.voxel = float(voxel)
        self.dims = tuple(int(d) for d in dims)
        self.trunc = float(trunc)
        self.max_weight = float(max_weight)
        self.tsdf = np.ones(self.dims, np.float32)
        self.weight = np.zeros(self.dims, np.float32)

    def integrate(self, depth, intr, T_wc, weight=1.0, free_weight=0.5, subpix=True, edge_jump=0.01,
                  angle_weight=True, z_ref=0.35, revisiting=False):
        T_cw = np.linalg.inv(T_wc)
        _integrate(self.tsdf, self.weight, self.origin, self.voxel, T_cw[:3, :3].copy(), T_cw[:3, 3].copy(),
                   intr.fx, intr.fy, intr.cx, intr.cy, depth.astype(np.float32), self.trunc,
                   float(weight), float(free_weight), self.max_weight,
                   bool(subpix), float(edge_jump), bool(angle_weight), float(z_ref), bool(revisiting))

    def raycast(self, intr, T_wc, z_near=0.1, z_far=1.0):
        """World-frame vertex and normal maps seen from pose T_wc (zeros where no surface)."""
        return _raycast(self.tsdf, self.weight, self.origin, self.voxel, T_wc[:3, :3].copy(), T_wc[:3, 3].copy(),
                        intr.fx, intr.fy, intr.cx, intr.cy, intr.width, intr.height, self.trunc, z_near, z_far)

    def world_points(self, idx):
        """Voxel centres for integer indices: a (i, j, k) tuple of arrays or an (N, 3) array."""
        idx = np.stack(idx, -1) if isinstance(idx, tuple) else np.asarray(idx)
        return self.origin + (idx + 0.5) * self.voxel


@njit(inline="always")
def _agreement(field, weight, sample):
    """Match FusionShaders.agreement for repeat observations of a stable surface."""
    a = min(max((weight - 20.0) / 24.0, 0.0), 1.0)
    b = min(max((abs(field) - 0.55) / 0.4, 0.0), 1.0)
    stable = a * a * (3 - 2 * a) * (1 - b * b * (3 - 2 * b))
    residual = (sample - field) / 0.22
    return 1 - stable + stable / (1 + residual * residual)


@njit(parallel=True, cache=True, fastmath=True)
def _integrate(tsdf, weight, origin, vs, R, t, fx, fy, cx, cy, depth, trunc, w_obs, w_free, w_max,
               subpix, edge_jump, angle_w, z_ref, revisiting):
    """subpix: bilinear depth between the 4 pixels around the projection when they agree within
    edge_jump (else nearest pixel; on a depth edge, i.e. valid pixels disagreeing, the surface
    update is skipped). angle_w: weight each surface sample by cos(incidence) (estimated
    from the same 4 pixels, floor 0.1) times (z_ref / depth)^2 clipped to [0.25, 2]
    (structured-light noise grows ~ z^2 / sqrt(cos))."""
    nx, ny, nz = tsdf.shape
    h, w = depth.shape
    for i in prange(nx):
        px = origin[0] + (i + 0.5) * vs
        for j in range(ny):
            py = origin[1] + (j + 0.5) * vs
            # partial products along z
            bx = R[0, 0] * px + R[0, 1] * py + t[0]
            by = R[1, 0] * px + R[1, 1] * py + t[1]
            bz = R[2, 0] * px + R[2, 1] * py + t[2]
            for k in range(nz):
                pz = origin[2] + (k + 0.5) * vs
                x = bx + R[0, 2] * pz
                y = by + R[1, 2] * pz
                z = bz + R[2, 2] * pz
                if z <= 0.05:
                    continue
                uf = fx * x / z + cx
                vf = fy * y / z + cy
                u = int(uf + 0.5)
                v = int(vf + 0.5)
                if u < 0 or u >= w or v < 0 or v >= h:
                    continue
                d = depth[v, u]
                if d == 0.0:
                    continue
                if d < 0.0:  # free space out to -d
                    if z < -d:
                        W = weight[i, j, k]
                        wt = w_free * (_agreement(tsdf[i, j, k], W, 1.0) if revisiting else 1.0)
                        tsdf[i, j, k] = (tsdf[i, j, k] * W + wt) / (W + wt)
                        weight[i, j, k] = min(W + wt, w_max)
                    continue
                ax = (u - cx) / fx
                ay = (v - cy) / fy
                wfac = 1.0
                if subpix or angle_w:
                    u0 = int(np.floor(uf))
                    v0 = int(np.floor(vf))
                    if u0 >= 0 and v0 >= 0 and u0 + 1 < w and v0 + 1 < h:
                        d00 = depth[v0, u0]
                        d10 = depth[v0, u0 + 1]
                        d01 = depth[v0 + 1, u0]
                        d11 = depth[v0 + 1, u0 + 1]
                        lo = min(min(d00, d10), min(d01, d11))
                        hi = max(max(d00, d10), max(d01, d11))
                        if lo > 0.0:
                            if hi - lo > edge_jump:
                                continue  # depth edge: which surface this voxel sees is ambiguous
                            if subpix:
                                fu = uf - u0
                                fv = vf - v0
                                d = (d00 * (1 - fu) + d10 * fu) * (1 - fv) + (d01 * (1 - fu) + d11 * fu) * fv
                                ax = (uf - cx) / fx
                                ay = (vf - cy) / fy
                            if angle_w:
                                # tangents of P(u, v) = depth * (ax, ay, 1) along u and v
                                dzu = 0.5 * ((d10 - d00) + (d11 - d01))
                                dzv = 0.5 * ((d01 - d00) + (d11 - d10))
                                tux = dzu * ax + d / fx
                                tuy = dzu * ay
                                tuz = dzu
                                tvx = dzv * ax
                                tvy = dzv * ay + d / fy
                                tvz = dzv
                                nxx = tuy * tvz - tuz * tvy
                                nyy = tuz * tvx - tux * tvz
                                nzz = tux * tvy - tuy * tvx
                                nn = np.sqrt(nxx * nxx + nyy * nyy + nzz * nzz)
                                rr = np.sqrt(ax * ax + ay * ay + 1.0)
                                if nn > 0.0:
                                    cosi = abs(nxx * ax + nyy * ay + nzz) / (nn * rr)
                                    wfac = max(cosi, 0.1)
                                wfac *= min(max((z_ref / d) ** 2, 0.25), 2.0)
                lam = np.sqrt(1.0 + ax * ax + ay * ay)
                sdf = (d - z) * lam
                if sdf < -trunc:
                    continue
                val = sdf / trunc
                wt = w_obs * wfac
                if val > 1.0:
                    val = 1.0
                    wt = w_free
                W = weight[i, j, k]
                if revisiting:
                    wt *= _agreement(tsdf[i, j, k], W, val)
                tsdf[i, j, k] = (tsdf[i, j, k] * W + val * wt) / (W + wt)
                weight[i, j, k] = min(W + wt, w_max)


@njit(inline="always")
def _trilinear(vol, gx, gy, gz):
    """Trilinear sample at continuous voxel coordinates (voxel centres at integers)."""
    nx, ny, nz = vol.shape
    if gx < 0 or gy < 0 or gz < 0 or gx >= nx - 1 or gy >= ny - 1 or gz >= nz - 1:
        return 1.0
    x0 = int(gx)
    y0 = int(gy)
    z0 = int(gz)
    fx = gx - x0
    fy = gy - y0
    fz = gz - z0
    c00 = vol[x0, y0, z0] * (1 - fx) + vol[x0 + 1, y0, z0] * fx
    c10 = vol[x0, y0 + 1, z0] * (1 - fx) + vol[x0 + 1, y0 + 1, z0] * fx
    c01 = vol[x0, y0, z0 + 1] * (1 - fx) + vol[x0 + 1, y0, z0 + 1] * fx
    c11 = vol[x0, y0 + 1, z0 + 1] * (1 - fx) + vol[x0 + 1, y0 + 1, z0 + 1] * fx
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    return c0 * (1 - fz) + c1 * fz


@njit(parallel=True, cache=True, fastmath=True)
def _raycast(tsdf, weight, origin, vs, R, t, fx, fy, cx, cy, w, h, trunc, z_near, z_far):
    V = np.zeros((h, w, 3), np.float32)
    N = np.zeros((h, w, 3), np.float32)
    """Rays march only inside the volume (it reads as empty outside), and cross empty space on
    one voxel read per step instead of the eight a trilinear sample takes."""
    nx, ny, nz = tsdf.shape
    dims = (nx, ny, nz)
    for v in prange(h):
        for u in range(w):
            dcx = (u - cx) / fx
            dcy = (v - cy) / fy
            # direction in world, parametrised by camera z (so t below is z-depth)
            dx = R[0, 0] * dcx + R[0, 1] * dcy + R[0, 2]
            dy = R[1, 0] * dcx + R[1, 1] * dcy + R[1, 2]
            dz = R[2, 0] * dcx + R[2, 1] * dcy + R[2, 2]
            ray_len = np.sqrt(dx * dx + dy * dy + dz * dz)
            zz = z_near
            prev_f = 1.0
            # where the ray enters and leaves the volume
            enter = -1e30
            leave = 1e30
            for a, da in ((0, dx), (1, dy), (2, dz)):
                g0 = (t[a] - origin[a]) / vs - 0.5
                gd = da / vs
                if abs(gd) < 1e-6:
                    gd = 1e-6
                za = -g0 / gd
                zb = (dims[a] - 1 - g0) / gd
                enter = max(enter, min(za, zb))
                leave = min(leave, max(za, zb))
            leave += 1e-4
            z_end = min(z_far, leave) if enter < leave else zz
            # whole empty-space steps up to the volume: the same sample points as without it
            big = trunc * 0.8 / ray_len
            if enter > zz:
                zz += np.floor((enter - zz) / big) * big
            prev_z = zz
            coarse = False  # prev_f came from the nearest voxel only
            while zz < z_end:
                gx = (t[0] + dx * zz - origin[0]) / vs - 0.5
                gy = (t[1] + dy * zz - origin[1]) / vs - 0.5
                gz = (t[2] + dz * zz - origin[2]) / vs - 0.5
                f = 1.0
                near = False
                if gx >= 0 and gy >= 0 and gz >= 0 and gx < nx - 1 and gy < ny - 1 and gz < nz - 1:
                    near = tsdf[int(gx + 0.5), int(gy + 0.5), int(gz + 0.5)] < 1.0
                    if near:
                        f = _trilinear(tsdf, gx, gy, gz)
                if f < 0.0 and prev_f > 0.0:
                    if _trilinear(weight, gx, gy, gz) <= 0.0:
                        break
                    if coarse:
                        prev_f = max(_trilinear(tsdf, (t[0] + dx * prev_z - origin[0]) / vs - 0.5,
                                                (t[1] + dy * prev_z - origin[1]) / vs - 0.5,
                                                (t[2] + dz * prev_z - origin[2]) / vs - 0.5), 1e-6)
                    zs = prev_z - prev_f * (zz - prev_z) / (f - prev_f)
                    px = t[0] + dx * zs
                    py = t[1] + dy * zs
                    pz = t[2] + dz * zs
                    gx = (px - origin[0]) / vs - 0.5
                    gy = (py - origin[1]) / vs - 0.5
                    gz = (pz - origin[2]) / vs - 0.5
                    ngx = _trilinear(tsdf, gx + 1, gy, gz) - _trilinear(tsdf, gx - 1, gy, gz)
                    ngy = _trilinear(tsdf, gx, gy + 1, gz) - _trilinear(tsdf, gx, gy - 1, gz)
                    ngz = _trilinear(tsdf, gx, gy, gz + 1) - _trilinear(tsdf, gx, gy, gz - 1)
                    nn = np.sqrt(ngx * ngx + ngy * ngy + ngz * ngz)
                    if nn > 0:
                        V[v, u, 0] = px
                        V[v, u, 1] = py
                        V[v, u, 2] = pz
                        N[v, u, 0] = ngx / nn
                        N[v, u, 1] = ngy / nn
                        N[v, u, 2] = ngz / nn
                    break
                if f < 0.0:  # started inside (behind a surface): no front-facing hit
                    break
                prev_f = f
                prev_z = zz
                coarse = not near
                # step: far from surface take big steps, near it small ones (in z units)
                step = max(f * trunc * 0.8, vs * 0.5) / ray_len
                zz += step
    return V, N
