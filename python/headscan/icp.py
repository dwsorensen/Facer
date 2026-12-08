"""Frame-to-model pose tracking: projective data association + point-to-plane ICP.

For each pixel of the new frame (camera-frame point v, normal n) we transform it with the
current pose guess into the world, project it into the model view (a ray-cast of the fused
volume from the previous pose), and pair it with the model point m and normal nm found at that
pixel. The residual is the distance from the point to the model's tangent plane,
r = (R v + t - m) . nm. Linearising a small world-frame twist (omega, upsilon) gives
r(xi) ~ r + [ (p x nm)^T , nm^T ] xi, and one Gauss-Newton step solves the 6x6 system
(sum w J J^T) xi = -sum w J r. Coarse-to-fine over an image pyramid.

The pairing loop is per-pixel (a Metal kernel later); the 6x6 solve stays on the CPU.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True, fastmath=True)
def _accumulate(Vc, Nc, R, t, Vm, Nm, Rp, tp, fx, fy, cx, cy, dist_thr, cos_thr, huber, piv, roi):
    h, w, _ = Vc.shape
    hm, wm, _ = Vm.shape
    rows = np.zeros((h, 29))   # 21 upper-triangle of A, 6 of b, sum r^2, count
    for v in prange(h):
        J = np.empty(6)
        for u in range(w):
            vz = Vc[v, u, 2]
            if vz <= 0.0:
                continue
            nx0 = Nc[v, u, 0]
            ny0 = Nc[v, u, 1]
            nz0 = Nc[v, u, 2]
            if nx0 == 0.0 and ny0 == 0.0 and nz0 == 0.0:
                continue
            # point and normal in world with current estimate
            px = R[0, 0] * Vc[v, u, 0] + R[0, 1] * Vc[v, u, 1] + R[0, 2] * vz + t[0]
            py = R[1, 0] * Vc[v, u, 0] + R[1, 1] * Vc[v, u, 1] + R[1, 2] * vz + t[1]
            pz = R[2, 0] * Vc[v, u, 0] + R[2, 1] * Vc[v, u, 1] + R[2, 2] * vz + t[2]
            if roi[3] > 0.0:  # only points within roi[3] of roi[:3] (head-only tracking)
                ddx = px - roi[0]
                ddy = py - roi[1]
                ddz = pz - roi[2]
                if ddx * ddx + ddy * ddy + ddz * ddz > roi[3] * roi[3]:
                    continue
            nwx = R[0, 0] * nx0 + R[0, 1] * ny0 + R[0, 2] * nz0
            nwy = R[1, 0] * nx0 + R[1, 1] * ny0 + R[1, 2] * nz0
            nwz = R[2, 0] * nx0 + R[2, 1] * ny0 + R[2, 2] * nz0
            # project into the model view (camera at Rp, tp)
            qx = px - tp[0]
            qy = py - tp[1]
            qz = pz - tp[2]
            cxx = Rp[0, 0] * qx + Rp[1, 0] * qy + Rp[2, 0] * qz
            cyy = Rp[0, 1] * qx + Rp[1, 1] * qy + Rp[2, 1] * qz
            czz = Rp[0, 2] * qx + Rp[1, 2] * qy + Rp[2, 2] * qz
            if czz <= 0.05:
                continue
            uu = int(fx * cxx / czz + cx + 0.5)
            vv = int(fy * cyy / czz + cy + 0.5)
            if uu < 0 or uu >= wm or vv < 0 or vv >= hm:
                continue
            mx = Vm[vv, uu, 0]
            my = Vm[vv, uu, 1]
            mz = Vm[vv, uu, 2]
            mnx = Nm[vv, uu, 0]
            mny = Nm[vv, uu, 1]
            mnz = Nm[vv, uu, 2]
            if mnx == 0.0 and mny == 0.0 and mnz == 0.0:
                continue
            ex = px - mx
            ey = py - my
            ez = pz - mz
            if ex * ex + ey * ey + ez * ez > dist_thr * dist_thr:
                continue
            if nwx * mnx + nwy * mny + nwz * mnz < cos_thr:
                continue
            r = ex * mnx + ey * mny + ez * mnz
            ar = abs(r)
            wt = 1.0 if ar <= huber else huber / ar
            ax_ = px - piv[0]
            ay_ = py - piv[1]
            az_ = pz - piv[2]
            J0 = ay_ * mnz - az_ * mny
            J1 = az_ * mnx - ax_ * mnz
            J2 = ax_ * mny - ay_ * mnx
            J[0] = J0
            J[1] = J1
            J[2] = J2
            J[3] = mnx
            J[4] = mny
            J[5] = mnz
            k = 0
            for a in range(6):
                for b in range(a, 6):
                    rows[v, k] += wt * J[a] * J[b]
                    k += 1
            for a in range(6):
                rows[v, 21 + a] += wt * J[a] * r
            rows[v, 27] += r * r
            rows[v, 28] += 1.0
    return rows.sum(axis=0)


def _unpack(acc):
    A = np.zeros((6, 6))
    k = 0
    for a in range(6):
        for b in range(a, 6):
            A[a, b] = A[b, a] = acc[k]
            k += 1
    return A, acc[21:27].copy(), acc[27], acc[28]


def exp_so3(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def log_so3(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-9:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def track(levels_meas, levels_model, intr_levels, T_init, T_model, iters=(4, 5, 8),
          dist_thr=(0.03, 0.02, 0.012), cos_thr=0.7, huber=0.003, sigma_data=0.0015,
          R_prior=None, sigma_prior_rad=None, pivot=None, roi=None):
    """Estimate world<-camera pose of the new frame.

    levels_meas / levels_model: lists (coarse first) of (V, N) maps. Measured maps are in the
    camera frame, model maps in the world frame as seen from T_model.
    R_prior (optional): predicted world<-camera rotation (from the gyro) with std sigma_prior_rad;
    it only matters in directions the geometry leaves unconstrained (e.g. spinning about the axis
    of a round skull), because the data term is many orders of magnitude stiffer elsewhere.
    pivot: point the rotation increments turn about (use the head centre: it decouples rotation
    from translation and makes the conditioning numbers meaningful).
    roi: optional (x, y, z, radius) in world: only measured points inside this sphere are used.
    Returns (T, info) with info = dict(rms, n, min_eig, ...).
    """
    piv = np.zeros(3) if pivot is None else np.asarray(pivot, float)
    roi_a = np.zeros(4) if roi is None else np.asarray(roi, float)
    T = T_init.copy()
    Rp = T_model[:3, :3].copy()
    tp = T_model[:3, 3].copy()
    info = {}
    for lvl, ((Vc, Nc), (Vm, Nm), intr, n_it, dthr) in enumerate(
            zip(levels_meas, levels_model, intr_levels, iters, dist_thr)):
        for _ in range(n_it):
            acc = _accumulate(Vc, Nc, T[:3, :3].copy(), T[:3, 3].copy(), Vm, Nm, Rp, tp,
                              intr.fx, intr.fy, intr.cx, intr.cy, dthr, cos_thr, huber, piv, roi_a)
            A, b, sse, n = _unpack(acc)
            if n < 50:
                info.update(ok=False, n=int(n))
                return T, info
            A /= sigma_data ** 2
            b /= sigma_data ** 2
            if R_prior is not None and sigma_prior_rad:
                e = log_so3(T[:3, :3] @ R_prior.T)   # current rotation minus prior (left, world frame)
                A[:3, :3] += np.eye(3) / sigma_prior_rad ** 2
                b[:3] += e / sigma_prior_rad ** 2
            # condition the solve; Levenberg-style damping keeps tiny steps in weak directions
            A_d = A + 1e-6 * np.trace(A) / 6 * np.eye(6)
            xi = -np.linalg.solve(A_d, b)
            dR = exp_so3(xi[:3])
            T[:3, :3] = dR @ T[:3, :3]
            T[:3, 3] = dR @ (T[:3, 3] - piv) + piv + xi[3:]
            if np.linalg.norm(xi[:3]) < 1e-6 and np.linalg.norm(xi[3:]) < 1e-6:
                break
        info = dict(ok=True, n=int(n), rms=float(np.sqrt(sse / n)), level=lvl)
    # conditioning of the finest data term alone (geometry only), normalised per point,
    # with rotations scaled by 0.1 m so all six directions are in comparable units
    Ad = _unpack(acc)[0] / max(n, 1)
    S = np.diag([10.0, 10.0, 10.0, 1, 1, 1])
    ev = np.linalg.eigvalsh(S @ Ad @ S)
    info["min_eig"] = float(ev[0])
    info["eig_ratio"] = float(ev[0] / ev[-1])
    return T, info
