"""A person-shaped guess for space the camera never saw.

Unobserved space (closing.observed() is False) used to be decided only by whether the observed
surface encloses it (closing.py). That decides inside vs outside well, but not *shape*: where
the back of the head was never seen, the closed surface followed whatever the enclosure rays
happened to do (flat slabs, cones, bits of chair). Now:

1. radial_map: the person's outer surface as a radius r(height, angle) around the head's
   vertical axis (placed by a circle fit to the cranium). Observed bins take the outermost
   observed radius. Unseen bins take a fitted skull ellipsoid + neck cylinder (typical adult
   proportions as soft priors), plus the data's departure from that template interpolated
   from the nearest observed bins (screened, reach RESIDUAL_REACH). Capped by observed empty space.
2. template_field: per voxel, (radius - r) / scale.
3. fill_unobserved: unobserved voxels start from that field and relax by screened diffusion
   with observed voxels held fixed: near data (a hole in the cheek) the surface continues
   smoothly across; far from it (the back of the head) the template shape wins.

Measured (scripts/hole_bench.py, synthetic head, true poses, 1.5 mm): surface error inside
erased patches, old enclosure rule -> this: cheek 1.73 -> 0.79 mm RMS, under the nose 2.72 ->
0.93, side of the head 6.49 -> 1.63, 10 cm patch on the back 21.1 -> 8.2.

template_field and relax are explicit per-voxel loops: the reference for the Metal kernels
prior_field / prior_relax. radial_map runs on the CPU (ShapePrior.swift).
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

RESIDUAL_REACH = 0.03   # how far the data's departure from the skull template carries into unseen space, m


def _basis(up):
    """Orthonormal (e1, up, e3) with e3 roughly world z made horizontal."""
    up = np.asarray(up, float) / np.linalg.norm(up)
    e3 = np.array([0, 0, 1.0]) - up * up[2]
    if np.linalg.norm(e3) < 1e-3:
        e3 = np.array([1.0, 0, 0]) - up * up[0]
    e3 /= np.linalg.norm(e3)
    e1 = np.cross(up, e3)
    return np.stack([e1, up, e3])      # rows


def radial_map(vol, up, cut_height, min_w=0.5, n_theta=180, dh=0.002, iters=4000, verbose=False):
    """The person's outer surface as radius r(height, angle) around the head's vertical axis.

    Observed bins take the outermost observed surface radius; the rest are filled by harmonic
    interpolation (Jacobi, angle periodic), so a side never seen closes as a smooth continuation
    of the sides that were, and are capped by observed empty space. Above the crown r = 0.
    Returns dict(c, B, h0, dh, r[nh, n_theta], observed[nh, n_theta]) or None.
    """
    from .closing import observed
    from .refine import head_centre

    B = _basis(up)
    c, top = head_centre(vol, up)
    surf = (vol.weight >= min_w) & (np.abs(vol.tsdf) < 0.3)
    L = (vol.world_points(np.nonzero(surf)) - c) @ B.T
    # the axis through the centre of the cranium's cross-section: a circle fitted to the band
    # 3-14 cm below the crown (the median of the points is near the face if only the front was seen)
    cc = _circle_centre(L, top - c @ B[1])
    if cc is not None:
        c = c + cc[0] * B[0] + cc[1] * B[2]
        L = L - np.array([cc[0], 0.0, cc[1]])
    rho = np.hypot(L[:, 0], L[:, 2])
    h0 = cut_height - c @ (B[1]) - 0.01
    h1 = top - c @ B[1] + 0.004
    nh = int(np.ceil((h1 - h0) / dh))
    if nh < 10 or len(L) < 1000:
        return None
    keep = (rho < 0.30) & (L[:, 1] >= h0) & (L[:, 1] < h1)
    L, rho = L[keep], rho[keep]
    th = np.arctan2(L[:, 0], L[:, 2])
    it = ((th + np.pi) / (2 * np.pi) * n_theta).astype(int) % n_theta
    ih = ((L[:, 1] - h0) / dh).astype(int)
    r_obs = np.zeros((nh, n_theta))
    cnt = np.zeros((nh, n_theta))
    np.maximum.at(r_obs, (ih, it), rho)
    np.add.at(cnt, (ih, it), 1)
    obs = cnt >= 2
    # upper bound from confidently empty space
    free = observed(vol.tsdf, vol.weight, min_w) & (vol.tsdf >= 0.99)
    Lf = (vol.world_points(np.nonzero(free)) - c) @ B.T
    rf = np.hypot(Lf[:, 0], Lf[:, 2])
    kf = (rf < 0.35) & (Lf[:, 1] >= h0) & (Lf[:, 1] < h1)
    Lf, rf = Lf[kf], rf[kf]
    itf = ((np.arctan2(Lf[:, 0], Lf[:, 2]) + np.pi) / (2 * np.pi) * n_theta).astype(int) % n_theta
    ihf = ((Lf[:, 1] - h0) / dh).astype(int)
    r_free = np.full((nh, n_theta), np.inf)
    np.minimum.at(r_free, (ihf, itf), rf)
    r_obs[obs] = np.minimum(r_obs[obs], r_free[obs])
    # shape for the unseen parts: a fitted skull + neck; harmonic interpolation fills only the
    # difference between the data and it, so the fill meets the data without a seam
    hs = h0 + (np.arange(nh) + 0.5) * dh
    ths = (np.arange(n_theta) + 0.5) / n_theta * 2 * np.pi - np.pi
    tpl, q = _fit_radial_template(r_obs, obs, hs, ths, top - c @ B[1], verbose)
    r = tpl + _harmonic_fill(np.where(obs, r_obs - tpl, 0.0), obs, n_theta, dh, iters, 1.0 / RESIDUAL_REACH ** 2)
    r = np.minimum(r, np.maximum(r_free - 0.002, 0.0))
    r[-1, :] = 0.0
    if verbose:
        print(f"  radial map: {nh} x {n_theta} bins, {obs.mean() * 100:.0f}% observed")
    return dict(c=c, B=B, h0=h0, dh=dh, r=r.astype(np.float32), observed=obs)


def _template_radii(q, hs, ths):
    """Radius along each (height, angle) ray from the axis to a skull ellipsoid unioned with a
    neck cylinder. q: ex, ey, ez, a, b, c, yaw, neck radius, neck dx, neck dz."""
    ex, ey, ez, a, b, c, yaw, rn, nx, nz = q
    H, T = np.meshgrid(hs, ths, indexing="ij")
    dx, dz = np.sin(T), np.cos(T)
    cs, sn = np.cos(yaw), np.sin(yaw)
    # ray p = t (dx, dz) against the ellipse of the cross-section at height H
    s2 = np.clip(1 - ((H - ey) / b) ** 2, 0, None)
    ux, uz = cs * dx + sn * dz, -sn * dx + cs * dz          # direction in the ellipse frame
    ox, oz = cs * (-ex) + sn * (-ez), -sn * (-ex) + cs * (-ez)
    A = (ux / a) ** 2 + (uz / c) ** 2
    Bq = 2 * (ox * ux / a ** 2 + oz * uz / c ** 2)
    C = (ox / a) ** 2 + (oz / c) ** 2 - s2
    disc = Bq ** 2 - 4 * A * C
    r_head = np.where((disc > 0) & (s2 > 0), (-Bq + np.sqrt(np.clip(disc, 0, None))) / (2 * A), 0.0)
    # neck: circle (nx, nz, rn) below the skull centre
    B2 = 2 * (-(nx * dx + nz * dz))
    C2 = nx ** 2 + nz ** 2 - rn ** 2
    d2 = B2 ** 2 - 4 * C2
    r_neck = np.where((H < ey) & (d2 > 0), (-B2 + np.sqrt(np.clip(d2, 0, None))) / 2, 0.0)
    return np.maximum(np.maximum(r_head, r_neck), 0.0)


def _fit_radial_template(r_obs, obs, hs, ths, top_h, verbose=False):
    """Fit _template_radii to the observed bins of the head and neck (robust, with typical
    adult proportions as soft priors)."""
    q0 = np.array([0.0, top_h - 0.11, 0.0, 0.078, 0.112, 0.098, 0.0, 0.058, 0.0, -0.01])
    sig = np.array([0.03, 0.02, 0.03, 0.010, 0.012, 0.012, np.inf, 0.010, 0.02, 0.02])
    lo = np.array([-0.05, top_h - 0.16, -0.05, 0.06, 0.09, 0.075, -np.pi, 0.04, -0.04, -0.06])
    hi = np.array([0.05, top_h - 0.08, 0.05, 0.12, 0.14, 0.13, np.pi, 0.08, 0.04, 0.05])
    H = np.broadcast_to(hs[:, None], obs.shape)
    m = obs & (H > top_h - 0.26)
    f = 0.006
    fin = np.isfinite(sig)
    w = np.sqrt(max(m.sum(), 1)) * f * 0.5

    def res(q):
        d = (_template_radii(q, hs, ths) - r_obs)[m]
        rd = np.sign(d) * np.sqrt(2 * f * f * (np.sqrt(1 + (d / f) ** 2) - 1))
        return np.concatenate([rd, (q[fin] - q0[fin]) / sig[fin] * w])

    best = None
    for yaw in (0.0, np.pi / 2):
        q = q0.copy()
        q[6] = yaw
        qq, cost = lm_fit(res, q, lo, hi)
        if best is None or cost < best[1]:
            best = (qq, cost)
    q = best[0]
    if verbose:
        e = np.abs(_template_radii(q, hs, ths) - r_obs)[m]
        print(f"  skull {q[3] * 2e3:.0f} x {q[5] * 2e3:.0f} x {q[4] * 2e3:.0f} mm (w x d x h), yaw {np.degrees(q[6]):.0f}, "
              f"neck {q[7] * 2e3:.0f} mm; median |data - template| {np.median(e) * 1e3:.1f} mm")
    return _template_radii(q, hs, ths), q


def lm_fit(res, q, lo, hi, iters=60, step=1e-5):
    """Levenberg-Marquardt with a forward-difference Jacobian, steps clipped to the bounds.
    Small on purpose: ShapePrior.swift has the same loop. Returns (q, 0.5 * |res|^2)."""
    q = np.clip(np.asarray(q, float), lo, hi)
    r = res(q)
    cost = 0.5 * r @ r
    lam = 1e-3
    for _ in range(iters):
        J = np.empty((len(r), len(q)))
        for k in range(len(q)):
            dq = q.copy()
            dq[k] += step
            J[:, k] = (res(dq) - r) / step
        A = J.T @ J
        g = J.T @ r
        improved = False
        for _ in range(10):
            delta = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
            qn = np.clip(q + delta, lo, hi)
            rn = res(qn)
            cn = 0.5 * rn @ rn
            if cn < cost:
                q, r, cost = qn, rn, cn
                lam = max(lam / 3, 1e-9)
                improved = True
                break
            lam *= 4
        if not improved or np.max(np.abs(delta)) < 1e-7:
            break
    return q, cost


def _circle_centre(L, top_h):
    """Robust algebraic circle fit (lx, lz) to points 3-14 cm below the crown; None if implausible."""
    band = L[(L[:, 1] < top_h - 0.03) & (L[:, 1] > top_h - 0.14) & (np.hypot(L[:, 0], L[:, 2]) < 0.2)]
    if len(band) < 200:
        return None
    x, z = band[:, 0], band[:, 2]
    keep = np.ones(len(x), bool)
    for _ in range(5):
        A = np.stack([x[keep], z[keep], np.ones(keep.sum())], 1)
        sol, *_ = np.linalg.lstsq(A, x[keep] ** 2 + z[keep] ** 2, rcond=None)
        a, b = sol[0] / 2, sol[1] / 2
        R = np.sqrt(max(sol[2] + a * a + b * b, 0))
        keep = np.abs(np.hypot(x - a, z - b) - R) < 0.015
        if keep.sum() < 100:
            return None
    if not 0.06 < R < 0.14 or np.hypot(a, b) > 0.08:
        return None
    return a, b


@njit(cache=True)
def _harmonic_fill(r_obs, obs, n_theta, dh, iters, screen=0.0):
    """Jacobi relaxation of the Laplacian in (height, arc length) with observed bins and the
    top row (r = 0) fixed; angle periodic, bottom row Neumann. Starts from each row's mean.
    screen = 1 / L^2 pulls the result towards 0 beyond ~L (metres) from the fixed bins."""
    nh = r_obs.shape[0]
    r = r_obs.copy()
    for i in range(nh):
        s = 0.0
        n = 0
        for j in range(n_theta):
            if obs[i, j]:
                s += r_obs[i, j]
                n += 1
        m = s / n if n > 0 and screen == 0.0 else 0.0
        for j in range(n_theta):
            if not obs[i, j]:
                r[i, j] = m
    for j in range(n_theta):
        r[nh - 1, j] = 0.0
    # weights: arc length of one angle step at ~9 cm vs dh
    ds = 2 * np.pi * 0.09 / n_theta
    wa = 1.0 / (ds * ds)
    wh = 1.0 / (dh * dh)
    tmp = r.copy()
    for _ in range(iters):
        for i in range(nh - 1):
            for j in range(n_theta):
                if obs[i, j]:
                    tmp[i, j] = r[i, j]
                    continue
                jl = (j - 1) % n_theta
                jr = (j + 1) % n_theta
                up = r[i + 1, j]
                dn = r[i - 1, j] if i > 0 else r[i + 1, j]
                tmp[i, j] = (wa * (r[i, jl] + r[i, jr]) + wh * (up + dn)) / (2 * wa + 2 * wh + screen)
        for i in range(nh - 1):
            for j in range(n_theta):
                r[i, j] = tmp[i, j]
    return r


@njit(parallel=True, cache=True)
def template_field(origin, voxel, nx, ny, nz, B, c, h0, dh, R, scale):
    """(radius - r(height, angle)) / scale, clamped to [-1, 1], for every voxel centre (r
    interpolated bilinearly; above the map: outside; below it: the bottom row)."""
    nh, nt = R.shape
    out = np.empty((nx, ny, nz), np.float32)
    for i in prange(nx):
        px = origin[0] + (i + 0.5) * voxel - c[0]
        for j in range(ny):
            py = origin[1] + (j + 0.5) * voxel - c[1]
            for k in range(nz):
                pz = origin[2] + (k + 0.5) * voxel - c[2]
                lx = B[0, 0] * px + B[0, 1] * py + B[0, 2] * pz
                ly = B[1, 0] * px + B[1, 1] * py + B[1, 2] * pz
                lz = B[2, 0] * px + B[2, 1] * py + B[2, 2] * pz
                fh = (ly - h0) / dh - 0.5
                if fh > nh - 1:
                    out[i, j, k] = 1.0
                    continue
                if fh < 0.0:
                    fh = 0.0
                ft = (np.arctan2(lx, lz) + np.pi) / (2 * np.pi) * nt - 0.5
                i0 = int(np.floor(fh))
                i1 = min(i0 + 1, nh - 1)
                th = fh - i0
                j0f = np.floor(ft)
                tt = ft - j0f
                j0 = int(j0f) % nt
                j1 = (j0 + 1) % nt
                r = (R[i0, j0] * (1 - tt) + R[i0, j1] * tt) * (1 - th) + (R[i1, j0] * (1 - tt) + R[i1, j1] * tt) * th
                d = (np.sqrt(lx * lx + lz * lz) - r) / scale
                out[i, j, k] = min(max(d, -1.0), 1.0)
    return out


@njit(parallel=True, cache=True)
def relax(F, P, fixed, alpha, out):
    """One Jacobi step of screened diffusion on the free voxels:
    F <- (1 - alpha) * mean(6 neighbours) + alpha * P. Fixed voxels are copied."""
    nx, ny, nz = F.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if fixed[i, j, k]:
                    out[i, j, k] = F[i, j, k]
                    continue
                s = 0.0
                n = 0
                if i > 0:
                    s += F[i - 1, j, k]
                    n += 1
                if i < nx - 1:
                    s += F[i + 1, j, k]
                    n += 1
                if j > 0:
                    s += F[i, j - 1, k]
                    n += 1
                if j < ny - 1:
                    s += F[i, j + 1, k]
                    n += 1
                if k > 0:
                    s += F[i, j, k - 1]
                    n += 1
                if k < nz - 1:
                    s += F[i, j, k + 1]
                    n += 1
                out[i, j, k] = (1.0 - alpha) * s / n + alpha * P[i, j, k]


def diffusion_steps(voxel, reach):
    """(alpha, iterations) for relax(): screening length `reach` metres at this voxel size."""
    k = (reach / voxel) ** 2
    return 1.0 / (1.0 + 6.0 * k), int(max(300, 20 * k)) // 2 * 2


RELAX_VOXEL = 0.0015   # the diffusion runs on a grid no finer than this (its length scale is 6 mm)
FINE_STEPS = 32        # ... then this many steps at full resolution


def relax_factor(voxel):
    """How many fine voxels per side make one cell of the diffusion grid."""
    return max(1, int(round(RELAX_VOXEL / voxel)))


@njit(parallel=True, cache=True)
def downsample_seen(F, seen, f, Fc, fixed):
    """Cells of f^3 voxels: fixed where most voxels were observed, with their mean value."""
    nx, ny, nz = F.shape
    cx, cy, cz = Fc.shape
    for a in prange(cx):
        for b in range(cy):
            for c in range(cz):
                s = 0.0
                n = 0
                m = 0
                for i in range(a * f, min(a * f + f, nx)):
                    for j in range(b * f, min(b * f + f, ny)):
                        for k in range(c * f, min(c * f + f, nz)):
                            m += 1
                            if seen[i, j, k]:
                                s += F[i, j, k]
                                n += 1
                if 2 * n >= m:
                    Fc[a, b, c] = s / n
                    fixed[a, b, c] = True
                else:
                    fixed[a, b, c] = False


@njit(parallel=True, cache=True)
def upsample_unseen(F, seen, Fc, f):
    """Unobserved voxels of F <- trilinear interpolation of the cell grid Fc (cell centres)."""
    nx, ny, nz = F.shape
    cx, cy, cz = Fc.shape
    for i in prange(nx):
        px = (i + 0.5) / f - 0.5
        x0 = min(max(int(np.floor(px)), 0), cx - 1)
        x1 = min(x0 + 1, cx - 1)
        tx = min(max(px - x0, 0.0), 1.0)
        for j in range(ny):
            py = (j + 0.5) / f - 0.5
            y0 = min(max(int(np.floor(py)), 0), cy - 1)
            y1 = min(y0 + 1, cy - 1)
            ty = min(max(py - y0, 0.0), 1.0)
            for k in range(nz):
                if seen[i, j, k]:
                    continue
                pz = (k + 0.5) / f - 0.5
                z0 = min(max(int(np.floor(pz)), 0), cz - 1)
                z1 = min(z0 + 1, cz - 1)
                tz = min(max(pz - z0, 0.0), 1.0)
                F[i, j, k] = (((Fc[x0, y0, z0] * (1 - tz) + Fc[x0, y0, z1] * tz) * (1 - ty)
                               + (Fc[x0, y1, z0] * (1 - tz) + Fc[x0, y1, z1] * tz) * ty) * (1 - tx)
                              + ((Fc[x1, y0, z0] * (1 - tz) + Fc[x1, y0, z1] * tz) * (1 - ty)
                                 + (Fc[x1, y1, z0] * (1 - tz) + Fc[x1, y1, z1] * tz) * ty) * tx)


def fill_prior(F, seen, origin, voxel, rm, scale, reach):
    """F with its unobserved voxels filled from the radial map rm (radial_map()): the template
    field relaxed from the observed data by screened diffusion with screening length `reach`.
    On grids finer than RELAX_VOXEL the diffusion runs on cells of relax_factor() voxels and is
    interpolated back (1280 Jacobi steps over 165 M voxels at 0.75 mm took 23 s on the Mac GPU;
    the coarse grid needs 320 over 1/8 the cells)."""
    nx, ny, nz = F.shape
    f = relax_factor(voxel)
    args = (rm["B"], rm["c"], rm["h0"], rm["dh"], rm["r"], scale)
    if f == 1:
        P = template_field(origin, voxel, nx, ny, nz, *args)
        alpha, iters = diffusion_steps(voxel, reach)
        return fill_unobserved(F, seen, P, alpha, iters)
    cdims = (-(-nx // f), -(-ny // f), -(-nz // f))
    h = voxel * f
    Pc = template_field(origin, h, *cdims, *args)
    Fc = Pc.copy()
    fixed = np.zeros(cdims, bool)
    downsample_seen(F, seen, f, Fc, fixed)
    alpha, iters = diffusion_steps(h, reach)
    Fc = fill_unobserved(Fc, fixed, Pc, alpha, iters)
    out = F.copy()
    upsample_unseen(out, seen, Fc, f)
    # a few fine steps settle the seam between observed voxels and the interpolated cells
    alpha, _ = diffusion_steps(voxel, reach)
    Pf = template_field(origin, voxel, nx, ny, nz, *args)
    return fill_unobserved(out, seen, Pf, alpha, FINE_STEPS, init=False)


def fill_unobserved(F, seen, P, alpha=0.01, iters=300, init=True):
    """F with unobserved voxels relaxed from the prior P (observed voxels fixed); init: start
    the unobserved voxels from P (else from F)."""
    A = F.copy()
    if init:
        A[~seen] = P[~seen]
    Bf = np.empty_like(A)
    for _ in range(iters // 2):
        relax(A, P, seen, np.float32(alpha), Bf)
        relax(Bf, P, seen, np.float32(alpha), A)
    return A
