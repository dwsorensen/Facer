"""Fused volume -> closed (watertight), printable mesh.

Closing rule: every voxel the sensor never saw is treated as solid. Observed empty space
(+1) and the observed surface band keep their values. So the extracted surface is the
observed skin wherever there was data, and elsewhere the boundary of the space the camera
proved empty, which closes holes (hair dropouts, under the chin, inside the ears) with the
tightest shape consistent with what was seen. A horizontal cut below the chin closes the neck
with a flat base, and padding the volume with "empty" guarantees the surface is closed.
Hole-filled regions are smoothed separately so they don't show voxel steps.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter

from .tsdf import TSDFVolume


# unobserved space: "prior" (prior.py) or "enclosure" (closing.py only); reach: how far observed
# data carry into a hole before the prior takes over (screened diffusion length), metres
CLOSING = {"mode": "prior", "reach": 0.006, "scale_trunc": 1.0}


def closed_field(vol: TSDFVolume, up, cut_height, min_weight=0.5, fill_blur_vox=1.5, thin_mm=0.0, drape_mm=0.0,
                 top=None):
    """Signed field (negative inside). Unobserved space: the person-shaped prior relaxed from
    the observed data (prior.py), or if no template fits, solid only where the observed
    surface encloses it (closing.py). Everything below the cut is empty. thin_mm: clean_thin;
    drape_mm, top (crown height along up): drape() below the chin."""
    from .closing import observed, unseen_field

    F = vol.tsdf.copy()
    seen = observed(vol.tsdf, vol.weight, min_weight)
    rm = None
    if CLOSING["mode"] == "prior":
        from .prior import fill_prior, radial_map
        rm = radial_map(vol, up, cut_height, min_weight, verbose=True)
    if rm is not None:
        F = fill_prior(F, seen, vol.origin, vol.voxel, rm, vol.trunc * CLOSING["scale_trunc"], CLOSING["reach"])
    else:
        F[~seen] = unseen_field(vol.tsdf, vol.weight, vol.voxel, min_weight)[~seen]
    # smooth only where data is thin, so fills are not staircased but observed detail is kept
    if fill_blur_vox > 0:
        Fb = gaussian_filter(F, fill_blur_vox)
        conf = np.where(seen, np.clip(vol.weight / 4.0, 0, 1), 0.0)
        F = conf * F + (1 - conf) * Fb
    # cut plane: positive (empty) below cut_height measured along `up`
    ax = [(vol.origin[a] + (np.arange(vol.dims[a], dtype=np.float32) + 0.5) * vol.voxel) * up[a] for a in range(3)]
    h = ax[0][:, None, None] + ax[1][None, :, None] + ax[2][None, None, :]
    F = np.maximum(F, (cut_height - h) / vol.trunc)
    if thin_mm > 0:
        F = clean_thin(F, thin_mm / 1000 / vol.voxel, 0.5 * vol.voxel / vol.trunc)
    if drape_mm > 0 and top is not None:
        F = drape(F, h, top, cut_height, drape_mm / 1000 / vol.voxel, vol.trunc)
    return np.pad(F, 1, constant_values=1.0), seen


# drape(): where the body finish starts and where it is complete, metres below the crown (the
# chin is ~21-23 cm below the crown, hair or hood included), and its blur relative to the opening
DRAPE_FROM, DRAPE_FULL, DRAPE_BLUR = 0.22, 0.26, 0.75


def drape(F, h, top, cut_height, r_vox, trunc):
    """Body finish, like the simplified drapery of a sculpted bust: below the chin, an opening at
    r (repeated small balls, ~ one ball of r) removes collar flaps, strings and fabric clutter
    thinner than 2r, then a Gaussian blur (sigma DRAPE_BLUR * r) smooths what is left. Clothing
    is fused with head-aligned poses (refine.py), so it is both rough and slightly doubled; the
    head is untouched. Blended in by height over DRAPE_FROM..DRAPE_FULL (smoothstep); the cut
    is applied again so the base stays flat.
    On the real scans (0.75 mm, 4 mm): HANDOFF.md, Dec 8. MeshExtractor (drape_blend) mirrors it."""
    F = F.astype(np.float32)
    n = max(1, int(round(r_vox / 3)))
    o = ball(r_vox / n)
    X, Y = F.copy(), np.empty_like(F)
    for take_max in (True, False):
        for _ in range(n):
            morph(X, o, take_max, Y)
            X, Y = Y, X
    X = gaussian_filter(X, DRAPE_BLUR * r_vox)
    b = np.clip(((top - DRAPE_FROM) - h) / (DRAPE_FULL - DRAPE_FROM), 0, 1).astype(np.float32)
    b = b * b * (3 - 2 * b)
    return np.maximum((1 - b) * F + b * X, (cut_height - h) / trunc).astype(np.float32)


def ball(r):
    """Integer offsets within r voxels, without the centre (MeshOps.ball)."""
    n = int(r)
    return np.array([(i, j, k) for i in range(-n, n + 1) for j in range(-n, n + 1) for k in range(-n, n + 1)
                     if (i, j, k) != (0, 0, 0) and i * i + j * j + k * k <= r * r + 1e-9], np.int64).reshape(-1, 3)


@njit(parallel=True, cache=True)
def morph(F, offs, take_max, out):
    """Flat grey-level erosion (take_max: the solid F < 0 shrinks) or dilation over the offsets.
    Flat morphology commutes with thresholding, so on the zero level set this is exactly the
    binary operation, and smooth parts of the surface keep their sub-voxel position."""
    nx, ny, nz = F.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                v = F[i, j, k]
                for b in range(offs.shape[0]):
                    a, c, d = i + offs[b, 0], j + offs[b, 1], k + offs[b, 2]
                    if a < 0 or c < 0 or d < 0 or a >= nx or c >= ny or d >= nz:
                        continue
                    u = F[a, c, d]
                    if take_max:
                        if u > v:
                            v = u
                    elif u < v:
                        v = u
                out[i, j, k] = v


# closing radius / opening radius in clean_thin. Off: closing at 0.5 also filled real concave
# detail (the notch between brow and nose on the synthetic head: truth-to-mesh RMS on the face
# 0.25 -> 0.57 mm), for a barely visible gain on the real scans' hair.
CLOSE_FRACTION = 0.0


def clean_thin(F, r_vox, tau=0.0625):
    """Opening at r: removes solid thinner than 2r (hood flaps, fins at depth edges, stray
    strands). Synthetic head, 0.75 mm, true poses: face RMS 0.084 -> 0.104 mm at r = 2.25 mm.
    (Optionally first a closing at CLOSE_FRACTION * r, which fills cracks.)"""
    F = F.astype(np.float32)
    A = np.empty_like(F)
    B = F.copy()
    for r, modes in ((r_vox * CLOSE_FRACTION, (False, True)), (r_vox, (True, False))):
        if r < 0.5:
            continue
        o = ball(r)
        morph(B, o, modes[0], A)
        morph(A, o, modes[1], B)
    # min/max pick values from discrete offsets, which ripples the field by a fraction of a voxel
    # everywhere (terraces once sculpted): keep the morphed field only near voxels that changed side
    # (the ripple also flips voxels hugging the surface everywhere; a removed flap moves the field
    # by more than half a voxel (tau, field units): only that counts, else the blur below would
    # soften the whole face)
    changed = ((F < 0) != (B < 0)) & (np.abs(B - F) > tau)
    # a remnant the erosion left of a strand just thicker than 2r comes back as a flat plateau over
    # a voxelised ball: faceted 3-4 mm "tablets" that sculpt sharpens. A blur of the opened field
    # rounds them; where it is used is still decided by the unblurred field (the blur alone shifts
    # the surface slightly everywhere and would blur the whole face)
    if THIN_BLUR > 0:
        B = gaussian_filter(B, THIN_BLUR * r_vox).astype(np.float32)
    out = np.empty_like(F)
    morph_select(F, B, changed, 2, out)
    return out


# blur of the opened field in clean_thin, as a fraction of the opening radius (MeshOps.thinBlur).
# Synthetic head, 0.75 mm, true poses, thin / thin + sculpt (fusion_bench.py): face RMS
#   old select (any sign change, no blur)  0.100 / 0.104 mm; truth->mesh face RMS 0.255 / 0.258
#   changes > tau only, no blur            0.096 / 0.101;    0.255 / 0.258
#   ... + blur 0.33                         0.102 / 0.108;    0.301 / 0.307
#   ... + blur 0.5                          0.119 / 0.116;    0.339 / 0.345 (narrows the lip line)
# On 212542's hair 0.33 turns the faceted tablets into soft lozenges; 0.5 removes them.
THIN_BLUR = 0.33


@njit(parallel=True, cache=True)
def morph_select(F, Fm, changed, r, out):
    """Fm within r voxels of a voxel marked in `changed` (its side differs between F and the
    opened field), else F."""
    nx, ny, nz = F.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                near = False
                for a in range(max(i - r, 0), min(i + r, nx - 1) + 1):
                    for b in range(max(j - r, 0), min(j + r, ny - 1) + 1):
                        for c in range(max(k - r, 0), min(k + r, nz - 1) + 1):
                            if changed[a, b, c]:
                                near = True
                                break
                        if near:
                            break
                    if near:
                        break
                out[i, j, k] = Fm[i, j, k] if near else F[i, j, k]


def extract(vol: TSDFVolume, up, neck_cut_below_top=0.25, min_weight=0.5, smooth_iters=10, keep_largest=True,
            thin_mm=0.0, sculpt_iters=0, drape_mm=0.0):
    """Returns a trimesh.Trimesh in world metres with a per-vertex 'confidence' attribute (0..1).
    thin_mm: clean_thin radius; sculpt_iters: sculpt() iterations; drape_mm: drape() opening
    (the app's defaults: 2.25, 20, 4)."""
    import trimesh
    from skimage.measure import marching_cubes

    up = np.asarray(up, float) / np.linalg.norm(up)
    # highest observed surface voxel along up -> cut height below it
    surf = (vol.weight >= min_weight) & (np.abs(vol.tsdf) < 0.5)
    pts = vol.world_points(np.nonzero(surf))
    top = np.percentile(pts @ up, 99.9)
    cut = top - neck_cut_below_top
    F, seen = closed_field(vol, up, cut, min_weight, thin_mm=thin_mm, drape_mm=drape_mm, top=top)
    v, f, _, _ = marching_cubes(F, 0.0, spacing=(vol.voxel,) * 3, gradient_direction="ascent")
    v = v - vol.voxel + vol.origin + 0.5 * vol.voxel
    m = trimesh.Trimesh(v, f, process=True)
    if keep_largest:
        # keep the piece with the most *observed* surface: never-seen pockets at the edge of the
        # volume become solid under the closing rule and can be bigger than the head
        parts = m.split(only_watertight=False)
        if len(parts) > 1:
            def observed_area(q):
                c = vertex_confidence(vol, q.triangles_center, min_weight)
                return float(np.sum(q.area_faces * c))
            m = max(parts, key=observed_area)
    if m.volume < 0:
        m.invert()
    conf = vertex_confidence(vol, m.vertices, min_weight)
    on_cut = np.abs(m.vertices @ up - cut) < 1.5 * vol.voxel
    if smooth_iters:
        _smooth_unconfident(m, conf, on_cut, smooth_iters)
    if sculpt_iters:
        m.vertices = sculpt(np.asarray(m.vertices), np.asarray(m.faces), on_cut, sculpt_iters)
        # bilateral filtering drifts toward piecewise-flat facets; round their edges off
        m.vertices = taubin(m, on_cut, SCULPT_POLISH)
    m.vertex_attributes["confidence"] = conf
    m.metadata["cut_height"] = float(cut)
    m.metadata["up"] = up.tolist()
    return m


@njit(cache=True)
def _vertex_faces(F, nv):
    ptr = np.zeros(nv + 1, np.int64)
    for f in range(F.shape[0]):
        for k in range(3):
            ptr[F[f, k] + 1] += 1
    for i in range(nv):
        ptr[i + 1] += ptr[i]
    idx = np.empty(ptr[nv], np.int64)
    fill = ptr[:-1].copy()
    for f in range(F.shape[0]):
        for k in range(3):
            v = F[f, k]
            idx[fill[v]] = f
            fill[v] += 1
    return ptr, idx


@njit(parallel=True, cache=True)
def _face_geometry(V, F, N, C, A):
    for f in prange(F.shape[0]):
        a, b, c = V[F[f, 0]], V[F[f, 1]], V[F[f, 2]]
        n = np.cross(b - a, c - a)
        ln = np.sqrt((n ** 2).sum())
        A[f] = 0.5 * ln
        N[f] = n / ln if ln > 0 else n * 0.0
        C[f] = (a + b + c) / 3


@njit(parallel=True, cache=True)
def _filter_normals(F, N, C, A, ptr, idx, s2, r2, out):
    for f in prange(F.shape[0]):
        acc = np.zeros(3)
        for k in range(3):
            v = F[f, k]
            for q in range(ptr[v], ptr[v + 1]):
                g = idx[q]
                d2 = ((C[f] - C[g]) ** 2).sum()
                e2 = ((N[f] - N[g]) ** 2).sum()
                acc += A[g] * np.exp(-d2 / s2 - e2 / r2) * N[g]
        ln = np.sqrt((acc ** 2).sum())
        out[f] = acc / ln if ln > 0 else N[f]


@njit(parallel=True, cache=True)
def _fit_vertices(V, N, C, A, ptr, idx, pinned, out):
    for v in prange(V.shape[0]):
        if pinned[v]:
            out[v] = V[v]
            continue
        acc = np.zeros(3)
        ws = 0.0
        for q in range(ptr[v], ptr[v + 1]):
            g = idx[q]
            acc += A[g] * N[g] * (N[g] * (C[g] - V[v])).sum()
            ws += A[g]
        out[v] = V[v] + acc / ws if ws > 0 else V[v]


def sculpt(V, F, pinned, iters=20, sigma_s=0.0015, sigma_r=0.3):
    """Feature-preserving denoising (MeshOps.sculpt): bilateral filtering of face normals
    (Zheng et al. 2011; neighbours = faces sharing a vertex, weights area x Gaussian in distance
    x Gaussian in normal difference), then vertices moved to fit the filtered normals (Sun et
    al. 2007, area-weighted). Returns new vertices."""
    V = np.asarray(V, np.float64).copy()
    F = np.asarray(F, np.int64)
    ptr, idx = _vertex_faces(F, len(V))
    N = np.empty((len(F), 3)); C = np.empty((len(F), 3)); A = np.empty(len(F))
    _face_geometry(V, F, N, C, A)
    M, out = N.copy(), np.empty_like(N)
    for _ in range(iters):
        _filter_normals(F, M, C, A, ptr, idx, 2 * sigma_s ** 2, 2 * sigma_r ** 2, out)
        M, out = out, M
    W = np.empty_like(V)
    pinned = np.asarray(pinned, bool)
    for _ in range(10 + iters // 4):
        _face_geometry(V, F, N, C, A)
        _fit_vertices(V, M, C, A, ptr, idx, pinned, W)
        V, W = W, V
    return V


SCULPT_POLISH = 5   # Taubin passes after sculpt (MeshOps.sculptPolish)


def taubin(m, pinned, iters, lam=0.5, mu=-0.53):
    """Umbrella (equal-weight) Taubin smoothing, pinned vertices fixed (MeshOps.taubin)."""
    import scipy.sparse as sp

    e = m.edges_unique
    n = len(m.vertices)
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    free = (~np.asarray(pinned, bool)) & (deg > 0)
    v = np.asarray(m.vertices, np.float64).copy()
    for _ in range(iters):
        for f in (lam, mu):
            mean = A @ v / np.maximum(deg, 1)[:, None]
            v[free] += f * (mean[free] - v[free])
    return v


def vertex_confidence(vol, pts, min_weight):
    g = (pts - vol.origin) / vol.voxel - 0.5
    i = np.clip(np.round(g).astype(int), 0, np.array(vol.dims) - 1)
    w = vol.weight[i[:, 0], i[:, 1], i[:, 2]]
    return np.clip(w / 8.0, 0, 1)


def _smooth_unconfident(m, conf, pinned, iters):
    """Laplacian smoothing that moves low-confidence vertices only (observed skin is untouched)."""
    import trimesh

    nbrs = m.vertex_neighbors
    L = trimesh.smoothing.laplacian_calculation(m, equal_weight=True)
    alpha = (1.0 - conf)[:, None] * 0.6
    alpha[pinned] = 0.0
    v = m.vertices.copy()
    for _ in range(iters):
        v = v + alpha * (L.dot(v) - v)
    m.vertices = v
    del nbrs


def to_print_frame(m, up):
    """Copy of the mesh in millimetres, z up, base on z = 0, centred in x/y (for slicers)."""
    import trimesh

    up = np.asarray(up, float) / np.linalg.norm(up)
    z = up
    x = np.cross([0, 0, 1.0], z) if abs(z[2]) < 0.9 else np.array([1.0, 0, 0])
    x = x - z * (x @ z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], 0)
    v = (m.vertices @ R.T) * 1000.0
    v[:, 2] -= v[:, 2].min()
    v[:, :2] -= v[:, :2].mean(0)
    return trimesh.Trimesh(v, m.faces.copy(), process=False)
