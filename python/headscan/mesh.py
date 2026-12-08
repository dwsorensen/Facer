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
from scipy.ndimage import gaussian_filter

from .tsdf import TSDFVolume


# unobserved space: "prior" (prior.py) or "enclosure" (closing.py only); reach: how far observed
# data carry into a hole before the prior takes over (screened diffusion length), metres
CLOSING = {"mode": "prior", "reach": 0.006, "scale_trunc": 1.0}


def closed_field(vol: TSDFVolume, up, cut_height, min_weight=0.5, fill_blur_vox=1.5):
    """Signed field (negative inside). Unobserved space: the person-shaped prior relaxed from
    the observed data (prior.py), or if no template fits, solid only where the observed
    surface encloses it (closing.py). Everything below the cut is empty."""
    from .closing import observed, unseen_field

    F = vol.tsdf.copy()
    seen = observed(vol.tsdf, vol.weight, min_weight)
    rm = None
    if CLOSING["mode"] == "prior":
        from .prior import diffusion_steps, fill_unobserved, radial_map, template_field
        rm = radial_map(vol, up, cut_height, min_weight, verbose=True)
    if rm is not None:
        P = template_field(vol.origin, vol.voxel, *vol.tsdf.shape, rm["B"], rm["c"], rm["h0"], rm["dh"], rm["r"],
                           vol.trunc * CLOSING["scale_trunc"])
        alpha, iters = diffusion_steps(vol.voxel, CLOSING["reach"])
        F = fill_unobserved(F, seen, P, alpha, iters)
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
    return np.pad(F, 1, constant_values=1.0), seen


def extract(vol: TSDFVolume, up, neck_cut_below_top=0.25, min_weight=0.5, smooth_iters=10, keep_largest=True):
    """Returns a trimesh.Trimesh in world metres with a per-vertex 'confidence' attribute (0..1)."""
    import trimesh
    from skimage.measure import marching_cubes

    up = np.asarray(up, float) / np.linalg.norm(up)
    # highest observed surface voxel along up -> cut height below it
    surf = (vol.weight >= min_weight) & (np.abs(vol.tsdf) < 0.5)
    pts = vol.world_points(np.nonzero(surf))
    top = np.percentile(pts @ up, 99.9)
    cut = top - neck_cut_below_top
    F, seen = closed_field(vol, up, cut, min_weight)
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
    m.vertex_attributes["confidence"] = conf
    m.metadata["cut_height"] = float(cut)
    m.metadata["up"] = up.tolist()
    return m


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
