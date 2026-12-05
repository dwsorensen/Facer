"""A TrueDepth-like depth sensor model for synthetic tests.

These numbers are assumptions chosen to be pessimistic-but-plausible, not measured values.
Replace them with numbers measured from real phone captures (see HANDOFF.md, "Calibrate the
noise model"). Everything that matters is a field of SensorModel.

What is modelled:
  * axial noise growing with depth squared (structured light: depth noise ~ z^2 * disparity noise)
    and with grazing incidence, partly spatially correlated (blotchy, not salt-and-pepper)
  * limited lateral resolution (the dot pattern is sparser than the 640x480 output grid)
  * no data near silhouettes (projector/camera shadowing), at grazing angles, and in random specks
  * hair: large blotchy holes and extra noise (dark hair absorbs the 940 nm projector light)
  * an optional global depth-scale error (calibration), off by default
  * quantisation to the session file's 0.1 mm step happens when frames are written
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from ..filters import bilateral_depth


@dataclass
class SensorModel:
    fx: float = 595.0
    fy: float = 595.0
    cx: float = 318.2
    cy: float = 241.7
    width: int = 640
    height: int = 480
    z_min: float = 0.15
    z_max: float = 1.2
    noise_k: float = 6.0e-3          # sigma_z = noise_k * z^2  ->  0.96 mm at 40 cm, 0.54 mm at 30 cm
    noise_corr_px: float = 2.5       # correlation length of the blotchy part of the noise
    noise_corr_frac: float = 0.8     # fraction of noise std that is spatially correlated
    lateral_blur_px: float = 1.0     # effective lateral resolution loss
    edge_drop_px: int = 2
    grazing_cos_full: float = 0.35   # dropout starts below this cos(incidence)
    grazing_cos_zero: float = 0.10   # all data lost below this
    speck_drop: float = 0.015
    hair_drop: float = 0.55
    hair_noise_mult: float = 2.5
    scale_error: float = 0.0         # e.g. 0.005 = depth reads 0.5 % long


def apply_sensor(z_true, tri, normals_w, hair_face, T_wc, sm: SensorModel, rng):
    """Turn a perfect z-depth render into a TrueDepth-like frame."""
    h, w = z_true.shape
    hit = (tri >= 0) & np.isfinite(z_true)
    z = np.where(hit, z_true, 0.0).astype(np.float32)
    z[(z < sm.z_min) | (z > sm.z_max)] = 0.0
    valid = z > 0
    if sm.edge_drop_px > 0:  # silhouette shadowing, decided on the clean render
        from ..filters import invalidate_edges
        shadow = invalidate_edges(z, 0.03, sm.edge_drop_px, True) <= 0
    else:
        shadow = ~valid

    # incidence angle
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    ray_c = np.stack([(u - sm.cx) / sm.fx, (v - sm.cy) / sm.fy, np.ones((h, w))], -1)
    ray_w = ray_c @ T_wc[:3, :3].T
    ray_w /= np.linalg.norm(ray_w, axis=-1, keepdims=True)
    cosi = np.abs(np.sum(np.nan_to_num(normals_w) * ray_w, -1))

    # lateral resolution: smooth within surfaces, not across edges
    if sm.lateral_blur_px > 0:
        z = bilateral_depth(z, int(np.ceil(2 * sm.lateral_blur_px)), sm.lateral_blur_px, 0.004)

    hair = np.zeros((h, w), bool)
    hair[valid] = hair_face[tri[valid]]

    # noise
    white = rng.standard_normal((h, w))
    corr = gaussian_filter(rng.standard_normal((h, w)), sm.noise_corr_px)
    corr /= corr.std() + 1e-12
    n = sm.noise_corr_frac * corr + np.sqrt(1 - sm.noise_corr_frac ** 2) * white
    sigma = sm.noise_k * z ** 2 / np.sqrt(np.maximum(cosi, 0.15))
    sigma = np.where(hair, sigma * sm.hair_noise_mult, sigma)
    z = np.where(valid, z * (1.0 + sm.scale_error) + sigma * n, 0.0).astype(np.float32)

    # dropouts
    drop = np.zeros((h, w), bool)
    p_graze = np.clip((sm.grazing_cos_full - cosi) / (sm.grazing_cos_full - sm.grazing_cos_zero), 0, 1)
    drop |= rng.random((h, w)) < p_graze
    drop |= rng.random((h, w)) < sm.speck_drop
    blob = gaussian_filter(rng.standard_normal((h, w)), 3.0)
    thr = np.quantile(blob, sm.hair_drop)
    drop |= hair & (blob < thr)
    z[drop | shadow] = 0.0
    return z
