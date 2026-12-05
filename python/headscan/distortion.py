"""Apple lens-distortion lookup tables -> undistorted (pinhole) depth maps.

AVCameraCalibrationData gives a table of relative radial magnification at n radii, linearly
spaced from 0 at the distortion centre to the largest radius in the image. Apple's reference
code (AVCameraCalibrationData.h) maps a point of the *undistorted* output image to where it
lands in the *distorted* camera image using `lensDistortionLookupTable`:

    p_distorted = c + (p - c) * (1 + magnification(|p - c|))

So we build that map once and, for each output pixel, take the nearest input depth sample
(nearest, never interpolated, so no depth is invented across silhouettes).

UNVERIFIED on real data: check on the first real capture that straight edges in the colour
image become straight after this remap, and that the centre/size scaling is right.
"""
from __future__ import annotations

import numpy as np


def remap_coords(lut, center, width, height):
    lut = np.asarray(lut, np.float64)
    cx, cy = center
    r_max = np.hypot(max(cx, width - cx), max(cy, height - cy))
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dx, dy = u - cx, v - cy
    r = np.hypot(dx, dy)
    val = r * (len(lut) - 1) / r_max
    i = np.clip(np.floor(val).astype(int), 0, len(lut) - 2)
    f = val - i
    mag = np.where(r < r_max, (1 - f) * lut[i] + f * lut[i + 1], lut[-1])
    return cx + dx * (1 + mag), cy + dy * (1 + mag)


class Undistorter:
    def __init__(self, lut, center, width, height):
        sx, sy = remap_coords(lut, center, width, height)
        self.iu = np.rint(sx).astype(np.int64)
        self.iv = np.rint(sy).astype(np.int64)
        self.ok = (self.iu >= 0) & (self.iu < width) & (self.iv >= 0) & (self.iv < height)
        self.iu[~self.ok] = 0
        self.iv[~self.ok] = 0

    def __call__(self, depth):
        out = depth[self.iv, self.iu]
        out[~self.ok] = 0.0
        return out
