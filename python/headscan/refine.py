"""Second pass: re-align every frame to the finished model, head only, then fuse again.

The first pass tracks each frame against a model that is still being built, using everything
in view (shoulders, hood, chair). Two things blur the result: the model is incomplete early on,
and the body moves relative to the head (turning the head, breathing, the hood sliding), so
the best rigid fit to "everything" is not the best fit to the head. Here each frame is
re-registered to the complete first-pass model using only points within `roi_radius` of the
head centre, frames that still fit badly are left out, and the volume is fused again (at the
same or a finer voxel size). Run it twice: the second round aligns to a sharper model.
"""
from __future__ import annotations

import time

import numpy as np

from .icp import track
from .pipeline import Params, model_pyramid, prepare_depth, pyramid
from .tsdf import TSDFVolume


def head_centre(vol: TSDFVolume, up, min_w=0.5):
    """(centre, top height): centre 11 cm below the crown, at the median of the head's surface."""
    up = np.asarray(up, float) / np.linalg.norm(up)
    surf = (vol.weight >= min_w) & (np.abs(vol.tsdf) < 0.5)
    pts = vol.world_points(np.nonzero(surf))
    h = pts @ up
    top = np.percentile(h, 99.9)
    head = pts[h > top - 0.22]
    c = np.median(head, axis=0)
    c = c - (c @ up) * up + (top - 0.11) * up
    return c, top


def refine(sess, frame_ids, poses, vol: TSDFVolume, up, p: Params, passes=2, voxel=None,
           roi_radius=0.15, max_rms=None, dist_thr=(0.02, 0.012, 0.008), verbose=True, fuse_opts=None):
    """Returns (volume, poses, infos). poses: world<-camera per frame id, as from reconstruct()."""
    intr = sess.intrinsics
    fuse_opts = fuse_opts or dict(subpix=p.subpix, angle_weight=p.angle_weight)
    poses = [np.array(T) for T in poses]
    infos = []
    for it in range(passes):
        t0 = time.time()
        c, _ = head_centre(vol, up)
        roi = (c[0], c[1], c[2], roi_radius)
        new, infos = [], []
        for fi, T in zip(frame_ids, poses):
            d, fuse = prepare_depth(sess.read_depth(fi), p)
            meas, intrs = pyramid(d, intr, p)
            model = model_pyramid(vol, intrs, T, p)
            T2, info = track(meas, model, intrs, T, T, iters=p.iters, dist_thr=dist_thr, pivot=c, roi=roi)
            if not info.get("ok"):
                T2 = T
            new.append(T2)
            infos.append(info)
        rms = np.array([i.get("rms", np.inf) if i.get("ok") else np.inf for i in infos])
        thr = max_rms if max_rms is not None else 2.5 * np.median(rms[np.isfinite(rms)])
        use = rms <= thr
        vs = voxel or vol.voxel
        size = np.array(vol.dims) * vol.voxel
        n = tuple(int(round(s / vs)) for s in size)
        nv = TSDFVolume(vol.origin, vs, n, max(vol.trunc, 4 * vs) if vs >= vol.voxel else vol.trunc)
        for fi, T, u in zip(frame_ids, new, use):
            if u:
                nv.integrate(prepare_depth(sess.read_depth(fi), p)[1], intr, T, **fuse_opts)
        for i, u in zip(infos, use):
            i["used"] = bool(u)
        if verbose:
            r = rms[np.isfinite(rms)] * 1e3
            print(f"  refine pass {it + 1}: head-only fit median {np.median(r):.2f} mm, p90 {np.percentile(r, 90):.2f} mm; "
                  f"fused {use.sum()}/{len(use)} frames (rms <= {thr * 1e3:.2f} mm) at {vs * 1e3:.2f} mm ({time.time() - t0:.0f} s)")
        vol, poses = nv, new
    return vol, poses, infos
