"""Second pass: re-align every frame to the finished model, head only, then fuse again.

The first pass tracks each frame against a model that is still being built, using everything
in view (shoulders, hood, chair). Two things blur the result: the model is incomplete early on,
and the body moves relative to the head (turning the head, breathing, the hood sliding), so
the best rigid fit to "everything" is not the best fit to the head. Here each frame is
re-registered to the complete first-pass model using only points within `roi_radius` of the
head centre, frames that still fit badly are left out, and the volume is fused again (at the
same or a finer voxel size). Run it twice: the second round aligns to a sharper model.

Before the first re-fusion, short segments of the scan are aligned to each other (segments.py):
single frames follow whatever model they are aligned to, including its drift.
"""
from __future__ import annotations

import time

import numpy as np

from .icp import track
from .pipeline import GyroGate, Params, gyro_sample, model_pyramid, plausible, prepare_depth, pyramid
from .segments import align_segments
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


def fine_box(vol: TSDFVolume, up, min_w=0.5, depth_below_crown=0.46, radius=0.30, margin=0.02):
    # the app passes the neck cut + 4 cm (at least 30 cm) as depth_below_crown
    """(origin, size) of a box around the person: observed surface within `radius` of the head
    axis and less than `depth_below_crown` below the crown (deep enough for any base cut the
    editor allows), plus `margin`, clipped to the volume."""
    up = np.asarray(up, float) / np.linalg.norm(up)
    c, top = head_centre(vol, up, min_w)
    surf = (vol.weight >= min_w) & (np.abs(vol.tsdf) < 0.5)
    P = vol.world_points(np.nonzero(surf))
    d = P - c
    horiz = d - np.outer(d @ up, up)
    keep = (np.linalg.norm(horiz, axis=1) < radius) & (P @ up > top - depth_below_crown)
    lo = P[keep].min(0) - margin
    hi = P[keep].max(0) + margin
    vlo = np.asarray(vol.origin, float)
    vhi = vlo + np.array(vol.dims) * vol.voxel
    lo, hi = np.maximum(lo, vlo), np.minimum(hi, vhi)
    return lo, hi - lo


def refine(sess, frame_ids, poses, vol: TSDFVolume, up, p: Params, passes=2, voxel=None,
           roi_radius=0.15, max_rms=None, dist_thr=(0.02, 0.012, 0.008), verbose=True, fuse_opts=None,
           ok=None, depth_below_crown=0.46, segment_seconds=3.0):
    """Returns (volume, poses, infos). poses: world<-camera per frame id, as from reconstruct();
    ok: per frame, whether the first pass tracked it (frames it lost have no usable pose and are
    left out). A re-alignment that moves a frame implausibly far (pipeline.plausible) or turns it
    away from the gyro (pipeline.GyroGate) is dropped. segment_seconds: length of the segments
    aligned to each other in the first round (0: off)."""
    intr = sess.intrinsics
    fuse_opts = fuse_opts or dict(subpix=p.subpix, angle_weight=p.angle_weight)
    poses = [np.array(T) for T in poses]
    infos = []
    for it in range(passes):
        t0 = time.time()
        c, _ = head_centre(vol, up)
        roi = (c[0], c[1], c[2], roi_radius)
        new, infos = [], []
        for k, (fi, T) in enumerate(zip(frame_ids, poses)):
            if ok is not None and not ok[k]:
                new.append(T)
                infos.append(dict(ok=False, lost_first_pass=True))
                continue
            d, fuse = prepare_depth(sess.read_depth(fi), p)
            meas, intrs = pyramid(d, intr, p)
            model = model_pyramid(vol, intrs, T, p)
            T2, info = track(meas, model, intrs, T, T, iters=p.iters, dist_thr=dist_thr, pivot=c, roi=roi)
            if info.get("ok") and not plausible(T2, T, c, p):
                info = dict(info, ok=False, gated=True)
            if not info.get("ok"):
                T2 = T
            new.append(T2)
            infos.append(info)
        rms = np.array([i.get("rms", np.inf) if i.get("ok") else np.inf for i in infos])
        if p.gyro_tol_deg is not None:
            # a re-alignment that turns the frame away from the gyro slid (GyroGate): drop it
            passed = GyroGate.filter(new, [gyro_sample(sess, fi) for fi in frame_ids], np.isfinite(rms),
                                     p.gyro_tol_deg, p.gyro_rate_deg_s)
            for k in np.nonzero(np.isfinite(rms) & ~np.array(passed, bool))[0]:
                rms[k] = np.inf
                infos[k] = dict(infos[k], ok=False, gyro_gated=True)
        thr = max_rms if max_rms is not None else 2.5 * np.median(rms[np.isfinite(rms)])
        use = rms <= thr
        if it == 0 and segment_seconds > 0:
            new, sinfo = align_segments([sess.frames[fi].t for fi in frame_ids], new, use, c,
                                        lambda k: prepare_depth(sess.read_depth(frame_ids[k]), p)[1], intr,
                                        p.z_min, p.z_max, segment_seconds, fuse_opts)
            if verbose and sinfo["segments"]:
                print(f"  {sinfo['segments']} segments aligned: " + ("no solution, left as tracked" if sinfo.get("failed")
                      else f"moved up to {sinfo['max_mm']:.1f} mm, {sinfo['max_deg']:.1f} deg"))
        vs = voxel or vol.voxel
        if it == 0:
            box_o, box_s = fine_box(vol, up, depth_below_crown=depth_below_crown)
        n = tuple(int(np.ceil(s / vs)) for s in box_s)
        nv = TSDFVolume(box_o, vs, n, max(vol.trunc, 4 * vs) if vs >= vol.voxel else vol.trunc)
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
