#!/usr/bin/env python3
"""Reconstruct a printable head mesh from a scan session folder (from the phone or synthetic).

    python3 scripts/reconstruct.py path/to/session --out out/my_scan
    python3 scripts/reconstruct.py ~/Downloads/20261207-153000.zip    # AirDropped from the app

Writes head.stl (millimetres, z up, base at z = 0), head.ply (metres, with per-vertex
confidence), poses.json (world<-camera per frame) and preview.png.
"""
import argparse
import json
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

from headscan.mesh import extract, to_print_frame  # noqa: E402
from headscan.pipeline import Params, reconstruct  # noqa: E402
from headscan.session import Session, resolve_session_path  # noqa: E402


def preview(mesh, res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from headscan.viz import make_scene, shade

    c = mesh.bounds.mean(0)
    up = res.up
    side = np.cross(up, [0, 0, 1.0])
    scene = make_scene(mesh.vertices, mesh.faces)
    views = [("from camera 0", c - 0.55 * np.array([0, 0, 1.0])), ("side", c + 0.55 * side),
             ("opposite", c + 0.55 * np.array([0, 0, 1.0])), ("top", c + 0.55 * up + 0.05 * np.array([0, 0, 1.0]))]
    fig = plt.figure(figsize=(16, 8))
    for k, (name, eye) in enumerate(views):
        a = fig.add_subplot(2, 4, k + 1)
        a.imshow(shade(mesh.vertices, mesh.faces, eye, c, up=up if name != "top" else (0, 0, 1.0),
                       scene=scene, size=(420, 360)))
        a.set_title(name)
        a.axis("off")
    rms = [i.get("rms", np.nan) * 1e3 for i in res.info]
    n = [i.get("n", np.nan) for i in res.info]
    ratio = [i.get("eig_ratio", np.nan) for i in res.info]
    for k, (y, lab) in enumerate([(rms, "ICP residual RMS (mm)"), (n, "matched points"), (ratio, "weakest/strongest direction")]):
        a = fig.add_subplot(2, 3, 4 + k)
        a.plot(y, lw=0.8)
        a.set_title(lab)
        a.set_xlabel("frame")
        if k == 2:
            a.set_yscale("log")
    lost = [i for i, inf in enumerate(res.info) if not inf.get("ok", True)]
    fig.suptitle(f"{len(res.poses)} frames, {len(lost)} lost; {res.seconds:.0f} s")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--out", default=None)
    ap.add_argument("--frame-step", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--voxel-mm", type=float, default=1.5)
    ap.add_argument("--use-imu", action="store_true", help="use the gyro as a rotation prior")
    ap.add_argument("--neck-cut-cm", type=float, default=25.0, help="flat base this far below the crown")
    ap.add_argument("--z-max", type=float, default=None,
                    help="ignore depth beyond this (metres); default: the app's max_depth_m, else 0.8")
    ap.add_argument("--refine", type=int, default=0, help="second-pass rounds: re-align frames to the model, head only")
    ap.add_argument("--refine-voxel-mm", type=float, default=None, help="voxel size for the refined fusion")
    ap.add_argument("--thin-mm", type=float, default=2.25, help="remove flaps thinner than 2x this (mesh.clean_thin); 0 = off")
    ap.add_argument("--sculpt", type=int, default=20, help="feature-preserving denoising iterations (mesh.sculpt); 0 = off")
    ap.add_argument("--drape-mm", type=float, default=4.0, help="body finish below the chin (mesh.drape): opening radius, mm; 0 = off")
    ap.add_argument("--volume-cm", type=float, default=38.4, help="side of the (cubic) volume")
    a = ap.parse_args()
    a.session = resolve_session_path(os.path.expanduser(a.session))
    out = a.out or os.path.join("out", os.path.basename(os.path.normpath(a.session)))
    os.makedirs(out, exist_ok=True)

    sess = Session.load(a.session)
    if a.z_max is None:
        a.z_max = float(sess.meta.get("max_depth_m") or 0.8)
    p = Params(frame_step=a.frame_step, max_frames=a.max_frames, voxel=a.voxel_mm / 1000,
               volume_size=round(a.volume_cm / 100 / (a.voxel_mm / 1000)) * a.voxel_mm / 1000,
               use_imu=a.use_imu, z_max=a.z_max)
    print(f"{len(sess.frames)} frames in {a.session}")
    res = reconstruct(sess, p)
    if a.refine:
        from headscan.refine import refine
        ok = [i.get("ok", True) for i in res.info]
        print(f"first pass: {len(ok) - sum(ok)} frames lost; refining")
        rv = a.refine_voxel_mm / 1000 if a.refine_voxel_mm else None
        res.volume, res.poses, res.info = refine(sess, res.frame_ids, res.poses, res.volume, res.up, p,
                                                 passes=a.refine, voxel=rv, ok=ok,
                                                 depth_below_crown=max(a.neck_cut_cm / 100 + 0.04, 0.30))
    v = res.volume
    np.savez_compressed(os.path.join(out, "volume.npz"), tsdf=v.tsdf.astype(np.float16), weight=v.weight.astype(np.float16),
                        origin=v.origin, voxel=v.voxel, trunc=v.trunc, up=res.up)
    mesh = extract(res.volume, res.up, neck_cut_below_top=a.neck_cut_cm / 100, thin_mm=a.thin_mm, sculpt_iters=a.sculpt,
                   drape_mm=a.drape_mm)
    mesh.export(os.path.join(out, "head.ply"))
    pm = to_print_frame(mesh, res.up)
    pm.export(os.path.join(out, "head.stl"))
    with open(os.path.join(out, "poses.json"), "w") as f:
        json.dump({"frame_ids": res.frame_ids, "poses_world_from_camera": [T.tolist() for T in res.poses],
                   "world_from_camera0": res.world_from_cam0.tolist(), "info": res.info}, f)
    preview(mesh, res, os.path.join(out, "preview.png"))
    ext = pm.extents
    conf = np.asarray(mesh.vertex_attributes["confidence"])
    print(f"done in {res.seconds:.0f} s: {len(mesh.faces)} triangles, watertight {mesh.is_watertight}, "
          f"{ext[0]:.0f} x {ext[1]:.0f} x {ext[2]:.0f} mm, {np.mean(conf < 0.5) * 100:.1f}% of vertices hole-filled")
    print(f"wrote {out}/head.stl, head.ply, poses.json, preview.png")


if __name__ == "__main__":
    main()
