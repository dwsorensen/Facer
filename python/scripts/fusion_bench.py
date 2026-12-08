"""Fusion-only benchmark: fuse a synthetic session with its *true* poses, so tracking errors
drop out and only integration + meshing are measured. Compares fusion options and voxel sizes.

    python3 scripts/fusion_bench.py                       # default grid of configurations
    python3 scripts/fusion_bench.py --voxels 1.5 0.75 --modes nearest new

Writes out/fusion_bench/results.json and prints a table. Error = distance from the
reconstructed surface (observed, skin, above the cut) to the ground-truth mesh, mm; "face" is
the front of the face (nose, lips, eyes), where fine detail lives.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from headscan.mesh import extract  # noqa: E402
from headscan.pipeline import Params, prepare_depth  # noqa: E402
from headscan.session import Session  # noqa: E402
from headscan.synth.head import hair_mask  # noqa: E402
from headscan.tsdf import TSDFVolume  # noqa: E402

MODES = {
    "nearest": dict(subpix=False, angle_weight=False),
    "subpix": dict(subpix=True, angle_weight=False),
    "angle": dict(subpix=False, angle_weight=True),
    "new": dict(subpix=True, angle_weight=True),
}


def fuse(sess, voxel, mode, frame_step=1, trunc_vox=4.0):
    p = Params()
    lo = np.array([-0.125, -0.135, -0.140])
    size = 0.36
    n = int(round(size / voxel))
    vol = TSDFVolume(lo, voxel, (n, n, n), max(trunc_vox * voxel, 0.004))
    poses = sess.ground_truth["poses_world_from_camera"]
    for i in range(0, len(sess.frames), frame_step):
        _, f = prepare_depth(sess.read_depth(i), p)
        vol.integrate(f, sess.intrinsics, np.array(poses[i]), **MODES[mode])
    return vol


def evaluate(mesh, gt, n=150_000, seed=0):
    import open3d as o3d
    import trimesh

    from headscan.viz import make_scene

    rng = np.random.default_rng(seed)
    pts, fid = trimesh.sample.sample_surface(mesh, n, seed=rng)
    conf_v = np.asarray(mesh.vertex_attributes["confidence"])
    bary = trimesh.triangles.points_to_barycentric(mesh.triangles[fid], pts)
    conf = np.sum(conf_v[mesh.faces[fid]] * bary, 1)
    cut = mesh.metadata["cut_height"]
    keep = (pts[:, 1] > cut + 0.003) & (conf > 0.5) & ~hair_mask(pts)
    pts = pts[keep]
    sc = make_scene(gt.vertices, gt.faces)
    q = o3d.core.Tensor(pts.astype(np.float32))
    d = sc.compute_distance(q).numpy() * 1e3
    s = np.sign(sc.compute_signed_distance(q).numpy())
    face = (pts[:, 2] > 0.06) & (pts[:, 1] > -0.03) & (pts[:, 1] < 0.11)
    g, _ = trimesh.sample.sample_surface(gt, n, seed=rng)
    g = g[(g[:, 1] > cut + 0.005) & ~hair_mask(g)]
    dg = make_scene(mesh.vertices, mesh.faces).compute_distance(o3d.core.Tensor(g.astype(np.float32))).numpy() * 1e3
    gface = (g[:, 2] > 0.06) & (g[:, 1] > -0.03) & (g[:, 1] < 0.11)
    r = lambda x: round(float(x), 3)  # noqa: E731
    return {"skin_rms": r(np.sqrt(np.mean(d ** 2))), "skin_p95": r(np.percentile(d, 95)),
            "skin_bias": r(np.mean(d * s)),
            "face_rms": r(np.sqrt(np.mean(d[face] ** 2))), "face_p95": r(np.percentile(d[face], 95)),
            "gt_to_rec_face_rms": r(np.sqrt(np.mean(dg[gface] ** 2))),
            "gt_to_rec_face_p95": r(np.percentile(dg[gface], 95))}


def main():
    import trimesh

    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="data/synth_baseline")
    ap.add_argument("--voxels", type=float, nargs="+", default=[1.5, 1.0, 0.75])
    ap.add_argument("--modes", nargs="+", default=["nearest", "new"])
    ap.add_argument("--frame-step", type=int, default=1)
    ap.add_argument("--finish", nargs="+", default=["raw"], help="raw, sculpt, thin, both")
    ap.add_argument("--out", default="out/fusion_bench")
    a = ap.parse_args()
    sess = Session.load(a.session)
    gt = trimesh.load(os.path.join(a.session, sess.ground_truth["mesh"]), process=False)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "results.json")
    results = json.load(open(path)) if os.path.exists(path) else {}
    for vx in a.voxels:
        for m in a.modes:
            t0 = time.time()
            vol = fuse(sess, vx / 1000, m, a.frame_step)
            tf = time.time() - t0
            for fin in a.finish:
                kw = dict(raw={}, sculpt=dict(sculpt_iters=20), thin=dict(thin_mm=2.25),
                          both=dict(sculpt_iters=20, thin_mm=2.25))[fin]
                mesh = extract(vol, np.array([0, 1.0, 0]), neck_cut_below_top=0.25, **kw)
                key = f"{m}@{vx}mm" + ("" if fin == "raw" else f"+{fin}")
                results[key] = dict(evaluate(mesh, gt), fuse_s=round(tf, 1), triangles=int(len(mesh.faces)))
                mesh.export(os.path.join(a.out, f"{m}_{vx}mm_{fin}.ply"))
                print(key, results[key], flush=True)
                json.dump(results, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
