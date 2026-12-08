"""Hole-filling benchmark: fuse the synthetic head with true poses, erase the data in a few
patches (cheek, under the nose, eye socket, back of the head), then measure how far the closed
surface inside each patch is from the ground truth, for each closing mode.

    python3 scripts/hole_bench.py [--voxel-mm 1.5]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import headscan.mesh as M  # noqa: E402
from headscan.session import Session  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from fusion_bench import fuse  # noqa: E402

# (name, centre in the ground-truth frame, radius): data erased within the radius
HOLES = [("cheek", (0.050, 0.035, 0.070), 0.015), ("under nose", (0.0, 0.035, 0.105), 0.012),
         ("eye", (-0.031, 0.079, 0.090), 0.014), ("back of head", (0.0, 0.11, -0.10), 0.05),
         ("side of head", (-0.075, 0.12, -0.02), 0.035)]


def main():
    import open3d as o3d
    import trimesh

    from headscan.viz import make_scene

    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="data/synth_baseline")
    ap.add_argument("--voxel-mm", type=float, default=1.5)
    ap.add_argument("--modes", nargs="+", default=["enclosure", "prior"])
    ap.add_argument("--save", default=None, help="folder for the meshes")
    a = ap.parse_args()
    sess = Session.load(a.session)
    gt = trimesh.load(os.path.join(a.session, sess.ground_truth["mesh"]), process=False)
    vol = fuse(sess, a.voxel_mm / 1000, "new", frame_step=2)
    idx = np.indices(vol.tsdf.shape).reshape(3, -1).T
    P = vol.world_points(idx)
    for _, c, r in HOLES:
        m = np.linalg.norm(P - np.array(c), axis=1) < r
        vol.weight.reshape(-1)[m] = 0.0
        vol.tsdf.reshape(-1)[m] = 1.0
    sc = make_scene(gt.vertices, gt.faces)
    for mode in a.modes:
        M.CLOSING["mode"] = mode
        mesh = M.extract(vol, np.array([0, 1.0, 0]), neck_cut_below_top=0.25)
        if a.save:
            os.makedirs(a.save, exist_ok=True)
            mesh.export(os.path.join(a.save, f"holes_{mode}.ply"))
        V = np.asarray(mesh.vertices)
        d = sc.compute_signed_distance(o3d.core.Tensor(V.astype(np.float32))).numpy() * 1e3
        row = []
        for name, c, r in HOLES:
            m = np.linalg.norm(V - np.array(c), axis=1) < r * 0.8
            row.append(f"{name} rms {np.sqrt(np.mean(d[m] ** 2)):.2f} max {np.abs(d[m]).max():.2f}" if m.any() else f"{name}: no surface")
        print(f"{mode:10s} | " + " | ".join(row), flush=True)


if __name__ == "__main__":
    main()
