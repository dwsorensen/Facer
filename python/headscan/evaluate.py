"""Compare a reconstruction with the synthetic ground truth."""
from __future__ import annotations

import numpy as np

from .icp import log_so3


def pose_errors(result, sess):
    """Per-frame translation (mm) and rotation (deg) error, after anchoring frame 0 to its true pose."""
    gt = sess.ground_truth["poses_world_from_camera"]
    A = np.array(gt[result.frame_ids[0]]) @ np.linalg.inv(result.world_from_cam0)
    dt, dr = [], []
    for fi, T in zip(result.frame_ids, result.poses):
        Te = A @ T
        Tg = np.array(gt[fi])
        dt.append(np.linalg.norm(Te[:3, 3] - Tg[:3, 3]) * 1e3)
        dr.append(np.degrees(np.linalg.norm(log_so3(Te[:3, :3].T @ Tg[:3, :3]))))
    return np.array(dt), np.array(dr), A


def surface_errors(mesh_w, A, gt_mesh, up_gt, cut_gt, n_samples=200_000, seed=0, align_icp=False):
    """Distances between reconstruction (mapped into the ground-truth frame by A) and ground truth.

    Returns a dict of arrays/numbers. Points on the flat neck cut and ground truth below the cut
    are excluded (the cut is a design choice, not a measurement).
    """
    import open3d as o3d
    import trimesh

    from .viz import make_scene

    rec = trimesh.Trimesh((mesh_w.vertices @ A[:3, :3].T) + A[:3, 3], mesh_w.faces, process=False)
    conf_v = np.asarray(mesh_w.vertex_attributes.get("confidence", np.ones(len(mesh_w.vertices))))
    gt_scene = make_scene(gt_mesh.vertices, gt_mesh.faces)
    T_fix = np.eye(4)
    if align_icp:
        T_fix = _rigid_align(rec, gt_mesh)
        rec.apply_transform(T_fix)

    rng = np.random.default_rng(seed)
    pts, fid = trimesh.sample.sample_surface(rec, n_samples, seed=rng)
    bary = trimesh.triangles.points_to_barycentric(rec.triangles[fid], pts)
    conf = np.sum(conf_v[rec.faces[fid]] * bary, 1)
    h = pts @ up_gt
    keep = h > cut_gt + 0.002
    pts, conf = pts[keep], conf[keep]
    q = o3d.core.Tensor(pts.astype(np.float32))
    d = gt_scene.compute_distance(q).numpy() * 1e3
    sgn = np.sign(gt_scene.compute_signed_distance(q).numpy())

    gpts, gfid = trimesh.sample.sample_surface(gt_mesh, n_samples, seed=rng)
    gk = gpts @ up_gt > cut_gt + 0.004
    gpts, gfid = gpts[gk], gfid[gk]
    rec_scene = make_scene(rec.vertices, rec.faces)
    dg = rec_scene.compute_distance(o3d.core.Tensor(gpts.astype(np.float32))).numpy() * 1e3
    return dict(rec_pts=pts, rec_err_mm=d, rec_sign=sgn, rec_conf=conf, gt_pts=gpts, gt_fid=gfid,
                gt_err_mm=dg, rec_mesh_gt_frame=rec, T_fix=T_fix)


def _rigid_align(src, dst, iters=30):
    """Point-to-point ICP of a mesh onto another (used only to separate shape error from pose offset)."""
    import open3d as o3d

    a = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(src.sample(60000)))
    b = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(dst.sample(60000)))
    reg = o3d.pipelines.registration.registration_icp(
        a, b, 0.004, np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=iters))
    return reg.transformation


def summarize(err_mm):
    e = np.asarray(err_mm)
    return dict(rms=float(np.sqrt(np.mean(e ** 2))), mean=float(e.mean()), median=float(np.median(e)),
                p95=float(np.percentile(e, 95)), max=float(e.max()), n=int(e.size))
