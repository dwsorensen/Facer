"""Scan session -> camera poses + fused TSDF volume.

Per frame:
  1. clean the depth (range limits, silhouette mixed pixels) -> frame to fuse
  2. smooth a copy for tracking, build vertex/normal maps on a 3-level pyramid (half res and down)
  3. predict the pose (constant velocity, optionally rotation from the gyro)
  4. ray-cast the fused model from the previous pose and run point-to-plane ICP against it
  5. integrate the frame into the volume at the new pose
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .filters import bilateral_depth, downsample_depth, invalidate_edges, vertex_normal_maps
from .icp import exp_so3, log_so3, track
from .session import Session
from .tsdf import TSDFVolume


@dataclass
class Params:
    voxel: float = 0.0015          # 1.5 mm voxels
    volume_size: float = 0.384     # 256 voxels per side at 1.5 mm
    trunc: float = 0.006           # truncation distance of the signed distance (4 voxels)
    z_min: float = 0.15
    z_max: float = 0.80            # returns beyond this are background / free space
    edge_rel_jump: float = 0.03
    subpix: bool = True            # bilinear depth lookup when fusing (tsdf._integrate)
    angle_weight: bool = True      # weight fused samples by incidence angle and distance
    edge_radius: int = 1
    track_scale: float = 0.5       # finest tracking level relative to the depth image
    iters: tuple = (4, 5, 8)       # coarse -> fine
    dist_thr: tuple = (0.03, 0.02, 0.012)
    use_imu: bool = False
    sigma_imu_deg: float = 0.5     # trust in the gyro's frame-to-frame rotation
    constant_velocity: bool = True
    # Plausibility gate: a frame whose tracked pose moves the head centre (in camera coordinates)
    # by more than gate_move from where constant velocity puts it, or turns by more than
    # gate_rot_deg from the prediction, is a false lock (ICP converged on the wrong surface):
    # treat it as lost. On the two real scans genuine frames stay under 28 mm / 13 deg at 12 fps.
    gate_move: float = 0.04
    gate_rot_deg: float = 15.0
    max_fuse_rms: float = 0.003    # tracked but fit worse than this: keep the pose, don't fuse
    # Gyro check (GyroGate): a tracked rotation more than gyro_tol_deg + gyro_rate_deg_s * dt off
    # the gyro, relative to the last frame that passed, is a false lock. None: off.
    gyro_tol_deg: float | None = 3.0
    gyro_rate_deg_s: float = 10.0
    frame_step: int = 1            # use every n-th frame
    max_frames: int | None = None
    head_center_offset: float = 0.08   # metres behind the first frame's face points
    crown_margin: float = 0.06     # volume top this far above the highest point in frame 0
    verbose: bool = True


@dataclass
class Result:
    volume: TSDFVolume
    poses: list                    # world<-camera 4x4 per used frame
    frame_ids: list
    info: list = field(default_factory=list)
    world_from_cam0: np.ndarray = None
    up: np.ndarray = None
    pivot: np.ndarray = None
    seconds: float = 0.0


def plausible(T, T_pred, pivot, p: Params, slack=1.0) -> bool:
    """Whether a tracked pose is close enough to the constant-velocity prediction (see Params)."""
    a = np.linalg.solve(T, np.r_[pivot, 1.0])[:3]
    b = np.linalg.solve(T_pred, np.r_[pivot, 1.0])[:3]
    D = T[:3, :3].T @ T_pred[:3, :3]
    ang = np.degrees(np.arccos(np.clip((np.trace(D) - 1) / 2, -1, 1)))
    return np.linalg.norm(a - b) <= p.gate_move * slack and ang <= min(p.gate_rot_deg * slack, 180)


class GyroGate:
    """A tracked rotation that disagrees with the gyro is a false lock: ICP slid round the
    near-spherical crown seen from above, or locked onto the wrong surface, while its fit stayed
    good. Tracking measures the camera relative to the person and the gyro relative to the room,
    so A = R_tracked @ R_gyro.T is constant while the person sits still and drifts slowly when
    they move. A frame passes when its A is within tol_deg + rate_deg_s * dt of the last frame
    that passed (dt seconds ago): slow drift always passes, a sudden 20-120 degree false lock
    stays out until tracking comes back. On 20261208-080502 the live track slid 20-35 degrees off
    the gyro over its last 20 frames (camera above the head), and those frames carved the neck
    out of the detail model. Twin of GyroGate in ios/Fusion/FusionEngine.swift."""

    def __init__(self, tol_deg=3.0, rate_deg_s=10.0):
        self.tol, self.rate, self.last = tol_deg, rate_deg_s, None

    def consistent(self, R, R_att, t) -> bool:
        """R: world <- camera from tracking; R_att: reference <- camera from the gyro (None: pass)."""
        if R_att is None or t is None or self.last is None:
            return True
        A0, t0 = self.last
        D = (R @ R_att.T) @ A0.T
        ang = np.degrees(np.arccos(np.clip((np.trace(D) - 1) / 2, -1, 1)))
        return ang <= self.tol + self.rate * max(t - t0, 0.0)

    def accept(self, R, R_att, t):
        if R_att is not None and t is not None:
            self.last = (R @ R_att.T, t)

    @staticmethod
    def filter(poses, gyro, ok, tol_deg=3.0, rate_deg_s=10.0):
        """For a sequence in time order (gyro[k] = (R_att, t) or None): which ok frames pass."""
        g, out = GyroGate(tol_deg, rate_deg_s), []
        for T, s, k in zip(poses, gyro, ok):
            R_att, t = s if s is not None else (None, None)
            passed = bool(k) and g.consistent(T[:3, :3], R_att, t)
            if passed:
                g.accept(T[:3, :3], R_att, t)
            out.append(passed)
        return out


def gyro_sample(sess, i):
    """(reference <- camera from the gyro, capture time) of frame i, or None."""
    R = sess.attitude_camera(i)
    return None if R is None else (R, sess.frames[i].t)


def gravity_aligned_frame(g_cam):
    """World<-camera0 rotation: world y = up (against gravity), world z = camera 0's view
    direction made horizontal, origin at camera 0."""
    up = -g_cam / np.linalg.norm(g_cam)
    fwd = np.array([0, 0, 1.0]) - up * up[2]
    if np.linalg.norm(fwd) < 1e-3:
        fwd = np.array([1.0, 0, 0]) - up * up[0]
    fwd /= np.linalg.norm(fwd)
    x = np.cross(up, fwd)
    R_wc = np.stack([x, up, fwd], 0)    # rows: world axes in camera coordinates
    T = np.eye(4)
    T[:3, :3] = R_wc
    return T


def prepare_depth(raw, p: Params):
    d = raw.copy()
    beyond = d > p.z_max
    d[(d < p.z_min)] = 0.0
    d[beyond] = 0.0
    d = invalidate_edges(d, p.edge_rel_jump, p.edge_radius, False)
    fuse = d.copy()
    fuse[beyond] = -p.z_max           # valid return behind the scan volume: free space
    return d, fuse


def pyramid(d, intr, p: Params):
    """Measured (V, N) maps, coarse first, plus matching intrinsics."""
    sm = bilateral_depth(d, 2, 1.5, 0.006)
    levels = []
    intrs = []
    cur = sm
    s = 1.0
    while s > p.track_scale + 1e-9:
        cur = downsample_depth(cur, 0.01)
        s *= 0.5
    for _ in range(len(p.iters)):
        k = intr.scaled(s)
        V, N = vertex_normal_maps(cur, k.fx, k.fy, k.cx, k.cy, 0.01)
        levels.append((V, N))
        intrs.append(k)
        cur = downsample_depth(cur, 0.01)
        s *= 0.5
    return levels[::-1], intrs[::-1]


def model_pyramid(vol, intr_levels, T_model, p: Params):
    """Ray-cast the model at every pyramid level (cheap: 1 + 1/4 + 1/16 of the finest level),
    so model and measured pixels share exactly the same intrinsics."""
    return [vol.raycast(k, T_model, z_near=p.z_min, z_far=p.z_max) for k in intr_levels]


def reconstruct(sess: Session, p: Params | None = None, progress=None) -> Result:
    p = p or Params()
    intr = sess.intrinsics
    ids = list(range(0, len(sess.frames), p.frame_step))
    if p.max_frames:
        ids = ids[: p.max_frames]
    t_start = time.time()

    # ---- world frame and volume placement from frame 0
    d0, fuse0 = prepare_depth(sess.read_depth(ids[0]), p)
    g = sess.gravity_camera(ids[0])
    if g is None:
        g = np.array([0, 1.0, 0])   # fallback: assume image rows point down the world vertical
    T_wc0 = gravity_aligned_frame(g)
    V0, _ = vertex_normal_maps(d0, intr.fx, intr.fy, intr.cx, intr.cy, 0.01)
    pts = V0[d0 > 0].astype(np.float64) @ T_wc0[:3, :3].T
    up = np.array([0, 1.0, 0])
    fwd = np.array([0, 0, 1.0])
    c = np.median(pts, axis=0) + p.head_center_offset * fwd
    top = np.percentile(pts[:, 1], 99.5)
    n = int(round(p.volume_size / p.voxel))
    center = np.array([c[0], top + p.crown_margin - p.volume_size / 2, c[2]])
    origin = center - p.volume_size / 2
    vol = TSDFVolume(origin, p.voxel, (n, n, n), p.trunc)
    pivot = np.array([c[0], top - 0.10, c[2]])  # roughly the middle of the skull

    vol.integrate(fuse0, intr, T_wc0, subpix=p.subpix, angle_weight=p.angle_weight)
    poses = [T_wc0]
    saw_back = False
    infos = [dict(ok=True, n=0)]
    T_prev = T_wc0
    vel = np.eye(4)
    lost_run = 0
    R_att_prev = sess.attitude_camera(ids[0])
    gate = GyroGate(p.gyro_tol_deg, p.gyro_rate_deg_s) if p.gyro_tol_deg is not None else None
    if gate:
        gate.accept(T_wc0[:3, :3], R_att_prev, sess.frames[ids[0]].t)
    for count, fi in enumerate(ids[1:], 1):
        d, fuse = prepare_depth(sess.read_depth(fi), p)
        meas, intrs = pyramid(d, intr, p)
        # prediction
        T_pred = vel @ T_prev if p.constant_velocity else T_prev.copy()
        R_prior = None
        R_att = sess.attitude_camera(fi)
        if p.use_imu and R_att is not None and R_att_prev is not None:
            dR_cam = R_att_prev.T @ R_att                    # camera_prev <- camera_now, from the gyro
            R_prior = T_prev[:3, :3] @ dR_cam
            T_pred[:3, :3] = R_prior
        model = model_pyramid(vol, intrs, T_prev, p)
        T, info = track(meas, model, intrs, T_pred, T_prev, iters=p.iters, dist_thr=p.dist_thr,
                        R_prior=R_prior, sigma_prior_rad=np.radians(p.sigma_imu_deg) if R_prior is not None else None,
                        pivot=pivot)
        # the gate widens with the frame gap and with each frame lost in a row (after a loss the
        # prediction is the held pose while the camera kept moving), up to 4x
        slack = min(p.frame_step + lost_run, 4)
        if info.get("ok") and not plausible(T, T_pred, pivot, p, slack):
            info = dict(info, ok=False, gated=True)
        if info.get("ok") and gate and not gate.consistent(T[:3, :3], R_att, sess.frames[fi].t):
            info = dict(info, ok=False, gyro_gated=True)
        if info.get("ok") and gate:
            gate.accept(T[:3, :3], R_att, sess.frames[fi].t)
        lost_run = 0 if info.get("ok") else lost_run + 1
        if not info.get("ok"):
            # lost: hold the last good pose (not the extrapolation, which runs away) and don't
            # fuse; the next frame is tracked from there, so it re-locks when the view returns
            infos.append(info)
            poses.append(T_prev.copy())
            vel = np.eye(4)
            R_att_prev = R_att
            continue
        if info.get("rms", 0) <= p.max_fuse_rms:
            facing = T_wc0[:3, 2] @ T[:3, 2]
            saw_back = saw_back or facing < -0.5
            vol.integrate(fuse, intr, T, subpix=p.subpix, angle_weight=p.angle_weight,
                          revisiting=saw_back and facing > 0)
        else:
            info = dict(info, fused=False)
        vel = T @ np.linalg.inv(T_prev)
        T_prev = T
        R_att_prev = R_att
        poses.append(T)
        infos.append(info)
        if progress:
            progress(count, len(ids), info)
        elif p.verbose and (count % 50 == 0 or count == len(ids) - 1):
            print(f"  frame {count + 1}/{len(ids)}  icp rms {info.get('rms', 0) * 1e3:.2f} mm  "
                  f"pairs {info.get('n')}  ({time.time() - t_start:.0f} s)")
    return Result(vol, poses, ids, infos, T_wc0, up, pivot, time.time() - t_start)
