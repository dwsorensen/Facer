"""Write a synthetic scan session: procedural head, hand-held orbit, TrueDepth-like frames.

The phone is held in portrait, so the camera is rolled 90 degrees relative to the sensor's
native landscape buffer, exactly as on the device. Two loops: one at eye level, one from
above looking down at the crown, joined by a short climb. The hand wobbles in radius,
height, aim and roll. IMU attitude and gravity are written with a little gyro drift.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from ..session import FORMAT_NAME, FORMAT_VERSION, R_to_quat, write_depth_u16
from ..viz import look_at, make_scene, raycast_mesh
from .head import hair_mask, make_ground_truth_mesh
from .sensor import SensorModel, apply_sensor

HEAD_CENTER = np.array([0.0, 0.075, 0.0])


def _smooth_noise(rng, n, amp, n_terms=4, max_cycles=6.0):
    t = np.linspace(0, 1, n)
    out = np.zeros(n)
    for _ in range(n_terms):
        f = rng.uniform(0.5, max_cycles)
        out += np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) / np.sqrt(n_terms)
    return amp * out


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def orbit_trajectory(rng, deg_per_frame=2.0, loops=((5.0, 0.40), (40.0, 0.37)), climb_frames=20,
                     wobble_m=0.015, roll_deg=5.0):
    """List of world<-camera poses. loops: (elevation deg, radius m) per 360 degree loop."""
    keys = []
    az = 0.0
    n_loop = int(round(360.0 / deg_per_frame))
    for li, (el, r) in enumerate(loops):
        if li > 0:
            el0, r0 = loops[li - 1]
            for k in range(climb_frames):
                a = (k + 1) / (climb_frames + 1)
                keys.append((az, el0 + a * (el - el0), r0 + a * (r - r0)))
                az += deg_per_frame * 0.25
        for k in range(n_loop):
            keys.append((az, el, r))
            az += deg_per_frame
    n = len(keys)
    d_r = _smooth_noise(rng, n, 0.02)
    d_aim = np.stack([_smooth_noise(rng, n, wobble_m) for _ in range(3)], 1)
    d_roll = _smooth_noise(rng, n, np.radians(roll_deg))
    poses = []
    for i, (az, el, r) in enumerate(keys):
        a, e = np.radians(az), np.radians(el)
        rr = r + d_r[i]
        eye = HEAD_CENTER + rr * np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
        T = look_at(eye, HEAD_CENTER + d_aim[i])
        # portrait grip: sensor's long (x) axis points down the world vertical
        T = T @ rot_z(np.pi / 2 + d_roll[i])
        poses.append(T)
    return poses


def generate(out_dir, seed=1, deg_per_frame=2.0, sensor=None, gt_voxel=0.0007, cache_dir=None,
             gyro_drift_deg_per_s=0.05, fps=15.0, verbose=True):
    import trimesh

    rng = np.random.default_rng(seed)
    sm = sensor or SensorModel()
    os.makedirs(os.path.join(out_dir, "depth"), exist_ok=True)

    cache_dir = cache_dir or os.path.dirname(os.path.abspath(out_dir))
    gt_path = os.path.join(cache_dir, f"gt_head_{gt_voxel * 1e4:.0f}.ply")
    if os.path.exists(gt_path):
        gt = trimesh.load(gt_path, process=False)
    else:
        t0 = time.time()
        v, f = make_ground_truth_mesh(gt_voxel)
        gt = trimesh.Trimesh(v, f, process=True)
        if gt.volume < 0:
            gt.invert()
        gt.export(gt_path)
        if verbose:
            print(f"ground-truth mesh: {len(gt.faces)} triangles ({time.time() - t0:.0f} s)")
    V, F = np.asarray(gt.vertices), np.asarray(gt.faces)
    hair_face = hair_mask(V[F].mean(1))
    scene = make_scene(V, F)

    poses = orbit_trajectory(rng, deg_per_frame)
    frames = []
    R_drift = np.eye(3)
    g_world = np.array([0, -1.0, 0])
    t0 = time.time()
    for i, T in enumerate(poses):
        z, tri, n = raycast_mesh(V, F, T, sm.fx, sm.fy, sm.cx, sm.cy, sm.width, sm.height, scene)
        d = apply_sensor(z, tri, n, hair_face, T, sm, rng)
        name = f"depth/{i:06d}.u16"
        write_depth_u16(os.path.join(out_dir, name), d)
        # IMU: attitude = reference<-device with a slow random-walk drift; device frame == camera frame here
        step = np.radians(gyro_drift_deg_per_s / fps) * rng.standard_normal(3)
        R_drift = _exp_so3(step) @ R_drift
        att = R_drift @ T[:3, :3]
        grav = T[:3, :3].T @ g_world + 0.002 * rng.standard_normal(3)
        frames.append({"index": i, "t": i / fps, "depth": name,
                       "gravity_device": grav.tolist(), "attitude_device_wxyz": R_to_quat(att).tolist()})
        if verbose and (i % 50 == 0 or i == len(poses) - 1):
            print(f"  frame {i + 1}/{len(poses)}  valid {np.mean(d > 0) * 100:.0f}%  ({time.time() - t0:.0f} s)")

    meta = {
        "format": FORMAT_NAME, "version": FORMAT_VERSION, "source": "synthetic",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "device": "synthetic TrueDepth model",
        "depth": {"width": sm.width, "height": sm.height, "scale_m": 1e-4, "filtered": False,
                  "orientation": "sensor-native"},
        "intrinsics": {"fx": sm.fx, "fy": sm.fy, "cx": sm.cx, "cy": sm.cy, "width": sm.width, "height": sm.height},
        "lens_distortion": None,
        "camera_from_device": np.eye(3).tolist(),
        "frames": frames,
        "ground_truth": {
            "mesh": os.path.relpath(gt_path, out_dir),
            "poses_world_from_camera": [T.tolist() for T in poses],
            "world_up": [0, 1, 0],
            "sensor_model": sm.__dict__,
            "seed": seed,
            "deg_per_frame": deg_per_frame,
        },
    }
    with open(os.path.join(out_dir, "session.json"), "w") as f:
        json.dump(meta, f)
    return out_dir


def _exp_so3(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
