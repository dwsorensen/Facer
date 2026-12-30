"""Fast checks of the core pieces. Run: python3 -m pytest -q tests  (or python3 tests/test_core.py)"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402

from headscan.distortion import Undistorter  # noqa: E402
from headscan.filters import vertex_normal_maps  # noqa: E402
from headscan.icp import exp_so3, track  # noqa: E402
from headscan.session import Intrinsics, Session, resolve_session_path, write_depth_u16  # noqa: E402
from headscan.tsdf import TSDFVolume  # noqa: E402

K = Intrinsics(300.0, 300.0, 159.5, 119.5, 320, 240)


def test_repeat_pass_protects_stable_surface():
    from headscan.tsdf import _agreement

    assert _agreement(0.0, 10, 1.0) == 1.0  # still learning
    assert _agreement(1.0, 64, 0.0) == 1.0  # empty space
    assert _agreement(0.0, 64, 0.0) == 1.0  # consistent measurement
    assert _agreement(0.0, 64, 0.5) < 0.2  # 3 mm disagreement at 6 mm truncation
    assert _agreement(0.0, 64, 1.0) < 0.05  # free-space carving


def sphere_depth(T_wc, center, radius, intr=K):
    """z-depth of a sphere seen from pose T_wc (analytic ray-sphere intersection)."""
    u, v = np.meshgrid(np.arange(intr.width), np.arange(intr.height))
    d = np.stack([(u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, np.ones(u.shape)], -1)
    dw = d @ T_wc[:3, :3].T
    o = T_wc[:3, 3] - center
    a = np.sum(dw * dw, -1)
    b = 2 * dw @ o
    c = o @ o - radius ** 2
    disc = b * b - 4 * a * c
    t = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a)
    return np.where(disc > 0, t, 0).astype(np.float32)


def test_session_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "depth"))
        d = np.random.default_rng(0).uniform(0.2, 0.6, (K.height, K.width)).astype(np.float32)
        d[0, 0] = 0
        write_depth_u16(os.path.join(tmp, "depth/000000.u16"), d)
        meta = {"format": "headscan-session", "version": 1,
                "depth": {"width": K.width, "height": K.height, "scale_m": 1e-4},
                "intrinsics": K.__dict__, "frames": [{"index": 0, "t": 0, "depth": "depth/000000.u16"}]}
        json.dump(meta, open(os.path.join(tmp, "session.json"), "w"))
        s = Session.load(tmp)
        back = s.read_depth(0)
        assert back[0, 0] == 0
        assert np.max(np.abs(back - d)) <= 0.5e-4 + 1e-7

        # the same folder zipped the way the app's share button does it (folder at the top level)
        import shutil
        scan = os.path.join(tmp, "zipsrc", "20261207-120000")
        shutil.copytree(tmp, scan, ignore=shutil.ignore_patterns("zipsrc"))
        zpath = shutil.make_archive(os.path.join(tmp, "20261207-120000"), "zip", os.path.join(tmp, "zipsrc"))
        found = resolve_session_path(zpath, extract_root=os.path.join(tmp, "extracted"))
        assert found == os.path.join(tmp, "extracted", "20261207-120000", "20261207-120000")
        assert np.array_equal(Session.load(found).read_depth(0), back)
        assert resolve_session_path(zpath, extract_root=os.path.join(tmp, "extracted")) == found  # reuses
        assert resolve_session_path(tmp) == tmp


def test_identity_lut_is_noop():
    d = np.random.default_rng(1).uniform(0.2, 0.6, (K.height, K.width)).astype(np.float32)
    und = Undistorter(np.zeros(42), (K.cx, K.cy), K.width, K.height)
    assert np.array_equal(und(d), d)


def test_tsdf_raycast_recovers_sphere():
    center, r = np.array([0, 0, 0.4]), 0.08
    vol = TSDFVolume(center - 0.12, 0.002, (120, 120, 120), 0.008)
    for ang in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        R = exp_so3(np.array([0, ang, 0]))
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = center - R @ np.array([0, 0, 0.4])
        vol.integrate(sphere_depth(T, center, r), K, T)
    V, N = vol.raycast(K, np.eye(4), 0.1, 1.0)
    hit = np.linalg.norm(N, axis=-1) > 0
    err = np.abs(np.linalg.norm(V[hit] - center, axis=-1) - r)
    assert hit.sum() > 1000 and np.sqrt(np.mean(err ** 2)) < 3e-4


def test_icp_recovers_small_motion():
    # one sphere leaves all rotations about its centre free and two leave the rotation about
    # the line through their centres free, so use three
    def scene_depth(T):
        out = np.zeros((K.height, K.width), np.float32)
        for c, r in (([0.03, 0, 0.4], 0.06), ([-0.05, 0.03, 0.37], 0.03), ([-0.02, -0.06, 0.36], 0.025)):
            d = sphere_depth(T, np.array(c), r)
            out = np.where((d > 0) & ((out == 0) | (d < out)), d, out)
        return out

    vol = TSDFVolume(np.array([-0.15, -0.15, 0.25]), 0.002, (150, 150, 150), 0.008)
    vol.integrate(scene_depth(np.eye(4)), K, np.eye(4))
    T_true = np.eye(4)
    T_true[:3, :3] = exp_so3(np.radians([1.0, -1.5, 0.5]))
    T_true[:3, 3] = [0.004, -0.003, 0.005]
    d = scene_depth(T_true)
    meas, intrs = [], []
    for s in (0.25, 0.5, 1.0):
        k = K.scaled(s)
        dd = d[::int(1 / s), ::int(1 / s)].copy() if s < 1 else d
        V, N = vertex_normal_maps(np.ascontiguousarray(dd), k.fx, k.fy, k.cx, k.cy, 0.01)
        meas.append((V, N))
        intrs.append(k)
    model = []
    for k in intrs:
        model.append(vol.raycast(k, np.eye(4), 0.1, 1.0))
    T, info = track(meas, model, intrs, np.eye(4), np.eye(4), iters=(6, 6, 10), dist_thr=(0.03, 0.02, 0.01),
                    pivot=np.array([0, 0, 0.4]))
    assert info["ok"]
    assert np.linalg.norm(T[:3, 3] - T_true[:3, 3]) < 5e-4
    assert np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ T_true[:3, :3]) - 1) / 2, -1, 1))) < 0.1



def test_segments_undo_slow_drift():
    # a lumpy "head" (three spheres) seen over 12 s from a swinging camera; the tracked poses drift
    from headscan.segments import align_segments

    balls = [((0, 0, 0.35), 0.075), ((0.03, -0.02, 0.29), 0.03), ((-0.045, 0.045, 0.31), 0.028)]
    centre = np.array([0, 0, 0.35])

    def depth(T):
        z = np.stack([sphere_depth(T, np.array(c), r) for c, r in balls])
        return np.where((z > 0).any(0), np.where(z > 0, z, 9).min(0), 0).astype(np.float32)

    truth, tracked, times = [], [], np.arange(96) / 8
    for t in times:
        R = exp_so3(np.array([0.2 * np.sin(t), 0.5 * np.sin(0.8 * t), 0]))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, centre - R @ np.array([0, 0, 0.35])
        D = np.eye(4)                                   # drift: up to 4 mm and 2 degrees by the end
        D[:3, :3] = exp_so3(np.radians([0, 2, 1]) * t / 12)
        D[:3, 3] = centre - D[:3, :3] @ centre + np.array([0.003, -0.002, 0.002]) * t / 12
        truth.append(T)
        tracked.append(D @ T)
    use = [k % 7 != 3 for k in range(96)]               # unusable frames get a correction too
    out, info = align_segments(times, tracked, use, centre, lambda k: depth(truth[k]), K, 0.1, 1.0)
    assert info["segments"] == 4 and not info.get("failed")

    def error(poses):
        """head points in the first frame's terms, mm: how far each frame's pose is off"""
        p = np.array([[0.03, -0.02, 0.26, 1], [-0.06, 0.05, 0.3, 1], [0.05, 0.05, 0.31, 1]])
        off = [T @ np.linalg.inv(T0) @ p.T for T, T0 in zip(poses, truth)]
        return np.array([1e3 * np.linalg.norm((o - off[0])[:3], axis=0).max() for o in off])

    before, after = error(tracked), error(out)
    assert before.max() > 4 and after.max() < 1.6 and after.mean() < 0.3 * before.mean(), (before.max(), after.max(), after.mean())

    # too short to split: untouched
    same, info = align_segments(times[:12], tracked[:12], use[:12], centre, lambda k: depth(truth[k]), K, 0.1, 1.0)
    assert info["segments"] == 0 and np.array_equal(same, tracked[:12])


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)


def test_drape_cleans_below_the_chin_only():
    """mesh.drape: a 2 mm plate below the chin is removed, the same plate on the head is kept,
    and the base (the cut) stays flat."""
    from headscan.mesh import DRAPE_FROM, DRAPE_FULL, drape
    vox, n, trunc = 0.001, 64, 0.004
    g = (np.arange(n) + 0.5) * vox                       # up = +y
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    top = 0.032 + (DRAPE_FROM + DRAPE_FULL) / 2          # the ramp is centred in the grid
    cut, y_head, y_body = 0.0025, 0.0555, 0.0085         # head plate above the ramp, body plate below
    assert y_head > top - DRAPE_FROM and y_body < top - DRAPE_FULL
    F = (np.maximum(np.abs(X - 0.032), np.abs(Z - 0.032)) - 0.010) / trunc   # 20 mm column
    for yc in (y_head, y_body):                          # 2 mm plates sticking out of it
        plate = np.maximum.reduce([np.abs(Y - yc) - 0.001, np.abs(X - 0.050) - 0.008, np.abs(Z - 0.032) - 0.008])
        F = np.minimum(F, plate / trunc)
    F = np.maximum(F, (cut - Y) / trunc).astype(np.float32)
    out = drape(F, Y, top, cut, 3.0, trunc)
    near = (np.abs(X - 0.050) < 0.004) & (np.abs(Z - 0.032) < 0.004)
    head, body = near & (np.abs(Y - y_head) < 1e-4), near & (np.abs(Y - y_body) < 1e-4)
    assert head.sum() > 10 and body.sum() > 10
    assert (F[head] < 0).all() and np.array_equal(out[head], F[head])
    assert (F[body] < 0).all() and (out[body] > 0).all()
    assert (out[Y < cut] > 0).all() and (out[(Y > cut + 0.001) & (Y < cut + 0.003) & (np.abs(X - 0.032) < 0.005) & (np.abs(Z - 0.032) < 0.005)] < 0).all()


def test_gyro_gate_passes_drift_and_stops_a_false_lock():
    # twin of DetailPassTests.testGyroGatePassesDriftAndStopsAFalseLock
    from scipy.spatial.transform import Rotation
    from headscan.pipeline import GyroGate

    def rot(deg, axis):
        return Rotation.from_rotvec(np.radians(deg) * np.asarray(axis, float)).as_matrix()

    poses, gyro = [], []
    for k in range(40):
        t = k / 12
        Rg = rot(30 * t, [0, 1, 0]) @ rot(10, [1, 0, 0])
        R = rot(-5 * t, [0, 1, 0]) @ Rg
        if 20 <= k < 28:
            R = rot(20, [0, 0, 1]) @ R
        T = np.eye(4)
        T[:3, :3] = R
        poses.append(T)
        gyro.append(None if k == 5 else (Rg, t))
    ok = [k != 3 for k in range(40)]
    passed = GyroGate.filter(poses, gyro, ok)
    assert [k for k, p in enumerate(passed) if not p] == [3] + list(range(20, 28))
