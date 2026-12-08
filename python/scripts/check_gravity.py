#!/usr/bin/env python3
"""Check (and if needed find) the rotation between the phone's motion-sensor axes and the
depth camera's buffer axes, `camera_from_device` in session.json.

It uses the camera poses that the reconstruction estimated from geometry alone. If
camera_from_device is right, gravity measured in every frame and rotated into the world with
that frame's pose points the same way. We score all 24 axis-aligned rotations and report the
best. Run it on any real orbit scan (walking around the head gives plenty of rotation):

    python3 scripts/reconstruct.py SESSION --out out/s1
    python3 scripts/check_gravity.py SESSION out/s1/poses.json
"""
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402

from headscan.session import Session, resolve_session_path  # noqa: E402


def candidates():
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            R = np.zeros((3, 3))
            for r, (c, s) in enumerate(zip(perm, signs)):
                R[r, c] = s
            if np.linalg.det(R) > 0:
                yield R


def main():
    sess = Session.load(resolve_session_path(os.path.expanduser(sys.argv[1])))
    P = json.load(open(sys.argv[2]))
    poses = [np.array(T) for T in P["poses_world_from_camera"]]
    ids = P["frame_ids"]
    g_dev = np.array([sess.frames[i].gravity_device for i in ids], float)
    g_dev /= np.linalg.norm(g_dev, axis=1, keepdims=True)
    R_wc = np.array([T[:3, :3] for T in poses])
    rows = []
    for R in candidates():
        gw = np.einsum("nij,jk,nk->ni", R_wc, R, g_dev)
        m = gw.mean(0)
        m /= np.linalg.norm(m)
        spread = np.degrees(np.arccos(np.clip(gw @ m, -1, 1)))
        rows.append((np.median(spread), R))
    rows.sort(key=lambda r: r[0])
    cur = sess.camera_from_device
    cur_score = next((s for s, R in rows if np.allclose(R, cur)), None)
    print("best camera_from_device (median spread of gravity in the world frame):")
    for s, R in rows[:3]:
        print(f"  {s:6.2f} deg  {R.astype(int).tolist()}")
    print(f"current value in session.json scores {cur_score if cur_score is not None else 'n/a (not axis-aligned)'} deg")
    if cur_score is not None and cur_score > rows[0][0] + 1.0:
        print("-> update SessionWriter.swift (camera_from_device) to the best matrix above.")
    print("note: a pure turn about the vertical cannot tell 'up' from 'down'; if the two best scores are\n"
          "close, open preview.png from reconstruct.py: the crown must be at the top of the 'side' view.")


if __name__ == "__main__":
    main()
