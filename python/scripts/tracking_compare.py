"""Compare the two Metal trackers on the same frames. Only synthetic scans have pose truth."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def measure(session, data):
    ids = data["frame_ids"]
    info = data["info"]
    poses = np.array(data["poses_world_from_camera"])
    used = np.array([f["fused"] for f in info])
    ms = data["seconds"] * 1000 / len(ids)
    print(f'{data["mode"]:6} {sum(used):4}/{len(ids)} fused '
          f'{sum(not f["ok"] for f in info):4} lost '
          f'{sum(f["recovered"] for f in info):3} recovered {ms:5.1f} ms', end=" ")
    if "ground_truth" in session:
        truth = np.array(session["ground_truth"]["poses_world_from_camera"])[ids]
        ref = poses[0] @ np.linalg.inv(truth[0]) @ truth
        err = np.linalg.norm(poses[used, :3, 3] - ref[used, :3, 3], axis=1) * 1000
        print(f'position p95/max {np.percentile(err,95):.2f}/{max(err):.2f} mm', end=" ")
        delta = poses[used, :3, :3] @ ref[used, :3, :3].transpose(0, 2, 1)
        label = "rotation"
    else:
        samples = [session["frames"][i].get("attitude_device_wxyz") for i in ids]
        ok = used & np.array([s is not None for s in samples])
        if not any(ok):
            print()
            return
        q = np.array([s for s, valid in zip(samples, ok) if valid])
        imu = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix() @ np.array(session["camera_from_device"]).T
        offsets = poses[ok, :3, :3] @ imu.transpose(0, 2, 1)
        delta = offsets @ offsets[0].T
        label = "IMU disagreement"
    angles = np.rad2deg(Rotation.from_matrix(delta).magnitude())
    print(f'{label} p95/max {np.percentile(angles,95):.2f}/{max(angles):.2f} deg', flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("scans", type=Path, nargs="+")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--mode", choices=["GPT", "Claude"])
    parser.add_argument("--no-gyro", action="store_true")
    args = parser.parse_args()
    for scan in args.scans:
        session = json.loads((scan / "session.json").read_text())
        print(scan.name, flush=True)
        for mode in ([args.mode] if args.mode else ["Claude", "GPT"]):
            with tempfile.TemporaryDirectory() as folder:
                subprocess.run([args.binary.resolve(), scan, folder, "--tracking-only", "--tracking", mode,
                                "--live-skip", str(args.stride)] + (["--no-gyro"] if args.no_gyro else []),
                               check=True, stdout=subprocess.DEVNULL)
                measure(session, json.loads((Path(folder) / "tracking.json").read_text()))
