"""Read and write scan sessions.

A session is a folder written by the iPhone app (or by the synthetic generator):

    <session>/
      session.json          metadata, intrinsics, per-frame list (see docs/FORMAT.md)
      depth/000000.u16      raw little-endian uint16, row-major, height x width,
                            units of depth.scale_m metres (default 0.1 mm), 0 = no data
      color/000000.jpg      optional colour frame (not used by the geometry pipeline yet)

Depth is the z coordinate (distance along the optical axis), not the ray length,
in the sensor's native buffer orientation. The intrinsics refer to that same buffer.
"""
from __future__ import annotations

import json
import os
import zipfile
from dataclasses import dataclass, field

import numpy as np

FORMAT_NAME = "headscan-session"
FORMAT_VERSION = 1


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def scaled(self, s: float) -> "Intrinsics":
        """Intrinsics for an image downsampled by factor 1/s (s=0.5 halves the size).

        Uses the pixel-centre convention: a pixel centre at u maps to (u+0.5)*s-0.5.
        """
        return Intrinsics(self.fx * s, self.fy * s,
                          (self.cx + 0.5) * s - 0.5, (self.cy + 0.5) * s - 0.5,
                          int(round(self.width * s)), int(round(self.height * s)))

    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])


@dataclass
class Frame:
    index: int
    t: float
    depth_file: str
    color_file: str | None = None
    gravity_device: np.ndarray | None = None      # CoreMotion gravity, device frame, units of g
    attitude_device_wxyz: np.ndarray | None = None  # CoreMotion attitude quaternion (reference <- device)


@dataclass
class Session:
    root: str
    meta: dict
    intrinsics: Intrinsics
    depth_scale_m: float
    frames: list[Frame]
    camera_from_device: np.ndarray = field(default_factory=lambda: np.eye(3))
    lut: np.ndarray | None = None          # Apple lensDistortionLookupTable (undistorted -> distorted)
    lut_center: tuple[float, float] | None = None

    # ---------------------------------------------------------------- loading
    @staticmethod
    def load(root: str) -> "Session":
        with open(os.path.join(root, "session.json")) as f:
            meta = json.load(f)
        if meta.get("format") != FORMAT_NAME:
            raise ValueError(f"{root}: not a {FORMAT_NAME} folder")
        k = meta["intrinsics"]
        intr = Intrinsics(k["fx"], k["fy"], k["cx"], k["cy"], k["width"], k["height"])
        frames = []
        for fr in meta["frames"]:
            frames.append(Frame(
                index=fr["index"], t=fr.get("t", 0.0), depth_file=fr["depth"],
                color_file=fr.get("color"),
                gravity_device=np.array(fr["gravity_device"]) if fr.get("gravity_device") else None,
                attitude_device_wxyz=np.array(fr["attitude_device_wxyz"]) if fr.get("attitude_device_wxyz") else None,
            ))
        s = Session(root, meta, intr, meta["depth"].get("scale_m", 1e-4), frames)
        if meta.get("camera_from_device"):
            s.camera_from_device = np.array(meta["camera_from_device"], dtype=float).reshape(3, 3)
        ld = meta.get("lens_distortion")
        if ld and ld.get("lookup_table"):
            s.lut = np.array(ld["lookup_table"], dtype=np.float64)
            s.lut_center = tuple(ld["center"])
        return s

    def read_depth(self, i: int, undistort: bool = True) -> np.ndarray:
        """Depth of frame i in metres, float32, 0 where there is no data. If the session has Apple's
        lens-distortion table, the map is resampled to an ideal pinhole camera first."""
        fr = self.frames[i]
        raw = np.fromfile(os.path.join(self.root, fr.depth_file), dtype="<u2")
        raw = raw.reshape(self.intrinsics.height, self.intrinsics.width)
        d = raw.astype(np.float32) * np.float32(self.depth_scale_m)
        if undistort and self.lut is not None and len(self.lut) > 1:
            if getattr(self, "_undist", None) is None:
                from .distortion import Undistorter
                self._undist = Undistorter(self.lut, self.lut_center, self.intrinsics.width, self.intrinsics.height)
            d = self._undist(d)
        return d

    def gravity_camera(self, i: int) -> np.ndarray | None:
        g = self.frames[i].gravity_device
        if g is None:
            return None
        g = self.camera_from_device @ g
        return g / np.linalg.norm(g)

    def attitude_camera(self, i: int) -> np.ndarray | None:
        """Rotation reference <- camera from the IMU attitude, or None."""
        q = self.frames[i].attitude_device_wxyz
        if q is None:
            return None
        return quat_to_R(q) @ self.camera_from_device.T

    @property
    def ground_truth(self) -> dict | None:
        return self.meta.get("ground_truth")


# ------------------------------------------------------------------ writing
def write_depth_u16(path: str, depth_m: np.ndarray, scale_m: float = 1e-4) -> None:
    q = np.round(np.nan_to_num(depth_m, nan=0.0) / scale_m)
    q = np.clip(q, 0, 65535).astype("<u2")
    q.tofile(path)


def quat_to_R(q_wxyz) -> np.ndarray:
    w, x, y, z = q_wxyz / np.linalg.norm(q_wxyz)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def R_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion (w, x, y, z)."""
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
        elif i == 1:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def resolve_session_path(path: str, extract_root: str | None = None) -> str:
    """Accept a session folder, or a .zip of one (as AirDropped from the app's Scans screen).

    A zip is extracted once into `extract_root/<zip name>/` (default: python/data/scans/) and the
    folder inside it that holds session.json is returned. Re-running on the same zip reuses the
    extracted copy.
    """
    if os.path.isdir(path) or not path.lower().endswith(".zip"):
        return path
    if extract_root is None:
        extract_root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "scans")
    dest = os.path.join(extract_root, os.path.splitext(os.path.basename(path))[0])
    if not os.path.isdir(dest):
        tmp = dest + ".partial"
        with zipfile.ZipFile(path) as z:
            z.extractall(tmp)   # zipfile drops absolute paths and ".." components
        os.replace(tmp, dest)
    for root, dirs, files in os.walk(dest):
        dirs[:] = [d for d in dirs if not d.startswith("__MACOSX")]
        if "session.json" in files:
            return root
    raise FileNotFoundError(f"{path}: no session.json inside")
