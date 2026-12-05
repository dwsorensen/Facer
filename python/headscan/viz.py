"""Headless figure helpers: shaded mesh renders by ray casting (no OpenGL needed)."""
from __future__ import annotations

import numpy as np


def look_at(eye, target, up=(0, 1, 0)):
    """World-from-camera pose for a camera at eye looking at target (OpenCV axes: x right, y down, z forward)."""
    eye, target, up = (np.asarray(a, float) for a in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(z, np.array([0, 0, 1.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], 1)
    T[:3, 3] = eye
    return T


def raycast_mesh(vertices, faces, T_wc, fx, fy, cx, cy, w, h, scene=None):
    """Cast one ray per pixel. Returns (z-depth, hit triangle id, hit normal in world), inf / -1 on miss."""
    import open3d as o3d

    if scene is None:
        scene = make_scene(vertices, faces)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    d_cam = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, dtype=float)], -1)
    d_w = d_cam @ T_wc[:3, :3].T
    o = np.broadcast_to(T_wc[:3, 3], d_w.shape)
    rays = np.concatenate([o, d_w], -1).astype(np.float32)
    ans = scene.cast_rays(o3d.core.Tensor(rays))
    t = ans["t_hit"].numpy()  # in units of the (unnormalised) direction, i.e. z depth
    tri = ans["primitive_ids"].numpy().astype(np.int64)
    tri[~np.isfinite(t)] = -1
    n = ans["primitive_normals"].numpy()
    return t, tri, n


def make_scene(vertices, faces):
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3d.core.Tensor(np.asarray(vertices, np.float32))
    m.triangle.indices = o3d.core.Tensor(np.asarray(faces, np.int32))
    scene.add_triangles(m)
    return scene


def shade(vertices, faces, eye, target, up=(0, 1, 0), size=(480, 560), fov_deg=30.0,
          colors=None, scene=None, light=None):
    """Lambert-shaded RGB image of a mesh. colors: optional per-face RGB in [0,1]."""
    h, w = size
    f = 0.5 * h / np.tan(np.radians(fov_deg) / 2)
    T = look_at(eye, target, up)
    t, tri, n = raycast_mesh(vertices, faces, T, f, f, w / 2 - 0.5, h / 2 - 0.5, w, h, scene)
    hit = tri >= 0
    view = (np.asarray(target, float) - np.asarray(eye, float))
    view /= np.linalg.norm(view)
    if light is None:
        light = -view + 0.6 * np.asarray(up, float) + 0.3 * T[:3, 0]
    light = np.asarray(light, float) / np.linalg.norm(light)
    nn = n.copy()
    flip = np.sum(nn * view, -1) > 0
    nn[flip] *= -1
    lam = np.clip(np.sum(nn * light, -1), 0, 1)
    I = 0.25 + 0.75 * lam
    img = np.ones((h, w, 3))
    base = np.full((h, w, 3), 0.82)
    if colors is not None:
        base[hit] = colors[tri[hit]]
    img[hit] = base[hit] * I[hit, None]
    return img
