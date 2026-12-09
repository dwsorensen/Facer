#!/usr/bin/env python3
"""Why does the final model look worse than the live preview? Render both from the same poses.

    python3 scripts/preview_vs_final.py ~/Downloads/20261208-201500.zip --out out/pvf

The live preview (LiveFusion.swift -> FusionEngine.renderPreview) is a ray cast of the live
1.5 mm volume from the phone's pose: the zero crossing of the raw fused distance field, with
normals from its gradient (central differences +-1 voxel), at half the depth resolution
(320x240), headlight shading, clay where seen 11+ times, blue where seen once or twice. It
shows only observed surface (weight > 0) and never the filled-in or finished model.

The final model goes through more steps. This script runs each of them on the session and renders every
stage with the preview's own shading, from the same camera poses, so the stage that loses the
quality shows up as the first column that looks worse:

  preview         ray cast of the live volume (the app's preview, ported: shade kernel included)
  live mesh       live volume -> closed mesh (closing rule, fill smoothing), no finishing
  live finished   live volume -> mesh with the app's finishing (thin parts, clothing, sculpt)
  detail mesh     detail pass (every frame re-aligned to the head, 0.75 mm, 2 rounds) -> closed mesh
  detail finished detail pass -> app's finishing = the Python twin of the app's final model
  app model       model/head.ply from the zip, if the scan has one (what the phone shows)

For every mesh it also maps the depth difference to the preview's surface (mm, red = mesh
in front of the preview surface, blue = behind) and prints how far each stage moved the surface.
Writes views.png (all stages, all views), diff.png, a full-size PNG per stage and view, and
stats.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
from numba import njit, prange  # noqa: E402

from headscan.mesh import extract  # noqa: E402
from headscan.pipeline import Params, reconstruct  # noqa: E402
from headscan.session import Session, resolve_session_path  # noqa: E402
from headscan.tsdf import _trilinear  # noqa: E402

CLAY = np.array([0.80, 0.78, 0.75])
FRESH = np.array([0.25, 0.55, 1.00])


@njit(parallel=True, cache=True)
def _sample(vol, origin, vs, P, out):
    for i in prange(P.shape[0]):
        out[i] = _trilinear(vol, (P[i, 0] - origin[0]) / vs - 0.5, (P[i, 1] - origin[1]) / vs - 0.5,
                            (P[i, 2] - origin[2]) / vs - 0.5)


def sample(vol_arr, origin, voxel, P):
    out = np.zeros(len(P), np.float32)
    if len(P):
        _sample(vol_arr, np.asarray(origin, np.float64), float(voxel), np.ascontiguousarray(P, np.float64), out)
    return out


def shade(P, N, hit, cam, seen=None):
    """FusionShaders.swift `shade`: headlight Lambert + a little specular, gamma 2.2. seen in [0, 1]
    tints from blue (thin data) to clay; None: clay everywhere."""
    h, w = hit.shape
    img = np.zeros((h, w, 3))
    if not hit.any():
        return img
    p, n = P[hit], N[hit]
    d = p - cam
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    lam = np.clip(-np.sum(n * d, 1), 0, 1)
    base = np.tile(CLAY, (len(p), 1)) if seen is None else FRESH + (CLAY - FRESH) * seen[:, None]
    c = base * (0.10 + 0.90 * lam)[:, None] + 0.18 * lam[:, None] ** 30
    img[hit] = np.clip(c, 0, 1) ** (1 / 2.2)
    return img


def render_preview(vol, intr, T, z_min, z_max):
    """-> (image, z-depth map with nan where nothing was hit)."""
    V, N = vol.raycast(intr, T, z_min, z_max)
    hit = np.any(V != 0, -1)
    w = sample(vol.weight, vol.origin, vol.voxel, V[hit])
    seen = np.clip((w - 1) / 10, 0, 1)
    img = shade(V.astype(float), N.astype(float), hit, T[:3, 3], seen)
    z = np.full(hit.shape, np.nan)
    z[hit] = (V[hit] - T[:3, 3]) @ T[:3, 2]
    return img, z


class MeshView:
    """Ray caster for one mesh with smooth (interpolated vertex) normals, as the app's viewer shades."""

    def __init__(self, mesh):
        from headscan.viz import make_scene
        self.V = np.asarray(mesh.vertices, float)
        self.F = np.asarray(mesh.faces, np.int64)
        self.VN = np.asarray(mesh.vertex_normals, float)
        self.scene = make_scene(self.V, self.F)

    def render(self, intr, T):
        import open3d as o3d
        w, h = intr.width, intr.height
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        d = np.stack([(u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, np.ones((h, w))], -1) @ T[:3, :3].T
        rays = np.concatenate([np.broadcast_to(T[:3, 3], d.shape), d], -1).astype(np.float32)
        a = self.scene.cast_rays(o3d.core.Tensor(rays))
        t = a["t_hit"].numpy()
        hit = np.isfinite(t)
        tri = a["primitive_ids"].numpy().astype(np.int64)[hit]
        uv = a["primitive_uvs"].numpy()[hit]
        f = self.F[tri]
        n = (self.VN[f[:, 0]] * (1 - uv[:, 0] - uv[:, 1])[:, None] + self.VN[f[:, 1]] * uv[:, 0, None]
             + self.VN[f[:, 2]] * uv[:, 1, None])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        P = np.zeros((h, w, 3))
        N = np.zeros((h, w, 3))
        P[hit] = T[:3, 3] + d[hit] * t[hit, None]
        N[hit] = n
        z = np.where(hit, t, np.nan)
        return shade(P, N, hit, T[:3, 3]), z


def pick_views(res, n):
    ok = [k for k, i in enumerate(res.info) if i.get("ok", True)]
    if not ok:
        ok = list(range(len(res.poses)))
    idx = np.linspace(0, len(ok) - 1, n + 1)[:-1].round().astype(int)
    return [ok[i] for i in idx]


def load_app_model(session_dir):
    import trimesh
    p = os.path.join(session_dir, "model", "head.ply")
    if not os.path.exists(p):
        return None, None
    info = None
    ip = os.path.join(session_dir, "model", "info.json")
    if os.path.exists(ip):
        with open(ip) as f:
            info = json.load(f)
    return trimesh.load(p, process=False), info


def diff_rgb(dz_mm, lim):
    import matplotlib
    c = matplotlib.colormaps["RdBu_r"]((np.nan_to_num(dz_mm) / lim + 1) / 2)[..., :3]
    c[~np.isfinite(dz_mm)] = 0.12
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="session folder or the app's .zip")
    ap.add_argument("--out", default=None)
    ap.add_argument("--views", type=int, default=6, help="camera poses from the scan to render from")
    ap.add_argument("--full-res", action="store_true", help="render at the depth resolution, not the preview's half")
    ap.add_argument("--detail-mm", type=float, default=None,
                    help="detail pass voxel (default: the app model's, else 0.75); 0 = skip the detail pass")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--diff-mm", type=float, default=1.0, help="colour scale of the difference maps (+-)")
    a = ap.parse_args()
    root = resolve_session_path(os.path.expanduser(a.session))
    out = a.out or os.path.join("out", "pvf_" + os.path.basename(os.path.normpath(root)))
    os.makedirs(out, exist_ok=True)

    sess = Session.load(root)
    app_mesh, app_info = load_app_model(root)
    st = (app_info or {}).get("settings") or {}
    cut_cm = st.get("neckCutCM", 28.0)
    finish = dict(thin_mm=st.get("thinMM", 2.25), sculpt_iters=st.get("sculpt", 20), drape_mm=st.get("drapeMM", 4.0))
    detail_mm = a.detail_mm if a.detail_mm is not None else ((app_info or {}).get("detailVoxelMM") or 0.75)
    z_max = float(sess.meta.get("max_depth_m") or 0.8)
    p = Params(z_max=z_max, max_frames=a.max_frames)
    print(f"{len(sess.frames)} frames; neck cut {cut_cm} cm; finishing {finish}; detail {detail_mm} mm; "
          f"app model: {'yes' if app_mesh is not None else 'no'}")

    t0 = time.time()
    res = reconstruct(sess, p)
    print(f"live pass: {time.time() - t0:.0f} s")
    live = res.volume
    up = res.up

    stages = {}   # name -> mesh
    t0 = time.time()
    stages["live mesh"] = extract(live, up, neck_cut_below_top=cut_cm / 100)
    stages["live finished"] = extract(live, up, neck_cut_below_top=cut_cm / 100, **finish)
    print(f"live meshes: {time.time() - t0:.0f} s")
    if detail_mm > 0:
        from headscan.refine import refine
        t0 = time.time()
        ok = [i.get("ok", True) for i in res.info]
        fine, _, _ = refine(sess, res.frame_ids, res.poses, live, up, p, passes=2, voxel=detail_mm / 1000, ok=ok,
                            depth_below_crown=max(cut_cm / 100 + 0.04, 0.30))
        stages["detail mesh"] = extract(fine, up, neck_cut_below_top=cut_cm / 100)
        stages["detail finished"] = extract(fine, up, neck_cut_below_top=cut_cm / 100, **finish)
        print(f"detail pass + meshes: {time.time() - t0:.0f} s")
    if app_mesh is not None:
        stages["app model"] = app_mesh
    for name, m in stages.items():
        m.export(os.path.join(out, name.replace(" ", "_") + ".ply"))

    intr = sess.intrinsics if a.full_res else sess.intrinsics.scaled(p.track_scale)
    views = pick_views(res, a.views)
    cols = ["preview"] + list(stages)
    viewers = {k: MeshView(m) for k, m in stages.items()}
    imgs, diffs = {}, {}
    stats = {"views": [int(res.frame_ids[k]) for k in views], "stages": {}}
    dz_all = {k: [] for k in stages}
    for vi, k in enumerate(views):
        T = res.poses[k]
        img, zp = render_preview(live, intr, T, p.z_min, z_max)
        imgs[("preview", vi)] = img
        for name, mv in viewers.items():
            im, zm = mv.render(intr, T)
            imgs[(name, vi)] = im
            dz = (zp - zm) * 1000      # > 0: mesh surface in front of (closer than) the preview's
            diffs[(name, vi)] = dz
            dz_all[name].append(dz[np.isfinite(dz)])
    for name in stages:
        d = np.concatenate(dz_all[name]) if dz_all[name] else np.zeros(0)
        d = d[np.abs(d) < 20]          # silhouette mismatches (background vs head) aren't surface error
        s = dict(median_abs_mm=float(np.median(np.abs(d))), p95_abs_mm=float(np.percentile(np.abs(d), 95)),
                 mean_signed_mm=float(np.mean(d)), pixels=int(d.size)) if d.size else {}
        stats["stages"][name] = s
        if s:
            print(f"  {name:16s} vs preview: median |dz| {s['median_abs_mm']:.3f} mm, 95th pct {s['p95_abs_mm']:.3f} mm, "
                  f"mean {s['mean_signed_mm']:+.3f} mm")
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # the depth buffer is in the sensor's landscape orientation; the phone is held in portrait
    def portrait(im):
        return np.rot90(im, -1)

    for (name, vi), im in imgs.items():
        plt.imsave(os.path.join(out, f"{name.replace(' ', '_')}_v{vi}.png"), portrait(im))
    nv = len(views)
    fig, ax = plt.subplots(nv, len(cols), figsize=(2.4 * len(cols), 3.2 * nv), squeeze=False)
    for vi in range(nv):
        for c, name in enumerate(cols):
            ax[vi, c].imshow(portrait(imgs[(name, vi)]))
            ax[vi, c].axis("off")
            if vi == 0:
                ax[vi, c].set_title(name)
    fig.suptitle("same camera poses, same shading (the app's preview kernel)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "views.png"), dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(nv, len(stages), figsize=(2.4 * len(stages), 3.2 * nv), squeeze=False)
    for vi in range(nv):
        for c, name in enumerate(stages):
            ax[vi, c].imshow(portrait(diff_rgb(diffs[(name, vi)], a.diff_mm)))
            ax[vi, c].axis("off")
            if vi == 0:
                ax[vi, c].set_title(name)
    fig.suptitle(f"surface vs preview, mm (red: in front, blue: behind, full scale +-{a.diff_mm:g} mm)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "diff.png"), dpi=110)
    plt.close(fig)
    print(f"wrote {out}/views.png, diff.png, stats.json and per-stage PNG/PLY files")


if __name__ == "__main__":
    main()
