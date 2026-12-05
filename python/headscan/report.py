"""Figures for the synthetic benchmark."""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import cm, colors  # noqa: E402

from .viz import make_scene, shade  # noqa: E402


def fig_frames(sess, path, n=6):
    idx = np.linspace(0, len(sess.frames) - 1, n).astype(int)
    fig, axs = plt.subplots(1, n, figsize=(3.0 * n, 3.6))
    for a, i in zip(axs, idx):
        d = sess.read_depth(i)
        im = a.imshow(np.where(d > 0, d * 100, np.nan), cmap="turbo", vmin=25, vmax=55)
        a.set_title(f"frame {i}: {np.mean(d > 0) * 100:.0f}% valid", fontsize=9)
        a.axis("off")
    fig.colorbar(im, ax=axs, shrink=0.7, label="depth (cm)")
    fig.suptitle("Simulated TrueDepth frames (sensor orientation; white = no data)")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_tracking(res, sess, dt, dr, A, path):
    gt = np.array([np.array(sess.ground_truth["poses_world_from_camera"][i])[:3, 3] for i in res.frame_ids])
    est = np.array([(A @ T)[:3, 3] for T in res.poses])
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
    a = axs[0]
    a.plot(gt[:, 0] * 100, gt[:, 2] * 100, "k-", lw=3, alpha=0.3, label="true path")
    a.plot(est[:, 0] * 100, est[:, 2] * 100, "C3-", lw=1, label="estimated")
    a.plot(0, 0, "o", color="0.5", ms=40, alpha=0.3)
    a.set_aspect("equal")
    a.set_xlabel("x (cm)")
    a.set_ylabel("z (cm)")
    a.set_title("Camera path, top view (head in the middle)")
    a.legend(fontsize=8)
    a = axs[1]
    a.plot(dt, "C0", label="position error (mm)")
    a.set_xlabel("frame")
    a.set_ylabel("mm", color="C0")
    b = a.twinx()
    b.plot(dr, "C1", label="rotation error (deg)")
    b.set_ylabel("degrees", color="C1")
    a.set_title(f"Pose drift: max {dt.max():.2f} mm, {dr.max():.2f} deg")
    a = axs[2]
    ratio = np.array([i.get("eig_ratio", np.nan) for i in res.info])
    pairs = np.array([i.get("n", np.nan) for i in res.info], float)
    a.semilogy(ratio, "C2")
    a.set_xlabel("frame")
    a.set_ylabel("weakest / strongest direction", color="C2")
    b = a.twinx()
    b.plot(pairs / 1e3, "C7", lw=0.8)
    b.set_ylabel("matched points (thousands)", color="C7")
    a.set_title("How well the geometry pins the pose")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _views(center, r=0.55):
    c = np.asarray(center)
    return [("front", c + [0, 0.03, r]), ("side", c + [r, 0.03, 0.0]), ("three-quarter back", c + [-0.39, 0.08, -0.39]),
            ("top", c + [0.0, r, 0.05])]


def fig_renders(gt, rec_gt_frame, path, center=(0, 0.07, 0)):
    views = _views(center)
    fig, axs = plt.subplots(2, len(views), figsize=(3.4 * len(views), 7.6))
    sg = make_scene(gt.vertices, gt.faces)
    sr = make_scene(rec_gt_frame.vertices, rec_gt_frame.faces)
    for j, (name, eye) in enumerate(views):
        up = (0, 0, -1) if name == "top" else (0, 1, 0)
        axs[0, j].imshow(shade(gt.vertices, gt.faces, eye, center, up=up, scene=sg, size=(420, 360)))
        axs[1, j].imshow(shade(rec_gt_frame.vertices, rec_gt_frame.faces, eye, center, up=up, scene=sr, size=(420, 360)))
        axs[0, j].set_title(name)
        for a in axs[:, j]:
            a.axis("off")
    axs[0, 0].text(-20, 210, "ground truth", rotation=90, va="center", fontsize=12)
    axs[1, 0].text(-20, 210, "reconstruction", rotation=90, va="center", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_error_map(rec_gt_frame, face_err_mm, face_filled, path, vmax=0.5, center=(0, 0.07, 0)):
    views = _views(center)
    cmap = matplotlib.colormaps["viridis"]
    norm = colors.Normalize(0, vmax)
    col = cmap(norm(face_err_mm))[:, :3]
    col[face_filled] = [0.85, 0.35, 0.35]
    fig, axs = plt.subplots(1, len(views), figsize=(3.4 * len(views), 4.4))
    sr = make_scene(rec_gt_frame.vertices, rec_gt_frame.faces)
    for a, (name, eye) in zip(axs, views):
        up = (0, 0, -1) if name == "top" else (0, 1, 0)
        a.imshow(shade(rec_gt_frame.vertices, rec_gt_frame.faces, eye, center, up=up, scene=sr,
                       colors=col, size=(420, 360)))
        a.set_title(name)
        a.axis("off")
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=axs, shrink=0.75, label="distance to true surface (mm); red = hole filled, not observed")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def fig_error_stats(groups, gt, rec_gt_frame, path, heights=(0.16, 0.08, 0.05)):
    import trimesh

    fig, axs = plt.subplots(1, 1 + len(heights), figsize=(4.2 * (1 + len(heights)), 4.2))
    a = axs[0]
    bins = np.linspace(0, 1.5, 61)
    for name, e in groups.items():
        if len(e):
            a.hist(e, bins=bins, histtype="step", density=True, lw=1.5,
                   label=f"{name}: RMS {np.sqrt(np.mean(e ** 2)):.2f} mm")
    a.set_xlabel("distance to true surface (mm)")
    a.set_yticks([])
    a.legend(fontsize=8)
    a.set_title("Surface error distribution")
    for a, h in zip(axs[1:], heights):
        for mesh, c, lab in ((gt, "k", "truth"), (rec_gt_frame, "C3", "reconstruction")):
            sec = mesh.section(plane_origin=[0, h, 0], plane_normal=[0, 1, 0])
            if sec is None:
                continue
            for ent in sec.discrete:
                a.plot(ent[:, 0] * 100, ent[:, 2] * 100, c, lw=1.6 if c == "k" else 0.9, alpha=0.6 if c == "k" else 1,
                       label=lab)
                lab = None
        a.set_aspect("equal")
        a.set_title(f"horizontal slice at y = {h * 100:.0f} cm")
        a.set_xlabel("x (cm)")
        a.set_ylabel("z (cm)")
        a.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
