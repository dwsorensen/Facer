#!/usr/bin/env python3
"""One-command synthetic benchmark: make a fake TrueDepth scan of a known head, reconstruct it,
and measure the error.

    python3 scripts/demo.py                  # baseline (about 3 minutes on a laptop)
    python3 scripts/demo.py --variant noisy  # see VARIANTS below
    python3 scripts/demo.py --all            # every variant, plus a summary table

Outputs go to out/<variant>/: figures, results.json, head.stl (millimetres, z up), head.ply.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import warnings  # noqa: E402

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

from headscan import report  # noqa: E402
from headscan.evaluate import pose_errors, summarize, surface_errors  # noqa: E402
from headscan.mesh import extract, to_print_frame  # noqa: E402
from headscan.pipeline import Params, reconstruct  # noqa: E402
from headscan.session import Session  # noqa: E402
from headscan.synth.generate import generate  # noqa: E402
from headscan.synth.head import hair_mask  # noqa: E402
from headscan.synth.sensor import SensorModel  # noqa: E402

# name: (sensor overrides, trajectory overrides, pipeline overrides, description)
VARIANTS = {
    "baseline": ({}, {}, {}, "assumed TrueDepth noise, 2 deg per frame, two loops, geometry-only tracking"),
    "noisy": (dict(noise_k=12e-3, lateral_blur_px=1.6, speck_drop=0.05), {}, {},
              "twice the depth noise, blurrier, 5% random dropouts"),
    "fast": ({}, dict(deg_per_frame=5.0), {}, "5 deg between frames (moving 2.5x faster, or dropping frames)"),
    "dark_hair": (dict(hair_drop=0.97, hair_noise_mult=4.0), {}, {}, "almost no returns from hair"),
    "scale_error": (dict(scale_error=0.005), {}, {}, "sensor reads depth 0.5% long (calibration error)"),
    "imu": ({}, {}, dict(use_imu=True), "baseline plus the gyro as a rotation prior"),
    "nearest": ({}, {}, dict(subpix=False, angle_weight=False),
                "baseline fused the old way: nearest depth pixel, equal weights"),
    "subpix_only": ({}, {}, dict(angle_weight=False), "bilinear depth, equal weights"),
    "angle_only": ({}, {}, dict(subpix=False), "nearest depth, angle/distance weights"),
}


def run(variant, data_dir, out_root, force=False):
    s_over, t_over, p_over, desc = VARIANTS[variant]
    sess_dir = os.path.join(data_dir, "synth_" + ("baseline" if variant in ("imu", "nearest", "subpix_only", "angle_only") else variant))
    if force or not os.path.exists(os.path.join(sess_dir, "session.json")):
        print(f"[{variant}] generating synthetic scan -> {sess_dir}")
        generate(sess_dir, sensor=SensorModel(**s_over), cache_dir=data_dir, **t_over)
    out = os.path.join(out_root, variant)
    os.makedirs(out, exist_ok=True)
    sess = Session.load(sess_dir)

    print(f"[{variant}] reconstructing {len(sess.frames)} frames")
    res = reconstruct(sess, Params(**p_over))
    t0 = time.time()
    mesh = extract(res.volume, res.up)
    t_mesh = time.time() - t0
    mesh.export(os.path.join(out, "head.ply"))
    to_print_frame(mesh, res.up).export(os.path.join(out, "head.stl"))

    print(f"[{variant}] evaluating")
    import trimesh

    gt = trimesh.load(os.path.join(sess_dir, sess.ground_truth["mesh"]), process=False)
    dt, dr, A = pose_errors(res, sess)
    up_g = A[:3, :3] @ res.up
    cut_g = float((A[:3, :3] @ (res.up * mesh.metadata["cut_height"]) + A[:3, 3]) @ up_g)
    E = surface_errors(mesh, A, gt, up_g, cut_g)
    rec = E["rec_mesh_gt_frame"]
    hair = hair_mask(E["rec_pts"])
    obs = E["rec_conf"] > 0.5
    groups = {"skin (observed)": E["rec_err_mm"][obs & ~hair], "hair (observed)": E["rec_err_mm"][obs & hair],
              "hole-filled": E["rec_err_mm"][~obs]}
    E2 = surface_errors(mesh, A, gt, up_g, cut_g, n_samples=100_000, align_icp=True)
    obs2 = (E2["rec_conf"] > 0.5) & ~hair_mask(E2["rec_pts"])

    # figures
    report.fig_frames(sess, os.path.join(out, "fig1_depth_frames.png"))
    report.fig_tracking(res, sess, dt, dr, A, os.path.join(out, "fig2_tracking.png"))
    report.fig_renders(gt, rec, os.path.join(out, "fig3_renders.png"))
    import open3d as o3d
    from headscan.viz import make_scene
    fc = rec.triangles_center
    face_err = make_scene(gt.vertices, gt.faces).compute_distance(o3d.core.Tensor(fc.astype(np.float32))).numpy() * 1e3
    conf_f = np.asarray(mesh.vertex_attributes["confidence"])[mesh.faces].mean(1)
    report.fig_error_map(rec, face_err, conf_f < 0.5, os.path.join(out, "fig4_error_map.png"))
    report.fig_error_stats(groups, gt, rec, os.path.join(out, "fig5_error_stats.png"))

    results = {
        "variant": variant, "description": desc, "frames": len(res.frame_ids),
        "seconds_tracking_and_fusion": round(res.seconds, 1), "seconds_meshing": round(t_mesh, 1),
        "seconds_per_frame": round(res.seconds / len(res.frame_ids), 3),
        "tracking_lost_frames": int(sum(not i.get("ok", True) for i in res.info)),
        "drift_max_mm": round(float(dt.max()), 3), "drift_final_mm": round(float(dt[-1]), 3),
        "rot_drift_max_deg": round(float(dr.max()), 3),
        "surface_error_mm": {k: {kk: round(vv, 3) for kk, vv in summarize(v).items()} for k, v in groups.items() if len(v)},
        "skin_error_after_rigid_align_mm": {k: round(v, 3) for k, v in summarize(E2["rec_err_mm"][obs2]).items()},
        "skin_signed_bias_mm": round(float(np.mean((E["rec_err_mm"] * E["rec_sign"])[obs & ~hair])), 3),
        "hole_filled_area_fraction": round(float(np.mean(~obs)), 4),
        "completeness_within_1mm": round(float(np.mean(E["gt_err_mm"] < 1.0)), 4),
        "completeness_within_2mm": round(float(np.mean(E["gt_err_mm"] < 2.0)), 4),
        "watertight": bool(mesh.is_watertight),
        "mesh_triangles": int(len(mesh.faces)),
        "mesh_volume_cm3": round(float(mesh.volume) * 1e6, 1),
    }
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    sk = results["surface_error_mm"].get("skin (observed)", {})
    print(f"[{variant}] drift max {results['drift_max_mm']} mm / {results['rot_drift_max_deg']} deg; "
          f"skin RMS {sk.get('rms')} mm, p95 {sk.get('p95')} mm; filled {results['hole_filled_area_fraction'] * 100:.1f}% "
          f"of area; watertight {results['watertight']}")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="baseline", choices=list(VARIANTS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "..", "data"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "out"))
    ap.add_argument("--regenerate", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.data, exist_ok=True)
    names = list(VARIANTS) if a.all else [a.variant]
    rows = [run(n, a.data, a.out, a.regenerate) for n in names]
    if a.all:
        lines = ["| variant | what changes | drift max (mm / deg) | skin RMS (mm) | skin 95th pct (mm) | "
                 "hair RMS (mm) | hole-filled area | hole-fill RMS (mm) | watertight | s/frame |",
                 "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            e = r["surface_error_mm"]
            g = lambda k, q: e.get(k, {}).get(q, float("nan"))  # noqa: E731
            lines.append(f"| {r['variant']} | {r['description']} | {r['drift_max_mm']:.2f} / {r['rot_drift_max_deg']:.2f} | "
                         f"{g('skin (observed)', 'rms'):.2f} | {g('skin (observed)', 'p95'):.2f} | "
                         f"{g('hair (observed)', 'rms'):.2f} | {r['hole_filled_area_fraction'] * 100:.1f}% | "
                         f"{g('hole-filled', 'rms'):.2f} | {'yes' if r['watertight'] else 'NO'} | {r['seconds_per_frame']} |")
        table = "\n".join(lines)
        with open(os.path.join(a.out, "SUMMARY.md"), "w") as f:
            f.write("# Synthetic benchmark\n\nGenerated by `python3 scripts/demo.py --all`.\n\n" + table + "\n")
        print(table)


if __name__ == "__main__":
    main()
