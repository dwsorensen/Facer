#!/usr/bin/env python3
"""Score a reconstruction made elsewhere (e.g. by the app's Metal fusion, ios/FacerFuse) against a
synthetic session's ground truth, with the same metrics as demo.py.

    python3 scripts/evaluate_outputs.py data/synth_baseline out/metal_baseline

OUT_DIR must hold poses.json (reconstruct.py's keys) and head.ply (world metres, 'confidence').
"""
import json
import os
import sys
import types
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import trimesh  # noqa: E402

from headscan.evaluate import pose_errors, summarize, surface_errors  # noqa: E402
from headscan.synth.head import hair_mask  # noqa: E402
from headscan.session import Session  # noqa: E402


def main():
    sess_dir, out = sys.argv[1], sys.argv[2]
    sess = Session.load(sess_dir)
    P = json.load(open(os.path.join(out, "poses.json")))
    res = types.SimpleNamespace(frame_ids=P["frame_ids"], poses=[np.array(T) for T in P["poses_world_from_camera"]],
                                world_from_cam0=np.array(P["world_from_camera0"]))
    ply = trimesh.load(os.path.join(out, "head.ply"), process=False)
    conf = ply.metadata.get("_ply_raw", {}).get("vertex", {}).get("data", None)
    conf = np.asarray(conf["confidence"]) if conf is not None else np.ones(len(ply.vertices))
    mesh = trimesh.Trimesh(ply.vertices, ply.faces, process=False)
    mesh.vertex_attributes["confidence"] = conf

    dt, dr, A = pose_errors(res, sess)
    up = np.array(P.get("up", [0, 1, 0]), float)
    gt = trimesh.load(os.path.join(sess_dir, sess.ground_truth["mesh"]), process=False)
    cut = float(P["cut_height"]) if "cut_height" in P else float(np.min(mesh.vertices @ up))
    up_g = A[:3, :3] @ up
    cut_g = float((A[:3, :3] @ (up * cut) + A[:3, 3]) @ up_g)
    E = surface_errors(mesh, A, gt, up_g, cut_g)
    hair = hair_mask(E["rec_pts"])
    obs = E["rec_conf"] > 0.5
    groups = {"skin (observed)": E["rec_err_mm"][obs & ~hair], "hair (observed)": E["rec_err_mm"][obs & hair],
              "hole-filled": E["rec_err_mm"][~obs]}
    r = {
        "frames": len(res.frame_ids),
        "drift_max_mm": round(float(dt.max()), 3), "drift_final_mm": round(float(dt[-1]), 3),
        "rot_drift_max_deg": round(float(dr.max()), 3),
        "surface_error_mm": {k: {kk: round(vv, 3) for kk, vv in summarize(v).items()} for k, v in groups.items() if len(v)},
        "skin_signed_bias_mm": round(float(np.mean((E["rec_err_mm"] * E["rec_sign"])[obs & ~hair])), 3),
        "hole_filled_area_fraction": round(float(np.mean(~obs)), 4),
        "completeness_within_1mm": round(float(np.mean(E["gt_err_mm"] < 1.0)), 4),
        "completeness_within_2mm": round(float(np.mean(E["gt_err_mm"] < 2.0)), 4),
        "watertight": bool(mesh.is_watertight), "mesh_triangles": int(len(mesh.faces)),
        "mesh_volume_cm3": round(float(mesh.volume) * 1e6, 1),
    }
    print(json.dumps(r, indent=1))
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(r, f, indent=2)


if __name__ == "__main__":
    main()
