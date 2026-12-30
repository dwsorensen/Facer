#!/usr/bin/env python3
"""How well does a real scan agree with itself? The first and second half of the scan are fused
separately, with the poses of the detail pass, and the two surfaces compared where both were seen.

    facerfuse SESSION OUT --detail 1.0 --hold-out [--segments 0]
    python3 scripts/consistency.py SESSION OUT/detail.json [OTHER/detail.json ...]

There is no pose truth for a real scan. With --hold-out the detail pass never used every other
second of frames to build the model or to correct poses; only those frames are fused here, so the
score is not flattered by fitting. It measures consistency, not accuracy: a wrong depth scale does
not show. In a full orbit the halves see opposite sides and overlap at grazing angles, which adds
to the numbers. Prints, per detail.json: robust standard deviation (1.4826 x median |distance|) of
the whole head, of its smooth part (skin), and the 95th percentile, in mm (pairs over 10 mm apart
are different surfaces and left out; "far" is their share).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402
from scipy.ndimage import uniform_filter  # noqa: E402

from headscan.filters import vertex_normal_maps  # noqa: E402
from headscan.pipeline import Params, prepare_depth  # noqa: E402
from headscan.session import Session, resolve_session_path  # noqa: E402
from headscan.tsdf import TSDFVolume  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("session")
ap.add_argument("detail", nargs="+")
ap.add_argument("--frames", type=int, default=140, help="at most this many held-out frames")
ap.add_argument("--json", action="store_true", help="one JSON line instead of the table")
a = ap.parse_args()
s = Session.load(resolve_session_path(os.path.expanduser(a.session)))
K, P = s.intrinsics, Params(z_max=float(s.meta.get("max_depth_m") or 0.8))
runs = [json.load(open(f)) for f in a.detail]
t = np.array([f.t for f in s.frames])
t -= t[0]
held = np.array([int(x) % 2 == 1 for x in t])        # same rule as facerfuse --hold-out
ok = held & np.all([[r > 0 for r in d["rms_mm"]] for d in runs], 0)
ids = np.nonzero(ok)[0]
ids = ids[::max(1, -(-len(ids) // a.frames))]
depth = {i: prepare_depth(s.read_depth(i), P) for i in ids}
first = t[ids] < (t[ids[0]] + t[ids[-1]]) / 2

T0 = np.array(runs[0]["poses_world_from_camera"])
pts = []
for i in ids[::6]:
    V, _ = vertex_normal_maps(depth[i][0], K.fx, K.fy, K.cx, K.cy, 0.01)
    pts.append(V[depth[i][0] > 0][::97] @ T0[i][:3, :3].T + T0[i][:3, 3])
pts = np.concatenate(pts)
top = np.percentile(pts[:, 1], 99.5)
c = np.median(pts[pts[:, 1] > top - 0.24], 0)
c[1] = top - 0.11

rows = []
for name, d in zip(a.detail, runs):
    T = np.array(d["poses_world_from_camera"])
    vols = []
    for half in (first, ~first):
        v = TSDFVolume(c - 0.15, 0.0015, (200,) * 3, 0.006)
        for i in ids[half]:
            v.integrate(depth[i][1], K, T[i])
        vols.append(v)
    e, smooth, far, k = [], [], [], K.scaled(0.5)
    for i in ids[:: max(1, len(ids) // 14)]:
        (Va, Na), (Vb, Nb) = [v.raycast(k, T[i], z_near=P.z_min, z_far=P.z_max) for v in vols]
        m = (Na != 0).any(-1) & (Nb != 0).any(-1) & (np.abs(Na @ T[i][:3, 2]) > 0.6)
        r = ((Va - Vb) * Na).sum(-1)[m] * 1e3
        flat = np.linalg.norm(np.stack([uniform_filter(Na[..., q], 7) for q in range(3)], -1), axis=-1)[m] > 0.985
        near = np.abs(r) < 10
        e.append(r[near])
        smooth.append(r[near & flat])
        far.append(~near)
    e, smooth, far = np.abs(np.concatenate(e)), np.abs(np.concatenate(smooth)), np.concatenate(far)
    rows.append(dict(run=name, head=1.4826 * np.median(e), skin=1.4826 * np.median(smooth), p95=np.percentile(e, 95),
                     far=100 * far.mean(), n=len(e)))
if a.json:
    print(json.dumps(dict(session=os.path.basename(os.path.normpath(a.session)), rows=rows), default=float))
else:
    print(f"{len(ids)} held-out frames, {t[ids[-1]]:.0f} s; first vs second half, mm")
    for r in rows:
        print(f"  head {r['head']:.2f}  skin {r['skin']:.2f}  p95 {r['p95']:.2f}  far {r['far']:.1f}%  ({r['n']} points)  {r['run']}")
