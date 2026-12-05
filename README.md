# head-scan

Scan a person's head with an iPhone and get a closed, printable mesh (STL in mm, base at z=0).

Two parts:

* `ios/` – a SwiftUI capture app for the **front TrueDepth camera** (the Face ID sensor). The
  operator walks around the subject (or the subject turns on a stool) while the app records depth,
  colour, camera intrinsics, lens-distortion tables and motion, guided by voice and haptic cues.
  It saves a session folder you copy off the phone. Written but **not yet built or run on a device**.
* `python/` – the reconstruction: point-to-plane ICP tracking against the growing model, a
  truncated signed distance volume (TSDF), marching cubes, then a closed mesh with a flat neck cut.
  Tested on synthetic TrueDepth-like data with a known ground-truth head.

## Why TrueDepth and not the rear LiDAR

The rear LiDAR gives 256x192 depth that Apple smooths heavily; it is made for rooms, not faces, and
loses detail like ears and nose shape. TrueDepth gives 640x480 depth with roughly 1 mm noise at
40 cm, which is the right range for a head. The cost is that the screen faces the subject, so the
operator can't see it while scanning; the app talks and buzzes instead.

## Quick start

```
cd python
pip install -r requirements.txt
python3 scripts/demo.py            # baseline synthetic scan, ~2 minutes
python3 scripts/demo.py --all      # all six variants + out/SUMMARY.md
python3 scripts/reconstruct.py /path/to/session   # a real phone session
python3 -m pytest tests
```

Outputs land in `python/out/<variant>/`: `head.stl`, `head.ply`, `results.json` and five figures
(depth frames, tracking error, renders, error map, error statistics).

## Results on synthetic data

See `python/out/SUMMARY.md` and `HANDOFF.md`. In short: about 0.1 mm RMS error on observed skin
and under 2 mm worst-case camera drift with the assumed sensor noise. The largest risk is depth
calibration: a 0.5% scale error raises the skin error to about 1.1 mm.

## More

* `HANDOFF.md` – decisions, how the pipeline works, what the numbers mean, risks, next steps.
* `docs/FORMAT.md` – the session folder format shared by the app and the Python code.
* `ios/README.md` – building the app with XcodeGen.
* `CLAUDE.md` – notes for Claude Code working in this repo.
