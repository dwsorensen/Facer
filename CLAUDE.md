# CLAUDE.md

Guidance for Claude Code working in this repo. Read HANDOFF.md first for status and next steps.

## What this is

An iPhone head scanner for 3D printing: the iPhone 15 Pro's front TrueDepth camera records depth
frames while the phone circles a seated person (or the person turns on a swivel chair); a
KinectFusion-style pipeline tracks the camera, fuses frames into a signed-distance volume and
extracts a closed, printable mesh.

```
ios/                 SwiftUI capture app (XcodeGen spec in ios/project.yml)
python/headscan/     reconstruction library
  session.py         session folder reader/writer (format: docs/FORMAT.md)
  filters.py         per-pixel depth kernels (numba)
  tsdf.py            volume integration + ray casting (numba, one voxel/pixel per thread)
  icp.py             projective point-to-plane ICP (numba pairing, 6x6 solve in numpy)
  pipeline.py        per-frame loop: clean depth -> pyramid -> predict -> ICP -> integrate
  mesh.py            closed-surface extraction, neck cut, print-frame export
  distortion.py      Apple lens-distortion lookup table -> pinhole depth
  synth/             procedural ground-truth head, TrueDepth-like sensor model, orbit generator
  evaluate.py, report.py, viz.py   benchmark metrics and figures
python/scripts/      demo.py (synthetic benchmark), reconstruct.py (any session), check_gravity.py
python/tests/        fast unit tests
docs/FORMAT.md       the contract between the app and the pipeline
```

## Commands

```sh
cd python
pip install -r requirements.txt          # numpy scipy numba scikit-image trimesh matplotlib open3d
python3 -m pytest -q tests               # ~5 s
python3 scripts/demo.py                  # synthetic benchmark, ~2 min, writes out/baseline/
python3 scripts/demo.py --all            # all variants + out/SUMMARY.md, ~12 min
python3 scripts/reconstruct.py SESSION_DIR --out out/NAME     # real or synthetic session
python3 scripts/check_gravity.py SESSION_DIR out/NAME/poses.json

cd ios && xcodegen && open HeadScan.xcodeproj                 # needs: brew install xcodegen
```

On Linux, open3d needs `libegl1 libgl1` from apt. On macOS pip wheels are self-contained.

## Conventions (don't break these silently)

* Units: metres everywhere in code and session files; the exported STL is millimetres.
* Camera frame: x along a buffer row, y down, z forward (OpenCV). Depth = z, not ray length.
* Poses are 4x4 world <- camera. The reconstruction world frame: origin at frame 0's camera,
  y up (from IMU gravity), z = frame 0's view direction made horizontal.
* Depth buffers stay in the sensor's native orientation, unmirrored. Never rotate buffers to
  "portrait"; rotate poses instead.
* The session format is versioned (`"version": 1`). If you change it, bump the version and keep
  the reader able to load version 1.
* Kernels in filters.py / tsdf.py / icp.py are written as explicit per-element loops on purpose:
  they are the reference for a Metal port. Keep them that way rather than vectorising.

## Things that are unverified (check before trusting)

* All Swift code: never compiled. Marked `UNTESTED` / `UNVERIFIED` inline.
* `camera_from_device` in SessionWriter.swift (IMU axes -> camera axes): use check_gravity.py.
* Apple distortion lookup-table handling in distortion.py.
* IMU vs capture timestamps being on the same clock.
* The sensor noise numbers in synth/sensor.py are assumptions, not measurements.

## Working style

* **Push freely.** The remote is `github.com/dwsorensen/Facer` (branch `main`). Daniel wants
  agents to commit and push to it whenever a feature is done and tests pass; no need to ask
  first. Keep commits focused, with messages that say what changed and why. Never force-push or
  rewrite history that's already on the remote.
* Data (`python/data/`) and meshes are gitignored; figures and results.json are committed.
* When changing the pipeline, re-run `scripts/demo.py --all` and compare with out/SUMMARY.md.
* Daniel (the owner) is an experimental physicist (single-photon detectors, metrology): be
  direct, give numbers with how they were measured, spell out acronyms outside his field.
