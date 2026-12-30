# CLAUDE.md

Guidance for Claude Code working in this repo. Read HANDOFF.md first for status and next steps.

## What this is

An iPhone head scanner for 3D printing: the iPhone 15 Pro's front TrueDepth camera records depth
frames while the phone circles a seated person; a
KinectFusion-style pipeline tracks the camera, fuses frames into a signed-distance volume and
extracts a closed, printable mesh.

```
ios/Facer/           SwiftUI app "Facer" (XcodeGen spec in ios/project.yml; formerly HeadScan)
ios/Fusion/          Metal port of the pipeline (fusion + meshing), used by the app and FacerFuse
ios/Character/       talking character: face rig, lip sync, recording; used by the app and the Mac viewer
mac/                 macOS scan viewer (XcodeGen spec in mac/project.yml), see mac/README.md
ios/FacerFuse/       macOS CLI running ios/Fusion on a session, to compare with Python
python/headscan/     reconstruction library
  session.py         session folder reader/writer (format: docs/FORMAT.md)
  filters.py         per-pixel depth kernels (numba)
  tsdf.py            volume integration + ray casting (numba, one voxel/pixel per thread)
  icp.py             projective point-to-plane ICP (numba pairing, 6x6 solve in numpy)
  pipeline.py        per-frame loop: clean depth -> pyramid -> predict -> ICP -> integrate
  mesh.py            closed-surface extraction, neck cut, statue finish (sculpt, thin, drape), print frame
  refine.py          second pass: head-only re-alignment to the finished model, finer re-fusion
  segments.py        used by refine: ~3 s segments of the scan aligned to each other (undoes slow drift)
  prior.py           person-shaped fill of unseen space (radial map + skull/neck template)
  distortion.py      Apple lens-distortion lookup table -> pinhole depth
  synth/             procedural ground-truth head, TrueDepth-like sensor model, orbit generator
  evaluate.py, report.py, viz.py   benchmark metrics and figures
python/scripts/      demo.py (synthetic benchmark), reconstruct.py (any session), check_gravity.py,
                     preview_vs_final.py (live preview vs each stage of the final model),
                     consistency.py (first vs second half of a real scan, on held-out frames)
python/tests/        fast unit tests
docs/FORMAT.md       the contract between the app and the pipeline
```

## Commands

```sh
cd python
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt pytest
.venv/bin/python -m pytest -q tests               # ~2 s
.venv/bin/python scripts/demo.py                  # synthetic benchmark, ~1 min on the Mac, writes out/baseline/
.venv/bin/python scripts/demo.py --all            # all variants + out/SUMMARY.md
.venv/bin/python scripts/reconstruct.py SESSION_DIR_OR_ZIP --out out/NAME
.venv/bin/python scripts/check_gravity.py SESSION_DIR_OR_ZIP out/NAME/poses.json
.venv/bin/python scripts/preview_vs_final.py SESSION_DIR_OR_ZIP --out out/NAME_pvf   # ~20 min for 700 frames

cd ios && xcodegen && open Facer.xcodeproj        # needs: brew install xcodegen
xcodebuild test -project Facer.xcodeproj -scheme Facer \
  -destination 'platform=iOS Simulator,name=iPhone 17 Pro'
```

Use Python 3.12 (open3d has no 3.13/3.14 wheels). On Linux, open3d needs `libegl1 libgl1` from
apt. The .xcodeproj and Info.plist are generated: edit `ios/project.yml`, not them. Signing
lives in `ios/Config/Local.xcconfig` (gitignored).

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
  they are the reference for the Metal port in ios/Fusion. Keep them that way rather than
  vectorising, and when you change one, change its Metal twin and re-check with facerfuse +
  scripts/evaluate_outputs.py (ios/README.md has the numbers to match).

## Things that are unverified (check before trusting)

* On-device fusion (ios/Fusion): matches Python on the Mac GPU and in the Simulator; speed and
  memory on the phone's GPU not yet measured.
* `camera_from_device` in SessionWriter.swift (IMU axes -> camera axes): now derived from the
  rotation coordinator; confirm on the first real scan with check_gravity.py.
* Apple distortion lookup-table handling in distortion.py.
* IMU vs capture timestamps being on the same clock (now converted explicitly; compare `t` and
  `imu_t` in a real session.json).
* The sensor noise numbers in synth/sensor.py are assumptions, not measurements.
* The detail pass on the phone (DetailPass.swift, after every scan): time and peak memory are
  unmeasured; the memory gate assumes 20 bytes per fine voxel + 64 MB and half of
  os_proc_available_memory. On the Mac (220024, 713 frames, 0.75 mm): 43 s, estimated peak 2.5 GB.
* Segment alignment on the phone (SegmentAlign.swift, inside the detail pass): time and memory
  unmeasured; +1-3 s on the Mac.

## Working style

* **Push freely.** The remote is `github.com/dwsorensen/Facer` (branch `main`). Daniel wants
  agents to commit and push to it whenever a feature is done and tests pass; no need to ask
  first. Keep commits focused, with messages that say what changed and why. Never force-push or
  rewrite history that's already on the remote.
* Data (`python/data/`) and meshes are gitignored; figures and results.json are committed.
* When changing the pipeline, re-run `scripts/demo.py --all` and compare with out/SUMMARY.md.
* Daniel (the owner) is an experimental physicist (single-photon detectors, metrology): be
  direct, give numbers with how they were measured, spell out acronyms outside his field.
