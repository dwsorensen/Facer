# Facer iOS app

**Status (Dec 7 2026):** runs on an iPhone 15 Pro (iOS 26) and has produced a real scan; 7 unit
tests pass in the Simulator. On-device fusion has run in the Simulator on that scan (identical
mesh to the Mac) but not yet on the phone's GPU.

What it does: records synchronized front TrueDepth depth (640×480, unfiltered), colour and
motion data to a session folder (docs/FORMAT.md), then **fuses it into a closed, printable head
mesh on the phone's GPU** (`Fusion/`, a Metal port of the Python pipeline) and shares it as an
STL. It guides the operator by voice and haptics, because with the front camera the screen faces
the person being scanned. The same scan folder still works with `python/scripts/reconstruct.py`.

The app was called HeadScan; the bundle id is still `com.dwsorensen.headscan` so scans already on
the phone stay, and the folder format is still `headscan-session`.

## Build and install

```sh
brew install xcodegen          # once
cd ios && xcodegen             # writes Facer.xcodeproj from project.yml
open Facer.xcodeproj
```

Signing: put your team and a bundle id in `Config/Local.xcconfig` (gitignored; see
`Config/Base.xcconfig`). Plug in the iPhone (Developer Mode on: Settings › Privacy & Security),
pick it as the run destination, press Run. iOS 17 or later. With a free Personal Team the app
stops launching after 7 days; press Run again to renew.

Tests: `xcodebuild test -project Facer.xcodeproj -scheme Facer -destination 'platform=iOS Simulator,name=iPhone 17 Pro'`.

From the command line, without opening Xcode (phone plugged in and unlocked):

```sh
xcodebuild -project Facer.xcodeproj -scheme Facer -configuration Release -destination 'generic/platform=iOS' \
  -derivedDataPath build -allowProvisioningUpdates build
xcrun devicectl list devices                     # the phone's identifier
xcrun devicectl device install app --device <ID> build/Build/Products/Release-iphoneos/Facer.app
```

### facerfuse: the app's fusion on the Mac

The `FacerFuse` target is a macOS command-line tool built from the same `Fusion/` sources, for
checking the Metal port against Python:

```sh
xcodebuild -project Facer.xcodeproj -scheme FacerFuse -configuration Release -derivedDataPath build build
build/Build/Products/Release/facerfuse SESSION_DIR OUT_DIR     # writes poses.json, head.ply, head.stl
cd ../python && .venv/bin/python scripts/evaluate_outputs.py data/synth_baseline OUT_DIR   # synthetic only
```

Measured on an M1 Pro (Dec 7 2026):

| | Python (numba, CPU) | Metal (facerfuse) |
|---|---|---|
| synth_baseline, 380 frames: skin RMS error | 0.109 mm | 0.108 mm |
| synth_baseline: max drift | 1.67 mm | 1.59 mm |
| synth_baseline: time | ~91 s | 4.9 s (10.7 ms/frame + 0.5 s meshing) |
| real scan 20261207-204403, 244 frames: time | 14 s | 3.2 s |
| real scan: pose difference Metal vs Python | | median 0.14 mm / 0.03°, max 1.6 mm / 0.29° |
| real scan: surface distance Metal vs Python | | median 0.23 mm, 95th pct 0.47 mm |

The differences come from float32 on the GPU vs float64 in Python, and from the mesher:
marching cubes is done by tracing each cell's contour loops (no lookup tables), with saddle
faces decided by the asymptotic decider so neighbouring cells agree; the mesh is watertight and
manifold (unit test `MeshTests`). The Simulator's debug build took 58 s for the real scan.

## Things to try

1. **Depth view.** The layers icon at the top right swaps the camera picture for live depth;
   the palette button picks the colours (Turbo, Viridis, Magma, Greyscale, or Contours: an
   iso-depth line every 5 mm, every 5th one brighter). The bar under the distance is the scale,
   70 cm (left) to 20 cm (right). Black is no data. Try hair, glasses, a black sweater, a window
   behind you. Black patches are where the pipeline gets nothing.
2. **3D selfie.** Hold the phone at arm's length and tap *3D selfie*. Drag to turn your face,
   pinch to zoom. *Shape* shows it as grey clay, which makes the noise and the holes obvious.
   The share button exports a coloured PLY in millimetres (opens in Preview, MeshLab, Blender).
   If the profile looks squashed or stretched, the intrinsics are off: tell Claude.
3. **A real scan.** Seat someone (or put a mannequin head, a ball or a box on a stool). Phone in
   portrait, screen toward them, 30 to 40 cm away. Pick **Walk around** (you circle them) or
   **Swivel chair** (phone on a tripod, they turn slowly). Tap **Start scan** and follow the
   voice: one loop at eye level, then a second loop with the phone higher, tilted down at the
   crown. The ring on screen fills as you go (two loops = 720°). Ticks every 10° (or every second
   in swivel mode); "Closer" / "Back" keeps you in the 25 to 45 cm band; "Slower" above 35°/s.
   Tap **Stop**. A card says how it went.
4. **Build the 3D model.** Tap *Build 3D model* on the card after a scan, or tap a scan in
   *Scans*. It fuses every frame on the GPU, then shows the closed mesh: *Clay* for shape,
   *Coverage* to see what the camera never saw (orange, filled in). The ••• menu shares the STL
   (millimetres, z up, flat base at z = 0: ready for a slicer) or rebuilds. The model is saved in
   the scan folder (`model/`), so it opens instantly next time.
5. **Send the raw scan to the Mac.** *Scans* › ••• › *Share scan data (.zip)* for AirDrop; the
   same menu shows a single depth frame in 3D. On the Mac:

```sh
cd python && .venv/bin/python scripts/reconstruct.py ~/Downloads/20261207-153000.zip --out out/first
.venv/bin/python scripts/check_gravity.py ~/Downloads/20261207-153000.zip out/first/poses.json
```

## What to check on the first run (and report back)

* The camera picture should look like a mirror. The depth view must line up with it (same
  orientation, same side). If the depth view is rotated or flipped relative to the camera
  picture, the display transform is wrong.
* The status line under the mode picker says "Ready. Depth 640×480." Anything else (320×240,
  an error) matters.
* The 3D selfie caption shows fx. For 640×480 depth it should be roughly 400 to 600 px.
  "guessed: no calibration data" means the depth stream carries no calibration, a problem for
  the scan files too.
* `session.json` of the first scan: `camera_from_device_source` should be
  `rotation-coordinator`, and `t` vs `imu_t` per frame should differ by under ~5 ms.

## Files

| File | What it does |
|---|---|
| `Facer/CaptureController.swift` | AVCaptureSession on the front TrueDepth camera, depth format choice, synchronized depth + colour, clock conversion, display orientation via `AVCaptureDevice.RotationCoordinator` |
| `Facer/SessionWriter.swift` | writes `depth/*.u16`, `color/*.jpg`, `session.json` (intrinsics scaled to the depth buffer, Apple distortion tables, IMU per frame, `camera_from_device` derived from the rotation coordinator) |
| `Facer/MotionRecorder.swift` | 100 Hz CoreMotion ring buffer, nearest-sample lookup, yaw from gyro · gravity |
| `Facer/ScanGuide.swift` | spoken and haptic cues: distance band, pace ticks, speed warning, loop progress |
| `Facer/ContentView.swift` | mirrored preview / depth view with colour-map picker and legend, distance, progress ring, start/stop, summary card with *Build 3D model*; pauses the camera while a full-screen view is open |
| `Facer/DepthColormap.swift` | depth colour maps (turbo, viridis, magma, grey, contours), rotated and mirrored like the preview |
| `Facer/Selfie3D.swift` | depth frame → triangle mesh, SceneKit turntable viewer, PLY export; also loads a frame from a saved scan |
| `Facer/ModelView.swift` | runs fusion on a saved scan (progress, cancel), stores `model/` in the scan folder, clay / coverage viewer, STL share |
| `Facer/ScansView.swift` | scan list: tap to build/open the model; menu: share STL, share zip, one depth frame, delete |
| `Fusion/FusionShaders.swift` | Metal kernels (compiled at run time): undistort, edge mask, bilateral, pyramid, normals, TSDF integration, ray casting, ICP sums, closed field |
| `Fusion/FusionSession.swift` | reads a session folder for fusion (intrinsics, distortion remap, gravity) |
| `Fusion/FusionEngine.swift` | per-frame loop as in pipeline.py: prepare, pyramid, predict, coarse-to-fine ICP, integrate |
| `Fusion/MeshExtractor.swift` | mesh.py port: closed field on the GPU, loop-traced marching cubes, largest observed part, smoothing of filled areas, STL/PLY |
| `FacerFuse/main.swift` | macOS command-line wrapper around `Fusion/` (see above) |
| `FacerTests/` | orientation table, depth-view rotation, selfie mesh + PLY size, marching cubes watertightness, STL |
| `Config/Base.xcconfig` | bundle id and signing; includes the gitignored `Config/Local.xcconfig` |
| `project.yml` | XcodeGen spec, including the Info.plist keys (camera, motion, file sharing) |
