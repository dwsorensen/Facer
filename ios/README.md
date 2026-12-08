# Facer iOS app

**Status (Dec 7 2026):** runs on an iPhone 15 Pro (iOS 26) and has produced a real scan; 13 unit
tests pass in the Simulator. Fusion now runs **live while recording**; the fusion code is the
one checked against Python below, but the live path (camera → GPU, frame rate, memory on the
phone) has not yet been run on the phone.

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
build/Build/Products/Release/facerfuse SESSION_DIR OUT_DIR --python   # Python's volume and cut, for comparing
build/Build/Products/Release/facerfuse SESSION_DIR OUT_DIR --views    # the app's settings; renders the viewer from 6 sides
cd ../python && .venv/bin/python scripts/evaluate_outputs.py data/synth_baseline OUT_DIR   # synthetic only
```

Writes poses.json, head.ply, head.stl and volume.bin (and checks that the stored volume re-meshes
to the same surface). Other flags: `--cut CM`, `--preset crisp|natural|smooth|soft`, `--preview`
(the live view's shading of the last frame), `--live-skip N` (the live pass sees every N-th
frame, as on the phone when its GPU falls behind), `--no-gyro` (live pass without the gyro
check), `--detail MM` (the detail pass; also writes detail.json with its per-frame poses, fit
and which frames it fused). Measured on an M1 Pro (Dec 7 2026), with `--python`:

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

The main screen works like a camera app: the live depth view fills a 3:4 frame, and below it
there are three buttons. **Left**: your scans (it shows the latest model). **Centre**: play to
start, stop to end; the ring around it fills as the scan goes round (two loops). **Right**:
display style. **Top right (•••)**: the *exclude beyond* slider. There is no other text on
screen; distance and pace come from the voice and haptic cues.

1. **Display.** The right-hand button opens a sheet with colour scales (Turbo, Viridis, Magma,
   Mono) and contour themes: Night (teal and yellow), Topo (map tints, brown lines), Heat
   (MATLAB "hot"), Arctic, Ember, Miami (pink-to-cyan lines on indigo) and Paper (graphite on
   paper). Contours are drawn every *Line spacing* (1–20 mm, every 5th line stronger) after an
   edge-preserving *Smoothing* of the depth (0–10 px; it averages only neighbours within 15 mm,
   so the face is not blended into the background). Black is no data: try hair, glasses, a
   black sweater, a window behind you.
2. **Exclude beyond.** ••• opens a slider (25–100 cm). Anything further away disappears from the
   view as you slide, and the fusion treats it as empty space. It is saved with each scan
   (`max_depth_m`), and reconstruct.py uses it.
3. **A scan.** Seat someone (or put a mannequin head, a ball or a box on a stool). Phone in
   portrait, screen toward them, 30 to 40 cm away. Tap play and walk round them, following the
   voice: one loop at eye level, then a second loop with the phone higher, tilted down at the
   crown. The frame now shows the **model being built, live**, seen from where the phone is
   (clay; blue where it has only been seen once or twice). An amber edge means tracking is
   lost: go back to where it was last fine. Ticks every 10°; "Closer" / "Back" keeps you in the
   25 to 45 cm band; "Slower" above 35°/s. Tap stop: the model opens a moment later.
4. **The model.** Turn it with a finger. *Clay* / *Coverage* (orange = never seen, filled in).
   *Adjust*: **Base** sets where the flat bottom is cut (15–44 cm below the crown; 28 by
   default, raise it to keep the shoulders), and **Smoothing** has four presets (Crisp, Natural,
   Smooth, Soft) or fine control: *Radius* (blur of the distance field, mm), *Strength* (0 =
   only where data is thin, 100% = everywhere), *Polish* (Taubin passes: evens bumps without
   shrinking), *Filled areas* (extra smoothing where the camera never looked), *Sculpt*
   (feature-preserving denoising: removes sensor speckle, keeps creases) and *Clothing* (below
   the chin only: removes collar flaps and fabric clutter and smooths the rest, like a sculpted
   bust). *Advanced*: *Thin bits* (removes flaps thinner than twice this) and *Detail grid*
   (voxel of the second pass, 0.5–1.5 mm, default 0.75; right end = off). Each change
   re-meshes the stored volume in a few seconds and is saved; new scans start with the last
   settings used. After a scan the live (1.5 mm) model opens at once, then "Refining detail…"
   runs the second pass (every saved frame re-aligned to the head, fused at the detail grid)
   and the model reloads when it is done. The share button exports the STL (millimetres, z up, flat base at z = 0:
   ready for a slicer); ••• › *Rebuild from All Frames* fuses the saved frames again (the live
   model skips frames if the GPU falls behind).
5. **Send the raw scan to the Mac.** In *Scans*, touch and hold a scan › *Share Scan Data
   (.zip)* for AirDrop; the same menu shows a single depth frame in 3D. On the Mac:

```sh
cd python && .venv/bin/python scripts/reconstruct.py ~/Downloads/20261207-153000.zip --out out/first
.venv/bin/python scripts/check_gravity.py ~/Downloads/20261207-153000.zip out/first/poses.json
```

## What to check on the first run (and report back)

* The camera picture should look like a mirror. The depth view must line up with it (same
  orientation, same side). If the depth view is rotated or flipped relative to the camera
  picture, the display transform is wrong.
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
| `Facer/ContentView.swift` | camera-style main screen: live depth view or live model (3:4), scans thumbnail / play-stop with progress ring / display; ••• exclude-beyond slider; display sheet with rendered swatches; pauses the camera while Scans or a model is open |
| `Facer/DepthColormap.swift` | colour scales and contour themes (base, line and index-line colours by depth, or cycling by level for Miami), exclusion distance, rotated and mirrored like the preview |
| `Facer/LiveFusion.swift` | real-time fusion while recording: engine prepared from the live calibration, frames queued to the GPU (skipped past a backlog of 3), ray-cast preview from the current pose, mesh + save on stop |
| `Facer/ModelStore.swift` | `model/` folder (STL, PLY, info, volume, thumbnail), app-wide settings, live/remesh/rebuild builders, pending-model registry |
| `Facer/Selfie3D.swift` | depth frame → triangle mesh, SceneKit turntable viewer, PLY export; also loads a frame from a saved scan |
| `Facer/ModelView.swift` | model viewer and editor: waits for a live model or rebuilds, clay / coverage, Adjust sheet (base cut, smoothing presets and sliders, debounced re-mesh), STL share |
| `Facer/ScansView.swift` | scan grid with thumbnails: tap to open; touch and hold: share STL, share zip, one depth frame, delete |
| `Fusion/FusionShaders.swift` | Metal kernels (compiled at run time): undistort, edge mask, bilateral, pyramid, normals, TSDF integration, ray casting, ICP sums, closed field |
| `Fusion/FusionSession.swift` | reads a session folder for fusion (intrinsics, distortion remap, gravity) |
| `Fusion/FusionEngine.swift` | per-frame loop as in pipeline.py: prepare, pyramid, predict, coarse-to-fine ICP, integrate |
| `Fusion/MeshExtractor.swift` | mesh.py port: closed field on the GPU, loop-traced marching cubes, largest observed part, smoothing of filled areas, STL/PLY; sculpt (bilateral normal filtering), thin-part opening, clothing finish (`drape_blend`); `MeshSettings`, `FusedVolume` protocol, `StoredVolume` (volume.bin) |
| `Fusion/DetailPass.swift` | refine.py port: head-only re-alignment of every saved frame to the live model, fused into a finer grid cropped to the person; memory gate (coarsens the grid to fit half of the available memory) |
| `Fusion/ModelScene.swift` | the viewer's SceneKit scene, shared with facerfuse: procedural studio light, soft key with shadows, rim, ambient occlusion; offscreen snapshots |
| `FacerFuse/main.swift` | macOS command-line wrapper around `Fusion/` (see above) |
| `FacerTests/` | orientation table, depth-view rotation, selfie mesh + PLY size, marching cubes watertightness, STL, contour smoothing, every display style + exclusion, neck-cut height, stored volume round trip, presets, smoothing, detail-pass pose lookup and memory gate |
| `Config/Base.xcconfig` | bundle id and signing; includes the gitignored `Config/Local.xcconfig` |
| `project.yml` | XcodeGen spec, including the Info.plist keys (camera, motion, file sharing) |
