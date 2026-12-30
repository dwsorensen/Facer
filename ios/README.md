# Facer iOS app

Facer records synchronized front TrueDepth depth frames, colour and motion data. The GPU
builds a 3D model during recording. Standard saves the live surface. HD and 4K refine the surface after capture. Unseen areas remain open. Use Adjust to prepare a closed model for printing.

The app was called HeadScan; the bundle id is still `com.dwsorensen.headscan` so scans already on
the phone stay, and the folder format is still `headscan-session`.

## Tracking

The camera's **GPT / Claude** menu selects the tracker before recording. GPT is the initial
choice. Claude keeps the original depth tracker. Both run on-device. Rebuilding a raw scan
uses the tracker recorded with it. See [Tracking](TRACKING.md) for methods and replay results.

## Scan resolution

Use the upper-left menu before recording. HD is the initial selection. The menu remembers the last choice and shows the delivered color dimensions under its name.

| Mode | Color target | JPEG quality | Target grid |
|---|---|---|---|
| Standard | 640 × 480 | 85% | 1.5 mm |
| HD | 1920 × 1080 | 95% | 0.75 mm |
| 4K | 3840 × 2160 | 95% | 0.375 mm |

Only camera formats paired with depth are eligible. When an exact format is unavailable, the app selects a supported width up to the target. The depth sensor uses its own resolution. JPEG encoding has three slots. When all are busy, depth tracking continues and that frame has no photo.

The live grid stays at 1.5 mm. HD and 4K realign saved frames after capture, using a coarser grid if memory requires it. The original live surface is the fallback if refinement fails. Check the viewer’s ••• menu for the actual grid. Grid spacing is not a measurement accuracy guarantee.

Color projects the front image onto depth-consistent faces of HD and 4K meshes, blending into multiview vertex colors toward oblique or occluded regions. The original frame is the texture. There is no separate UV atlas to export.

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

Phone builds are always optimized (`-O`), Debug included (`project.yml`). Without that the default
preview style takes 868 ms per 640×480 frame instead of 7.7 ms (measured on an M1 Pro), and the app
crawls. To step through code in the debugger on the phone, remove those two lines temporarily.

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
and which frames it fused), `--segments SECONDS` (length of the scan segments the detail pass
aligns to each other, default 3, 0 = off), `--hold-out` (the detail pass never fuses every other
second of frames, so `python/scripts/consistency.py` can score it on them). Measured on an M1 Pro (Dec 7 2026), with `--python`:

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
   portrait, screen toward them, 30 to 40 cm away. Tap play and walk around them. Make one loop at eye level, then a second loop with the phone higher, tilted down at the
   crown. The frame now shows the **model being built, live**, seen from where the phone is
   (clay; blue where it has only been seen once or twice). An amber edge means tracking is
   lost. Return to a previously scanned view. If GPT shows “Hold steady”, pause briefly
   while it checks alignment. Tap stop to finish. Higher resolutions take longer to process.
4. **View or regenerate a model.** Drag to turn it and pinch to zoom. Blue marks thinly
   observed areas. Coverage highlights areas with low confidence in orange.
   After capture, Facer processes color and verifies the editable model before removing
   the original frames. **Keep Raw Scans** in the resolution menu or Scan Settings
   retains the photos and depth files for future scans. Failed processing keeps the originals.
   For an existing local scan, select it in Scans and tap **Compact**, or open the model
   and choose **••• › Save Model & Delete Raw Scan**. Confirm to remove local source frames.
   Existing ZIP archives stay unchanged.

   For a raw scan, tap ••• in the viewer or on a scan in Scans and choose **Regenerate Model**.
   This replays the original depth frames with the recorded tracker, using
   the recorded depth limit when available. It replaces the previous model and adjustments
   after a successful rebuild. Raw data stays on the phone. A replay can differ slightly
   because saved depths are quantized and live capture may skip frames.

   The viewer starts in **Color** and falls back to **Clay** if saved photos are unavailable.
   Older scans align their frames once on first use. Cancel or switch back to Clay to stop.
   Compact models store color samples and any front texture in `model/surface-v1.plist`.
   Color transfers to nearby vertices after edits. New surfaces can have neutral fill.
   Raw models keep tracked poses in `model/cameras.json`. The optional `model/photo-v1.bin`
   stores a SHA-256 digest of vertex positions followed by sRGB RGBA8 per vertex. Adjusting
   the mesh returns to Clay and a changed vertex digest triggers repainting on demand.
   **Coverage** shows geometry confidence. Color is viewer-only and does not change the STL.

5. **Animate a model.** Open a model and tap **Animate**. It is a game character, not a likeness
   meant to pass as footage, and the STL keeps the original shape.
   - **Perform**: choose an audio file, or **Record a Line** with the microphone. The model says or
     sings it in the **Character** view (the scan relit, with teeth, tongue and moving eyes). For a
     song, *Vocal Track…* lets a vocal-only file drive the mouth while the full mix plays. A
     recorded line is never saved: its scratch file is deleted once analyzed, and it is gone when
     you load something else or close the model. *Idle motion* adds blinks and head sway.
   - **Voice**: type a line and hear it in a cloned voice, using Google's Gemini 3.8 Flash TTS. It
     needs your own Google API key, from a project with billing turned on. To clone a voice, one
     person records 10 to 30 seconds and then Google's consent sentence; Google refuses if the two
     voices differ. Each line becomes a clip you can replay, share or delete. The key stays in the
     Keychain. The recordings and every line you type go to Google. **Not yet tried with a real key**: the tests
     use a stand-in for Google (`FacerTests/VoiceTests.swift`).
   - **Expression**: ten presets, an intensity slider, and control points to drag on the face
     (double-tap one to put it back).
   - **Mouth**: jaw, upper and lower lip, and lip shape sliders.

   Swipe the sheet down to watch full screen; play and pause stay next to Animate. The first use
   fits the face. **This does not work in the Simulator**, where Apple's face landmark detector
   fails. Speed on a phone has not been measured. `mac/README.md` explains how it works and its limits.

   For printing, turn off **Adjust › Match live view**. Set the base and smoothing for this
   scan. For raw scans, to re-align frames on the selected grid, choose
   **••• › Rebuild with Adjustments**. Share exports STL geometry in millimetres.
5. **Send the raw scan to the Mac.** Enable **Keep Raw Scans** before recording for Python reconstruction. In *Scans*, touch and hold a scan › *Export ZIP* for AirDrop; the same menu shows a single depth frame in 3D. On the Mac:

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
| `Facer/ModelView.swift` | model viewer and editor: waits for a live model or rebuilds, clay / color / character / coverage, Adjust sheet (base cut, smoothing presets and sliders, debounced re-mesh), STL share |
| `Facer/AnimateView.swift` | the Animate sheet: performing, recording a line, expressions, mouth sliders, control points |
| `Facer/ScansView.swift` | scan grid with thumbnails: tap to open; touch and hold: share STL, share zip, one depth frame, delete |
| `Fusion/FusionShaders.swift` | Metal kernels (compiled at run time): undistort, edge mask, bilateral, pyramid, normals, TSDF integration, ray casting, ICP sums, closed field |
| `Fusion/FusionSession.swift` | reads a session folder for fusion (intrinsics, distortion remap, gravity) |
| `Fusion/FusionEngine.swift` | per-frame loop as in pipeline.py: prepare, pyramid, predict, coarse-to-fine ICP, integrate |
| `Fusion/MeshExtractor.swift` | mesh.py port: closed field on the GPU, loop-traced marching cubes, largest observed part, smoothing of filled areas, STL/PLY; sculpt (bilateral normal filtering), thin-part opening, clothing finish (`drape_blend`); `MeshSettings`, `FusedVolume` protocol, `StoredVolume` (volume.bin) |
| `Fusion/DetailPass.swift` | refine.py port: head-only re-alignment of every saved frame to the live model, fused into a finer grid cropped to the person; memory gate (coarsens the grid to fit half of the available memory) |
| `Fusion/SegmentAlign.swift` | segments.py port, used by the detail pass: a small model of the head from every ~3 s of the scan, all aligned to each other at once, so the start and end of a scan agree |
| `Fusion/ModelScene.swift` | the viewer's SceneKit scene, shared with facerfuse: shared live clay shading, coverage colours and offscreen snapshots |
| `Character/FaceActor.swift` | what both apps drive: expressions, sliders, control points, playback, recording, idle motion |
| `Character/VoiceCloud.swift` | Google's voice and speech requests (REST, v1beta); the model name is here |
| `Character/VoiceStudio.swift`, `VoicePanel.swift` | cloned voices, their recordings, clips, and the panel both apps show |
| `Character/KeyStore.swift` | the Google API key, in the Keychain |
| `Character/` (the rest) | shared with the Mac viewer: `Portrait` (the scene and its surfaces), face fit and mesh cutting (`Closeup`, `Expressions`, `Features`, `Mouth`), the rig (`Field`, `Handles`, `MouthParts`, `Puppet`), lip sync (`Speech`, `Performer`, `Visemes.bin`), `LineRecorder` |
| `FacerFuse/main.swift` | macOS command-line wrapper around `Fusion/` (see above) |
| `FacerTests/` | orientation table, depth-view rotation, selfie mesh + PLY size, marching cubes watertightness, STL, contour smoothing, every display style + exclusion, neck-cut height, stored volume round trip, presets, smoothing, detail-pass pose lookup and memory gate, segment alignment on a scan with known drift |
| `Config/Base.xcconfig` | bundle id and signing; includes the gitignored `Config/Local.xcconfig` |
| `project.yml` | XcodeGen spec, including the Info.plist keys (camera, microphone, motion, file sharing) |

## Managing scans

Use the sliders button in Scans to change layout, thumbnail style, sorting or the favorites filter.
Select scans to see their total size. Export ZIP writes a single ZIP with one folder per local scan.
Download cloud-only scans before exporting. Keep the app open while it packages or restores large scans.
ZIP support uses ZIPFoundation 0.9.21 via Swift Package Manager.

**Send to iCloud Drive** asks for a private iCloud Drive folder on first use. Each archive contains
the original frames (including photos) and any saved model. The folder bookmark, ZIP checksums,
favorites and cloud-only previews are local to this installation. Keep the original folder selected.
Moving a ZIP or revoking access can leave an entry unavailable until the file or access is restored.
This is a manual archive feature. Changes after upload do not propagate automatically.

**Delete from iPhone** checks iCloud upload status and compares the archive with the current scan
before discarding a backed-up copy. If the provider cannot confirm upload, removal is blocked.
For an edited model, keep the iPhone copy, remove the old iCloud archive and send the scan again.
Tap a cloud-only scan to download and verify its ZIP, then tap again to open it.
**Delete from iCloud Drive** removes the archive across iCloud devices. Last-copy deletions require
confirmation. Storage totals reflect local scan folders. Files may cache iCloud ZIPs separately.
