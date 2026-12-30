# Facer iOS app

Facer records synchronized front TrueDepth depth frames, colour and motion data. The GPU
builds a 3D model during recording. Standard saves the live surface. HD and 4K refine the surface after capture. Unseen areas remain open. Use Adjust to prepare a closed model for printing.

The app was called HeadScan; the bundle id is still `com.dwsorensen.headscan` so scans already on
the phone stay, and the folder format is still `headscan-session`.

## Tracking

Camera settings › Tracking selects the tracker before recording. GPT is the initial
choice. Claude keeps the original depth tracker. Both run on-device. Rebuilding a raw scan
uses the tracker recorded with it. See [Tracking](TRACKING.md) for methods and replay results.

## Scan resolution

Camera settings › Detail, before recording. HD is the initial selection. The last choice is remembered, and the delivered color dimensions are shown beside it.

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

The main screen is the camera: the live depth fills it as a relief, and you sink into it. **Left**:
your heads. **Centre**: start; it shrinks while the head is too near or too far. **Right**: the
look. **Top right**: camera settings. Words appear only when something needs doing ("Come closer").

1. **Looks.** Tap the right-hand button for the next one: **Pins** (a board of spring-loaded pins;
   touch it to press them in), **Layers** (stacked sheets, one per depth step), **Plaster** (a
   smooth cast) and **Map** (contour themes and colour scales). Hold it to pick one, or to choose
   the map's colours. Contour spacing is in camera settings while Map is shown.
2. **Camera settings.** *Ignore beyond* (25–100 cm): anything further away disappears from the
   picture as you slide, and the fusion treats it as empty space. It is saved with each scan
   (`max_depth_m`), and reconstruct.py uses it. Below it: detail, tracking, and keeping raw scans.
3. **A scan.** Seat someone (or put a mannequin head, a ball or a box on a stool). Phone in
   portrait, screen toward them, 30 to 40 cm away. Tap start and walk around them. Make one loop at eye level, then a second loop with the phone higher, tilted down at the
   crown. The pins flatten and the **model being built** rises out of them as clay, seen from
   where the phone is (see-through where it has only been seen once or twice). Each ring of ticks
   around the stop button is one loop. An orange edge means tracking is lost. Return to a previously scanned view. If GPT shows “Hold steady”, pause briefly
   while it checks alignment. Stop to finish. Higher resolutions take longer to process.
4. **The shelf, and one model.** The left-hand button opens the shelf: each head as a bust on a
   plinth, with what is still open. Tap the caption to name someone. The grid button (top right)
   opens all scans: storage, iCloud, export, delete. Names are kept on this phone, not in the scan.

   On a model's page, drag it or the dial to turn it and pinch to zoom. Orange stripes are the
   inside of the head seen through an opening; the dial's orange ticks are the directions that
   are open, and tapping the message turns the head there. **Fill it in** closes the model and
   flattens its base for printing; **Open it again** goes back to the scan. **Print** shares the
   STL (and offers to fill it in first). Blue marks thinly observed areas. Coverage highlights areas with low confidence in orange.
   After capture, Facer processes color and verifies the editable model before removing
   the original frames. **Keep raw scans** in camera settings or Scan Settings
   retains the photos and depth files for future scans. Failed processing keeps the originals.
   For an existing local scan, select it in Scans and tap **Compact**, or open the model
   and choose **••• › Save Model & Delete Raw Scan**. Confirm to remove local source frames.
   Existing ZIP archives stay unchanged.

   For a raw scan, tap ••• on the model's page or on a scan in All scans and choose **Regenerate Model**.
   This replays the original depth frames with the recorded tracker, using
   the recorded depth limit when available. It replaces the previous model and adjustments
   after a successful rebuild. Raw data stays on the phone. A replay can differ slightly
   because saved depths are quantized and live capture may skip frames.

   A model opens in clay, or painted if the last one was left painted. **Paint** needs the saved photos.
   Older scans align their frames once on first use. Cancel to stop.
   Compact models store color samples and any front texture in `model/surface-v1.plist`.
   Color transfers to nearby vertices after edits. New surfaces can have neutral fill.
   Raw models keep tracked poses in `model/cameras.json`. The optional `model/photo-v1.bin`
   stores a SHA-256 digest of vertex positions followed by sRGB RGBA8 per vertex. Adjusting
   the mesh returns to Clay and a changed vertex digest triggers repainting on demand.
   **Coverage** shows geometry confidence. Color is viewer-only and does not change the STL.

5. **Animate a model.** Open a model and tap **Talk**. It is a game character, not a likeness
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

   Swipe the sheet down to watch full screen; play and pause stay next to Talk. The first use
   fits the face. **This does not work in the Simulator**, where Apple's face landmark detector
   fails. Speed on a phone has not been measured. `mac/README.md` explains how it works and its limits.

   For more control than **Fill it in**, use **••• › Adjust**: turn off *Match live view* and set the base and smoothing for this
   scan. For raw scans, to re-align frames on the selected grid, choose
   **••• › Rebuild with Adjustments**. Share exports STL geometry in millimetres.
5. **Send the raw scan to the Mac.** Enable **Keep Raw Scans** before recording for Python reconstruction. In *All scans*, touch and hold a scan › *Export ZIP* for AirDrop; the same menu shows a single depth frame in 3D. On the Mac:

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
| `Facer/ScanGuide.swift` | haptic cues and what to tell the person: distance band with slack, pace ticks, loop progress |
| `Facer/ContentView.swift` | home and scanning screen, tick rings, camera settings sheet; pauses the camera while the shelf or a model is open |
| `Facer/Relief.swift`, `ReliefShaders.swift` | the live picture's Metal renderer: cleans the depth, springs the pins, draws the looks and the growing model. No UIKit; shaders compiled at run time |
| `Facer/ReliefView.swift` | puts it on screen: camera and fusion queues hand frames straight to the GPU, no per-frame SwiftUI; draws only when something changed |
| `Facer/Plinth.swift` | colours, pill buttons, the room behind a plinth, sheet style |
| `Facer/ShelfView.swift` | the shelf, scan names, and the worker that makes and decodes bust pictures |
| `Facer/Bust.swift` | a model as a bust: clay and plinth materials, orange insides, the picture (cached in Caches/Busts-v1), and which directions are still open (`HeadCoverage`) |
| `Facer/Turntable.swift` | the model page's camera moves and the turn dial |
| `Facer/ScanReplay.swift` | Simulator only, debug builds: `-replay SESSION_DIR` plays a saved scan through the camera and scanning screens |
| `Facer/DepthColormap.swift` | palettes of the Map look (colour scales and contour themes); its CPU renderer is the reference for orientation tests |
| `Facer/LiveFusion.swift` | real-time fusion while recording: engine prepared from the live calibration, frames queued to the GPU (skipped past a backlog of 3), ray-cast preview from the current pose, mesh + save on stop |
| `Facer/ModelStore.swift` | `model/` folder (STL, PLY, info, volume, thumbnail), app-wide settings, live/remesh/rebuild builders, pending-model registry |
| `Facer/Selfie3D.swift` | depth frame → triangle mesh, SceneKit turntable viewer, PLY export; also loads a frame from a saved scan |
| `Facer/ModelView.swift` | model page and editor: waits for a live model or rebuilds, fill / open, paint, talk, print, Adjust sheet (debounced re-mesh), STL share |
| `Facer/AnimateView.swift` | the Animate sheet: performing, recording a line, expressions, mouth sliders, control points |
| `Facer/ScansView.swift` | all scans: grid or list, select, storage, iCloud, export, delete |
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
| `FacerTests/` | orientation table, live picture (mapping and every look), head coverage, scan names, depth-view rotation, selfie mesh + PLY size, marching cubes watertightness, STL, contour smoothing, every display style + exclusion, neck-cut height, stored volume round trip, presets, smoothing, detail-pass pose lookup and memory gate, segment alignment on a scan with known drift |
| `Config/Base.xcconfig` | bundle id and signing; includes the gitignored `Config/Local.xcconfig` |
| `project.yml` | XcodeGen spec, including the Info.plist keys (camera, microphone, motion, file sharing) |

## Managing scans

Use the sliders button in All scans to change layout, thumbnail style, sorting or the favorites filter.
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
