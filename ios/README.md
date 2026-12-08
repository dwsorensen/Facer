# HeadScan iOS capture app

**Status (Dec 7 2026):** compiles with Xcode 27 / iOS 26 SDK, 5 unit tests pass in the Simulator,
and the screens were checked in the Simulator with a synthetic scan. **Not yet run on a phone**,
so nothing that needs the TrueDepth camera or the motion sensors has been exercised.

What it does: records synchronized front TrueDepth depth (640×480, unfiltered), colour and
motion data to a session folder that `python/scripts/reconstruct.py` reads. It guides the
operator by voice and haptics, because with the front camera the screen faces the person being
scanned. There is no on-device reconstruction yet; the 3D views show single frames.

## Build and install

```sh
brew install xcodegen          # once
cd ios && xcodegen             # writes HeadScan.xcodeproj from project.yml
open HeadScan.xcodeproj
```

Signing: put your team and a bundle id in `Config/Local.xcconfig` (gitignored; see
`Config/Base.xcconfig`). Plug in the iPhone (Developer Mode on: Settings › Privacy & Security),
pick it as the run destination, press Run. iOS 17 or later. With a free Personal Team the app
stops launching after 7 days; press Run again to renew.

Tests: `xcodebuild test -project HeadScan.xcodeproj -scheme HeadScan -destination 'platform=iOS Simulator,name=iPhone 17 Pro'`.

## Things to try

1. **Depth view.** The cube icon at the top right swaps the camera picture for live depth:
   red/yellow is near, blue is far, black is no data. Try hair, glasses, a black sweater, a
   window behind you. Black patches are where the pipeline gets nothing.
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
4. **Look at it, send it.** *Scans* lists every scan. The rotate icon shows its middle frame in 3D;
   the share icon zips it for AirDrop. On the Mac:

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
| `HeadScan/CaptureController.swift` | AVCaptureSession on the front TrueDepth camera, depth format choice, synchronized depth + colour, clock conversion, display orientation via `AVCaptureDevice.RotationCoordinator` |
| `HeadScan/SessionWriter.swift` | writes `depth/*.u16`, `color/*.jpg`, `session.json` (intrinsics scaled to the depth buffer, Apple distortion tables, IMU per frame, `camera_from_device` derived from the rotation coordinator) |
| `HeadScan/MotionRecorder.swift` | 100 Hz CoreMotion ring buffer, nearest-sample lookup, yaw from gyro · gravity |
| `HeadScan/ScanGuide.swift` | spoken and haptic cues: distance band, pace ticks, speed warning, loop progress |
| `HeadScan/ContentView.swift` | mirrored preview / depth view, distance, progress ring, start/stop, summary card |
| `HeadScan/DepthColormap.swift` | false-colour depth image, rotated and mirrored like the preview |
| `HeadScan/Selfie3D.swift` | depth frame → triangle mesh, SceneKit turntable viewer, PLY export; also loads a frame from a saved scan |
| `HeadScan/ScansView.swift` | scan list, zip + share sheet (AirDrop), delete |
| `HeadScanTests/` | orientation table, depth-view rotation, selfie mesh + PLY size |
| `Config/Base.xcconfig` | bundle id and signing; includes the gitignored `Config/Local.xcconfig` |
| `project.yml` | XcodeGen spec, including the Info.plist keys (camera, motion, file sharing) |
