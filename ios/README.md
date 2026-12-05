# HeadScan iOS capture app (scaffold)

**Status: written on Linux, never compiled.** Expect a handful of small API fixes on the first
build. Everything that is a guess is marked `UNTESTED` or `UNVERIFIED` in the source.

What it does: records synchronized front TrueDepth depth (640×480, unfiltered), colour and
motion data to a session folder that `python/scripts/reconstruct.py` reads. It guides the
operator by voice and haptics, because with the front camera the screen faces the person being
scanned. There is no on-device reconstruction yet.

## Build

```sh
brew install xcodegen          # once
cd ios && xcodegen             # writes HeadScan.xcodeproj from project.yml
open HeadScan.xcodeproj
```

Set your team under Signing & Capabilities (and change the bundle id in `project.yml` if
`com.example.headscan` collides), select the iPhone, Run. iOS 17 or later.

## Use

1. Seat the person. Phone in portrait, screen toward them, at about face height, 30 to 40 cm away.
2. Pick **Walk around** (you circle them) or **Swivel chair** (phone on a tripod, they turn slowly).
3. Tap **Start scan** and follow the voice: one loop at eye level, then the voice asks for a
   second loop with the phone higher, tilted down at the crown. Ticks every 10 degrees (or every
   second in swivel mode). "Closer" / "Back" keeps you in the 25 to 45 cm band; "Slower" if you
   turn faster than about 35 degrees per second.
4. Tap **Stop**. The session lands in Files › On My iPhone › HeadScan › Scans, and on a Mac in
   Finder › (iPhone) › Files › HeadScan. Copy the folder over, then:

```sh
cd python && python3 scripts/reconstruct.py /path/to/Scans/20261205-153000 --out out/first
```

## Files

| File | What it does |
|---|---|
| `HeadScan/CaptureController.swift` | AVCaptureSession on the front TrueDepth camera, depth format choice, synchronized depth+colour, per-frame stats |
| `HeadScan/SessionWriter.swift` | writes `depth/*.u16`, `color/*.jpg`, `session.json` (intrinsics scaled to the depth buffer, Apple distortion tables, IMU per frame) |
| `HeadScan/MotionRecorder.swift` | 100 Hz CoreMotion ring buffer, nearest-sample lookup by timestamp |
| `HeadScan/ScanGuide.swift` | spoken and haptic cues: distance band, pace ticks, speed warning, loop progress |
| `HeadScan/ContentView.swift` | mirrored preview, distance readout, mode picker, start/stop |
| `project.yml` | XcodeGen spec, including the Info.plist keys (camera, motion, file sharing) |
