# Handoff: Facer (formerly HeadScan) prototype

## Update, Dec 30 2026: new UI ("Plinth")

Daniel picked this from three concepts. The home screen is the live depth feed itself, drawn as a
relief; finished heads stand on a shelf as busts. ios/README.md has the file table.

* **Home** (ContentView, ReliefView, Relief, ReliefShaders): four looks (pins, layers, plaster,
  map), switched with the button at bottom right. While scanning it shows the model in clay with a ring
  of ticks that fills as the orbit is covered. No text unless something needs fixing.
* **Shelf** (ShelfView, Bust): busts are rendered once, off the main thread, to Caches/Busts-v1.
  Names live in UserDefaults ("scanNames"), so on this phone only and not in the session folder.
* **Model page** (ModelView, Turntable): a dial turns the head, orange marks where nothing was
  scanned; Fill it in / Open it again switches the closed print surface on and off. Models open in clay
  unless the last one was left painted.
* **Speed**: the camera no longer publishes to SwiftUI per frame; the relief draws only when a
  frame arrives or pins are moving (60 fps pins, 30 fps while scanning, 2 frames in flight, 2x
  scale at most). GPU time per frame on the M1 Pro at 786 x 1704, median of a shared, busy
  machine: 3.4 to 7.9 ms depending on the look. **Not measured on the phone.**
* **Testing without a phone**: Debug builds in the Simulator take `-replay SESSION_DIR` and play
  a recorded session as the camera (ScanReplay.swift).
* **Not done**: "Scan the gap" (adding frames to a finished head) needs fusion to resume a volume.

## Update, Dec 30 2026: segments of a scan aligned to each other

* **Why.** On real scans random noise averages out (models from alternating seconds agree to
  0.2-0.5 mm), but the first and second half of a scan disagree by 0.6-2.4 mm, and the detail pass
  did not change that: single frames follow whatever model they are aligned to, drift included.
  The synthetic benchmark has no such error, so it cannot show it.
* **What.** `ios/Fusion/SegmentAlign.swift` = `python/headscan/segments.py`, run inside the detail
  pass after its first re-alignment. Every ~3 s of frames becomes a small model of the head (30 cm
  cube, 2 mm), all are aligned to each other at once (one rigid correction each, Cauchy-weighted
  point-to-surface), and the corrections are interpolated in time onto the frames. Corrections over
  20 mm or 10 degrees count as a failed solve: poses stay as tracked. No setting in the app: it runs
  wherever the detail pass does (HD and 4K scans, Rebuild with Adjustments), **not** for Standard
  scans, which keep the live surface.
* **Measured** (Mac, GPT tracker, 1 mm grid, `facerfuse --hold-out`, then `consistency.py`: first
  vs second half, robust standard deviation in mm, only on frames the pass never used). The first
  five scans were used to develop it, the other eight not:

  | scan | head, before -> after | skin, before -> after |
  |---|---|---|
  | 20261208-080502 | 0.59 -> 0.56 | 0.46 -> 0.44 |
  | 20261212-174256 | 1.05 -> 1.00 | 0.82 -> 0.76 |
  | 20261212-183118 | 1.87 -> 1.68 | 1.40 -> 1.08 |
  | 20261212-184251 | 2.38 -> 1.97 | 2.11 -> 1.62 |
  | 20261212-221320 | 2.00 -> 1.69 | 1.34 -> 0.99 |
  | 20261212-183629 | 2.74 -> 1.82 | 2.56 -> 1.05 |
  | 20261212-201603 | 1.30 -> 1.13 | 1.00 -> 0.81 |
  | 20261212-173749 | 1.29 -> 1.16 | 0.90 -> 0.82 |
  | 20261207-220024 | 0.94 -> 0.91 | 0.69 -> 0.66 |
  | 20261212-173326 | 1.62 -> 1.59 | 1.55 -> 1.51 |
  | 20261207-212542 | 1.62 -> 1.62 | 1.18 -> 1.16 |
  | 20261212-173549 | 2.84 -> 2.81 | 3.19 -> 3.22 |
  | 20261212-173938 | halves barely overlap | no skin in common |

  This is consistency, not accuracy. "Skin" means smooth surface: on 173549 and 173326 (lying on a
  cushion in a thick jacket) it includes fabric that moves apart from the head, which a rigid
  correction cannot fix. 95th percentiles change little (hair, edges). The rendered difference on
  183629 is subtle. synth_baseline: moved 0.1 mm, skin RMS 0.126 -> 0.120 mm. Metal vs Python on
  221320 (corrections up to 7.7 mm): median 0.005, max 0.014 mm. Adds about 1-3 s on the Mac and
  27 MB + 3.4 MB per segment. **Unmeasured on the phone.**
* **Tried, not worth it on this evidence**: a pose graph from photo matches (~10% better photo
  alignment, depth agreement slightly worse); subtracting a fixed depth-error pattern learnt from
  other scans (~1%).
* **Still open**: old sessions have no `tracking_mode` and rebuild with the Claude tracker, which
  loses more frames than GPT (188 of 451 on 201603 against 0); focus is not locked while recording
  and only the first frame's calibration is saved (focal length differs 1% between scans); hair
  could get less weight than skin.

## Update, Dec 9 2026: no spoken cues; finished model = live view

* **Audio cues removed** (ScanGuide.swift): no speech, no audio session (music is no longer
  ducked while scanning). Haptics stay: a tick every 10°, a warning buzz when depth is lost, a
  success buzz per loop.
* **"Match live view"** (MeshSettings.preview, on for new scans; Adjust › Match live view).
  Daniel: the live preview looks great, the finished model terrible. The finished model is now
  marching cubes on the raw live 1.5 mm field in every cell whose 8 corners were observed
  (weight > 0), shaded with the field gradient like the preview: no prior fill, base cut,
  smoothing or detail pass. On 080502 (`facerfuse --live-skip 2 --live-view --views`): 294 583
  triangles, mesh 0.6 s (statue finish: 3.2 s), the face and shoulders as in the preview, open
  where nothing was seen (the back of the head), so **not printable as is**. The phone's model of
  080502 (detail pass, 1.108 mm, 34% of the surface filled) had a helmet-like fill at the back
  and torn shoulders. Settings saved before `preview` existed start new scans with it on
  (`upgrading(_, defaults: .livePreview)`); stored models decode with it off, as built; picking a
  preset turns it off. Old models: Rebuild from All Frames to get the live-view mesh (re-meshing
  their stored volume uses the detail-pass volume if they had one). No Python twin (mesh.py).
* Next, for printing: close the live-view surface without inventing shape (e.g. only a flat
  base and a minimal cap over unseen areas), then bring back the finish step by step.

## Update, Dec 8 2026 morning: gyro check (first phone scan with the detail pass)

Daniel's scan 20261208-080502 (front and sides, then the phone over the head to see the crown):
the live model looked fine, the detail-pass model came out with holes through the jaw, neck and
side of the head. On the phone the memory gate chose a 1.108 mm grid.

* **Cause**: false locks at the end of the scan. With the phone above the head, the crown is a
  near-spherical cap; ICP can turn the frame about the head centre without hurting the fit. The
  live pass on the phone skips frames (GPU behind), and with every 2nd frame (`facerfuse
  --live-skip 2` reproduces the phone's volume: same 41 cm deep crop box, same wedge) its last 13
  frames ended up 115° off the gyro while still "tracked"; the detail pass re-aligned and fused
  them (head-only fit 2.1–2.8 mm, under its 2.5 × median cut of 2.9 mm). Seen from the wrong
  place, they marked a wedge through the neck and head as free space. Even with every frame the
  live track slid 20–35° off the gyro over the last 20 frames, and the detail pass turned
  frames 290–330 by up to 19°.
* **Fix: GyroGate** (FusionEngine.swift, pipeline.py). Tracking measures the camera relative to
  the person, the gyro relative to the room, so A = R_tracked · R_gyroᵀ is constant while the
  person sits still. A frame passes if its A is within 3° + 10°/s × (time since the last frame
  that passed) of that frame's A: slow drift always passes (on 080502 A drifts by up to 11°
  over the orbit), a sudden false lock stays out for seconds. Used in the live tracker (a
  failing frame counts as lost) and on every detail-pass round's re-aligned poses (a failing
  frame is not fused). Rejections: 212542 1/223 frames, 220024 31/703 (all in its last 10 s,
  again the phone over the head), 080502 15/345 (the last 20 frames).
* **Result**, tunnels through the mesh (genus = (2 − Euler characteristic)/2, the "not
  watertight" Daniel saw; there were never open edges), split at 22 cm below the crown:

  | 080502, detail 1.108 mm | head | body |
  |---|---|---|
  | phone's model (his saved settings) | 191 | 161 |
  | Mac, live every 2nd frame, before | 169 | 119 |
  | same, with GyroGate | 13 | 148 |
  | same, with GyroGate and default finish | 0 | 1 |
  | live 1.5 mm model, default finish | 0 | 0 |

  212542: 3 → 2 (head), 0 → 0 (body), renders unchanged. 220024: 15 → 6, 11 → 8; the hood
  sponge has fewer holes. Synthetic baseline unchanged (drift 1.668 mm, skin RMS 0.116 mm).
  Python's refine on 080502 at 1.108 mm: 305/345 frames fused (Metal 306), genus 0 / 1.
* **Saved editor settings**: the phone's model was built with sculpt, thin bits and clothing
  off, because Daniel's editor settings were saved before those existed and decoded as off.
  The settings new scans start with (AppSettings.mesh) now take today's defaults for knobs they
  never had (MeshSettings.upgrading); a stored model's own settings still decode with them off.
  The remaining body tunnels in the table (148) are what thin bits and clothing remove.
* facerfuse: `--no-gyro` (live pass without the check); with `--detail` it also writes
  detail.json (per-frame re-aligned poses, starting poses, fit, fused).
* Still open: a better pose for those end-of-scan frames (the gyro rotation as the ICP's
  prediction while lost, `use_imu` in pipeline.py, would let them re-lock instead of being
  dropped); phone timing of the detail pass (080502: 53.6 s for the whole scan on the phone,
  1.108 mm grid).

## Update, Dec 8 2026 early morning: statue finish, detail pass, tracking gate

Overnight goal: a clean, natural, printable "statue" from Daniel's two real scans
(20261207-212542: t-shirt, full orbit; 20261207-220024: hood, about half the head seen).

* **Tracking gate** (FusionEngine / pipeline.py). 220024 had a doubled face: from frame 645 ICP
  locked onto wrong surfaces, jumping up to 14 cm per frame. A pose is now rejected if the head
  centre moves > 4 cm or the camera turns > 15° from the prediction (× frames since the last
  good pose, capped at 4); a rejected frame holds the last pose; frames with ICP RMS > 3 mm keep
  their pose but are not fused. At reduced frame rates (live model skipping frames) the cap
  matters: before it, 74 of 77 frames were lost after one rejection on 220024 at every 2nd frame.
  facerfuse --live-skip 1/2/3, frames lost: 212542 8/4/4, 220024 10/14/2.
* **Detail pass** (DetailPass.swift = refine.py). After a scan the live 1.5 mm model opens at
  once; then every saved frame is re-aligned to it using only points within 15 cm of the head
  centre (shoulders and hood move relative to the head), frames with RMS > 2.5 × median are
  dropped, and the rest are fused into a 0.75 mm grid cropped to the person (neck cut + 4 cm
  below the crown); twice. Median head fit: 212542 1.51 mm (Python 1.51), 220024 1.25 mm with
  700/713 frames fused; 43 s on the Mac for 220024 (67 s for the whole scan: live fusion, detail
  pass, mesh). Setting: Adjust › Advanced › Detail grid (0.5–1.5 mm, default 0.75).
  Memory gate: peak ≈ 20 B per fine voxel + 64 MB must fit in half of
  os_proc_available_memory, else the grid coarsens (a 1200 MB budget gives 0.96 mm on 220024;
  0.75 mm unrestricted needs ~2.5 GB on 220024). **Unmeasured on the phone.**
* **Unseen space**: the person-shaped prior is relaxed on 1.5 mm cells and up-sampled, then 32
  full-resolution steps (the fine relax took 23 s at 0.75 mm; now the whole GPU field step,
  relax + thin bits + clothing, takes 2.9 s on the Mac; p99 difference 0.13 mm on the surface).
* **Statue finish** (MeshSettings; mesh.extract has the same options):
  - *Sculpt* (default 20): bilateral normal filtering (Zheng et al. 2011) + vertex fit, then 5
    Taubin passes (without them, smooth skin showed terraces). Removes speckle, keeps creases.
  - *Thin bits* (2.25 mm): flat-ball opening of the field, used only within 2 voxels of voxels
    where it moved the field across the surface by more than half a voxel, so smooth surfaces
    don't move. Flat morphology on a grid leaves a remnant of a strand just thicker than the
    ball as a plateau over a voxelised ball: faceted 3–4 mm "tablets" on 212542's hair that
    sculpt sharpened. The opened field is now blurred (σ = 0.33 × radius) before it is used:
    tablets become soft lozenges. Synthetic face RMS (thin / thin + sculpt) 0.100 / 0.104 →
    0.102 / 0.108 mm (threshold alone: 0.096 / 0.101; σ = 0.5 removes the tablets fully but
    narrows the lip line: 0.119 / 0.116). A closing (fills cracks) is off: on the synthetic
    head it filled the brow/nose notch (face RMS 0.25 → 0.57 mm).
  - *Clothing* (new, default 4 mm; mesh.drape): below the chin only (smoothstep from 22 to 26 cm
    below the crown) an opening at 4 mm (two 2 mm balls each way) and a 3 mm Gaussian blur of the
    field, then the cut again so the base stays flat. On 212542 it turns the ragged t-shirt edge
    and rough neck into a clean bust; changes 7% of the surface by > 0.5 mm, the face not at all.
    Metal vs Python on the same volume: median 0.015 mm, p99 0.4 mm. +1 s on the Mac. It also
    trims the ragged outer 1–2 cm of the shoulders where the scan stops (bust 362 → 340 mm wide
    on 220024), and on 220024 it opens one dark pit in the chest where it thinned a hood shell
    (closing at 4 mm afterwards barely shrinks it, so it is not used).
  - Synthetic head, 0.75 mm, true poses, face RMS: raw 0.084, sculpt 0.084, thin 0.104 mm.
  - Meshing at 0.75 mm with everything on: 8.7–9.0 s on the Mac GPU.
* Presets now: Crisp (all off), Natural (sculpt 8, clothing 2.5), **Smooth (default: sculpt 20,
  clothing 4)**, Soft. Settings saved before these existed load with them off.

**Open problems** (seen on the real scans):
1. *Hood sponge on 220024*: behind the ear, 10–22 cm below the crown, partly seen hood fabric
   becomes struts with holes. Cause: every surface seen from one side carries a solid band one
   truncation distance deep behind it (the fine volume keeps the coarse truncation, ~6 mm),
   thicker than what *Thin bits* removes, and the unseen space behind is only partly filled.
   Closing at 4 mm does not fill it (holes > 8 mm); the region is above the chin, so *Clothing*
   doesn't reach it; deleting sheets outside the prior's envelope would also delete ears.
   Tried a smaller truncation in the fine volume (`facerfuse --detail-trunc 4` / `3`): the face
   breaks up first (at 3 mm the nose is gone, at 4 mm boxy debris and a hole by the eye) while
   the sponge stays, so 6 mm stays. Left: a test for one-sided sheets (observed free space on one
   side, never-seen space on the other). Scanning with the hood down avoids it.
2. Lumpy crown on 220024 (hood fabric). A proper fix for the tablets would re-distance the field
   before the opening (then erosion is an exact offset), instead of blurring.
3. Phone: detail-pass time and memory, half-precision volume storage if memory is tight.

## Update, Dec 7 2026 night: live fusion, model editor, display themes

* **Live fusion.** While recording, each saved frame also goes to the GPU fusion
  (`Facer/LiveFusion.swift`); the main frame shows the model so far, ray-cast from the phone's
  pose (clay, blue where seen only once or twice; amber edge = tracking lost). On stop the
  volume is meshed and saved and the model opens. If the GPU falls 3 frames behind, frames are
  skipped for the live model only; *Rebuild from All Frames* uses every saved frame. **Not yet
  run on the phone**: frame rate, heat and memory (~280 MB volume + ~420 MB while meshing) are
  unmeasured.
* **Taller and wider volume** (480 × 510 × 480 mm, 320 × 340 × 320 voxels) so shoulders fit.
  `facerfuse --python` keeps Python's 384 mm cube and 25 cm cut for comparisons: still skin RMS
  0.108 mm, max drift 1.59 mm on synth_baseline.
* **Model editor** (*Adjust*): base cut 15–44 cm below the crown (default 28, was 25 and fixed)
  and smoothing (presets Crisp/Natural/Smooth/Soft, or radius, strength, Taubin polish, filled
  areas). It re-meshes `model/volume.bin` (8-bit, LZ4, 12–15 MB; 0.2 s to save and load on the
  Mac) and saves; the last settings become the default for new scans.
* **Exclude beyond** (••• on the main screen, 25–100 cm): applies to the depth view, live fusion
  and rebuilds; saved as `max_depth_m`, which reconstruct.py now uses as `--z-max`.
* **Display themes**: Night, Topo, Heat, Arctic, Ember, Miami, Paper besides the four colour
  scales, with rendered swatches.
* **Viewer lighting**: procedural studio environment light, soft key with soft shadows, rim
  light and screen-space ambient occlusion (`Fusion/ModelScene.swift`, shared with
  `facerfuse --views`, which renders front, ¾, both profiles, back and top: all read clearly on
  synth_baseline).
* **Scan modes removed**: the app is walk-around only (the swivel mode's timed progress is gone).
* UI: camera-style main screen with the latest model's thumbnail, a thumbnail grid for Scans,
  a full-screen viewer with a glass toolbar.

Next: run a scan on the phone and check the live view keeps up (Xcode's GPU report, or count
skipped frames in the console: "live fusion skipped N frames"); then head-only tracking.

## Update, Dec 7 2026 evening: on-device fusion, renamed to Facer

* **The app runs on the phone** (iPhone 15 Pro) and made a first real scan (20261207-204403, a
  self-held swivel). check_gravity.py confirmed `camera_from_device`; capture and IMU clocks agree
  to ±5 ms. The Python reconstruction of it shows a good face; the back of the head is 45%
  filled in because it was never seen, and head-vs-shoulder motion gives 2–3 mm ICP residuals.
* **On-device fusion** (`ios/Fusion/`): the whole pipeline in Metal plus the mesher, run after a
  scan from the saved frames. It reproduces the Python benchmark (skin RMS 0.108 vs 0.109 mm) and
  is ~20× faster on the Mac's GPU; numbers and the `facerfuse` checker are in ios/README.md.
  The app: *Build 3D model* after a scan or from Scans, progress, clay/coverage viewer, STL share.
* **Renamed to Facer** (display name, Xcode project, targets, folders). Bundle id and session
  format name unchanged.
* **Depth view colour maps** (turbo, viridis, magma, grey, contour lines) with a legend; the
  Scans list and main screen were tidied; the 3D selfie's colours now decode sRGB (they were
  washed out).

Next: build a model on the phone and note the time (info.json in the scan's `model/` folder);
head-only tracking (ignore points far from the head so the shoulders don't pull ICP); then live
fusion during capture (the engine already takes one frame at a time).

## Update, Dec 7 2026 (Mac session, Xcode 27.2, no phone connected)

## Update, Dec 7 2026 (Mac session, Xcode 27.2, no phone connected)

* **The app compiles and runs in the Simulator.** One compile error fixed (quaternion fields).
  5 Swift unit tests pass. Screens checked in the Simulator with a synthetic scan copied into the
  app. Still **never run on a phone**: nothing involving TrueDepth or the motion sensors has
  executed.
* **New in the app:** live depth view (false colour, same orientation as the preview), a
  "3D selfie" (one depth frame as a coloured mesh you can turn, with grey-clay mode and PLY
  export), a Scans screen (view a scan's middle frame in 3D, zip and AirDrop it, delete), a
  progress ring and a post-scan summary card.
* **Capture fixes:** asks for camera permission before configuring; converts capture
  timestamps from the session's synchronization clock to the host clock (CoreMotion's clock);
  orbit progress now integrates gyro rate projected on gravity instead of a heading from the
  attitude quaternion (whose convention was unverified); `camera_from_device` is now derived
  from `AVCaptureDevice.RotationCoordinator` when the phone is upright at the start of a
  recording, which settles the up/down ambiguity check_gravity.py cannot (see FORMAT.md).
* **Mac side:** `reconstruct.py` and `check_gravity.py` take the AirDropped `.zip` directly.
  Python 3.12 venv in `python/.venv` (open3d has no 3.14 wheels). The baseline benchmark
  reproduces on an M-series Mac: skin RMS 0.109 mm, drift 1.54 mm, **0.089 s/frame** (2.6×
  faster than the Linux box).
* **Signing:** `ios/Config/Local.xcconfig` (gitignored) holds the team and bundle id; a signed
  device build succeeded with the free Personal Team. See ios/README.md, "What to check on the
  first run".

The next steps below still apply from step 2 on.

Written Dec 5 2026 in a Linux cloud session (no Mac, no phone). This is the state of the work
and what to do next, for Daniel and for Claude Code on the Mac.

## Summary

* **The reconstruction pipeline works on synthetic data.** A simulated TrueDepth scan of a known
  head (two loops, 380 noisy frames with holes and dark-hair dropouts) comes back as a closed,
  printable mesh with **0.11 mm RMS error on observed skin** and pose drift **under 2 mm**, with
  no loop closure and no motion sensor help. Runtime is about 0.2 s per frame on 4 CPU cores (numba).
* **The real limit will be calibration, not fusion.** A 0.5% depth scale error, which the
  pipeline cannot see, raises the skin error tenfold to 1.1 mm. The first job with real data is
  measuring that.
* **The iPhone app is a scaffold that has never been compiled.** It records unfiltered
  640×480 depth, colour and motion data in the format the pipeline reads, with spoken and haptic
  guidance because the screen faces the person being scanned.

## Decisions (and why)

| Decision | Why |
|---|---|
| Front TrueDepth, not rear LiDAR | TrueDepth projects a dense dot pattern and gives 640×480 depth at 20 to 50 cm. The rear LiDAR's depth map is 256×192 and heavily smoothed: fine for rooms, too coarse for noses and ears. Cost: the screen faces the subject, so the operator scans blind (hence audio/haptic cues). |
| Depth filtering off | Apple's filter fills holes by interpolation and smooths over time, which smears edges when the camera moves and hides which pixels had no data. Fusion averages ~100 observations per surface point anyway. |
| Save raw frames, reconstruct offline (for now) | Lets us iterate on the algorithm in Python with real data before committing to a Metal implementation. |
| uint16 depth in 0.1 mm steps | Simple to write from Swift, finer than float16 (0.24 mm steps at 25 to 50 cm). |
| Buffers in native sensor orientation | Nothing gets rotated, so nothing gets rotated wrong. The portrait grip is just a 90° camera roll in the poses. |
| KinectFusion-style pipeline | Frame-to-model tracking (each frame aligned to a ray-cast of everything fused so far) limits drift without a separate loop-closure stage; every heavy step is a per-voxel or per-pixel kernel that ports directly to Metal. |
| Closed mesh: observed data + a person-shaped prior (python/headscan/prior.py, closing.py) | Observed surfaces stay as measured; space proved empty (weight ≥ 2, i.e. ≥ 4 frames: one mis-tracked frame once carved through a head) stays empty. Unobserved space starts from a radial map of the person, r(height, angle) around the head axis (axis from a circle fit to the cranium): observed angles take the outer observed radius, unseen ones a fitted skull ellipsoid + neck cylinder (adult proportions as soft priors) plus the data's departure from it carried ~3 cm in from the nearest data. Then screened diffusion (reach 6 mm) with observed voxels fixed, so small holes continue the surrounding surface and an unseen back closes as a skull. Fallback if no map can be built: solid where ≥ 60% of 26 rays hit observed surface (closing.py). Measured, scripts/hole_bench.py (synthetic, erased patches): cheek 1.73 → 0.79 mm RMS, under the nose 2.72 → 0.93, side of head 6.49 → 1.63, 10 cm on the back 21 → 8.2; demo.py hole-filled RMS 2.27 → 1.20 mm. Metal vs Python on the same real volume: median 0.03 mm, p99 0.9 mm. |

## How the pipeline works

Per frame (`python/headscan/pipeline.py`):

1. **Clean** the depth: keep 15 to 80 cm, drop pixels next to depth jumps (mixed foreground/
   background pixels at silhouettes are the main source of fins and skirts). Returns beyond 80 cm
   are kept as "free space" so the background still carves empty space.
2. **Pyramid** for tracking: edge-preserving smoothing, then 320×240, 160×120, 80×60 vertex and
   normal maps.
3. **Predict** the pose with constant velocity (optionally the gyro's rotation).
4. **Track**: ray-cast the fused volume from the previous pose at each pyramid level, pair each
   new pixel with the model pixel it projects onto, minimise point-to-plane distance
   (4, 5, 8 Gauss-Newton iterations coarse to fine, Huber-weighted, rotations about the head
   centre).
5. **Fuse** the frame into a 256³ volume of 1.5 mm voxels (38.4 cm cube) storing a truncated
   signed distance (±6 mm) and a weight.

Then `mesh.py` builds the closed field, runs marching cubes, keeps the piece with the most
observed surface, smooths only the hole-filled parts, and exports STL in millimetres with z up
and the base on z = 0.

## Synthetic benchmark

`python3 scripts/demo.py --all`. Ground truth is a procedural head (signed distance field with
nose, eye sockets, lips, ears with a concave bowl, chin over the neck, and a hair region).
The simulated sensor (`synth/sensor.py`, **assumed numbers, not measured**): depth noise
σ = 6×10⁻³ m⁻¹ · z² (≈1 mm at 40 cm), worse at grazing angles, 80% spatially correlated; 1 px
lateral blur; no data within 2 px of silhouettes, at grazing angles and in 1.5% random specks;
hair loses 55% of pixels in blotches with 2.5× noise. The phone is held in portrait and wobbles
±2 cm in radius, ±1.5 cm in aim and ±5° in roll. Errors are distances from 100k–200k surface
samples to the true surface, excluding the flat base.

| variant | what changes | drift max (mm / deg) | skin RMS (mm) | skin 95th pct (mm) | hair RMS (mm) | hole-filled area | hole-fill RMS (mm) | watertight | s/frame |
|---|---|---|---|---|---|---|---|---|---|
| baseline | assumed TrueDepth noise, 2 deg per frame, two loops, geometry-only tracking | 1.67 / 0.26 | 0.11 | 0.20 | 0.16 | 2.9% | 2.27 | yes | 0.228 |
| noisy | twice the depth noise, blurrier, 5% random dropouts | 4.97 / 0.87 | 0.25 | 0.47 | 0.73 | 2.8% | 2.31 | yes | 0.227 |
| fast | 5 deg between frames (moving 2.5x faster, or dropping frames) | 2.17 / 0.33 | 0.12 | 0.24 | 0.25 | 3.2% | 2.25 | yes | 0.222 |
| dark_hair | almost no returns from hair | 2.68 / 0.53 | 0.10 | 0.18 | 0.47 | 35.6% | 0.78 | yes | 0.213 |
| scale_error | sensor reads depth 0.5% long (calibration error) | 4.43 / 0.27 | 1.09 | 2.18 | 1.37 | 2.9% | 2.65 | yes | 0.237 |
| imu | baseline plus the gyro as a rotation prior | 1.56 / 0.24 | 0.11 | 0.19 | 0.16 | 2.8% | 2.34 | yes | 0.229 |

What the variants show:

* **Fusion beats the sensor by ~10×.** Single-frame noise is ~1 mm; fused skin error is ~0.1 mm,
  because each surface point is seen ~100 times. On real data this floor will be set by
  systematic errors instead (calibration, lens model, skin translucency at 940 nm, the person
  moving).
* **Depth calibration dominates.** 0.5% scale error → 1.1 mm RMS: the head is measured inconsistently
  from different directions, so the fused surface is rough and ~0.5% too big. Fix with a
  calibration scan (next steps).
* **The back of the head is where tracking is weakest.** A near-ellipsoid with no features leaves
  rotation about the head's own axis almost unconstrained (fig2, right panel: the ratio of the
  weakest to the strongest constraint drops ~5× around frames 90 and 290). Pose error peaks
  there (5 mm in the noisy case) and recovers when the face comes back into view, because each
  frame is aligned to the whole fused model. On real data, with hair, this is the most likely
  failure point.
* **The gyro prior changes nothing on synthetic data** because the geometry already pins the
  pose. It is implemented (`--use-imu`) for real scans where it may matter at the back of the head.
* **Dark hair is survivable.** With 97% hair dropout, 36% of the surface is hole-filled, and
  the fill is still within 0.8 mm RMS of the true scalp, because rays passing close to the head
  prove where it isn't. Real voluminous hair is a different problem (see risks).
* **Concavities stay filled.** The 2.3 mm RMS hole-fill error in every variant comes from
  places no ray reaches: inside the ear bowl, the mouth slit, under the chin.

Figures for each variant are in `python/out/<variant>/`: depth frames, tracking, renders
(truth vs reconstruction), error map on the surface, error histograms with cross-sections.

## Status of the iOS app

All in `ios/HeadScan/`, **never compiled**. What it should do:

* `AVCaptureSession` on the front TrueDepth camera, preset 640×480, highest-resolution depth
  format, filtering off, depth + colour through `AVCaptureDataOutputSynchronizer`.
* Every 2nd frame (15 per second) saved as `depth/NNNNNN.u16` + `color/NNNNNN.jpg`, with
  `session.json` holding intrinsics scaled to the depth buffer, Apple's distortion lookup tables,
  and per-frame gravity, attitude and rotation rate from CoreMotion at 100 Hz.
* Walk-around scanning, progress from the phone's heading (a swivel-chair mode with timed
  progress existed until Dec 7 night and was removed).
* Cues: "Closer"/"Back" outside 25 to 45 cm; a buzz when the head is lost; a haptic tick every
  10°; "Slower" above 35°/s; spoken quarter marks; instructions for the second,
  higher loop; "All done".
* Files reach the Mac through Finder file sharing (`UIFileSharingEnabled`).

What could move on-device later, in this order: depth cleaning and pyramids (Metal, trivial);
volume integration (Metal, one thread per voxel column; 256³ × 2 floats = 134 MB, or 67 MB in
half precision); ray casting (one thread per pixel); ICP pairing and the 6×6 sum (Metal reduction,
solve on the CPU); marching cubes (Metal or CPU, ~2 s). Running fusion live would allow a shaded
preview of the scan so far and coverage feedback ("missed the left ear") instead of timed cues.
At about 0.2 s per frame on 4 CPU cores, a phone GPU should manage 15 frames per second.

## Known risks

1. **Depth scale and lens calibration.** Dominates accuracy (see the benchmark). Apple's
   intrinsics and distortion tables are factory values; the depth scale has never been checked.
2. **The person moves.** Blinks, expressions, swallowing, breathing, and in swivel mode the
   neck turning relative to the shoulders. Frame-to-model tracking will either reject or smear
   these. Keep scans short (2 loops, ~40 s) and ask for a neutral, closed-mouth expression.
3. **Hair.** Dark hair returns little at 940 nm, and voluminous hair is not the head shape
   anyone wants printed. A swim cap or light dry shampoo is the practical fix.
4. **Weak tracking at the back of the head** (benchmark above). Mitigations in next steps.
5. **Operator ergonomics.** Holding constant distance while walking a circle with the screen
   facing away is hard. The swivel mode on a tripod is probably easier and also gives a steady
   distance; the cost is neck rotation.
6. **Plumbing that is guessed, not verified:** `camera_from_device` (IMU axes → camera axes),
   IMU vs capture timestamps, distortion-table direction and scaling, intrinsics scaling from
   the reference dimensions.
7. **Skin translucency.** Near-infrared light scatters under the skin, which can bias structured
   light depth slightly deep. Unmodelled; will show up as a small systematic offset.
8. **Storage and heat.** ~360 MB per 40 s scan; continuous TrueDepth plus file writing may
   throttle on long sessions.

## Next steps (in priority order)

1. ~~Build the app and fix compile errors.~~ Done Dec 7; run it on the phone and work through
   ios/README.md "What to check on the first run".
2. **First captures of something rigid** (a mannequin head, a football, a box) to validate the
   plumbing before scanning a person: `python3 scripts/reconstruct.py <session> --out out/x`,
   look at `preview.png`, then `scripts/check_gravity.py` to confirm or correct
   `camera_from_device`. Log IMU and capture timestamps side by side for a few frames.
3. **Calibrate depth.** Scan an object of known size (a precision sphere, a gauge block, a box
   measured with calipers). Fit a depth scale factor (and if needed a radial term) and add it as
   a per-device correction in `pipeline.prepare_depth`. Also check the distortion handling:
   straight edges should stay straight.
4. **Measure the real noise** and update `SensorModel`: hold the phone still at 25, 35, 45 cm from
   a matte wall, take the per-pixel standard deviation over time and the spatial correlation.
   Re-run the benchmark with measured numbers.
5. **Scan a person**, compare a few caliper measurements (head breadth, length, ear to ear over the
   crown with a tape) against the mesh.
6. **Tracking robustness:** add a colour term (hair and skin texture constrain the back-of-head
   rotation), keep shoulders in view, try ARKit face tracking as a pose prior while the face is
   visible, add relocalisation after tracking loss, and loop closure if real drift needs it.
7. **On-device fusion in Metal**: done, and live during capture (Dec 7). Next: coverage
   feedback from the live volume ("missed the left ear").
8. **Print prep:** hollowing with a wall thickness, scale-to-size, 3MF export, optional colour
   texture from the saved JPEGs.

## Reproducing

```sh
cd python
pip install -r requirements.txt
python3 -m pytest -q tests          # unit tests, ~5 s
python3 scripts/demo.py --all       # regenerates all of out/, ~12 min on 4 cores
```

The first run builds and caches the ground-truth mesh (~2 min).
