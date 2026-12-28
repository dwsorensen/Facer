# Orbit tracking

Choose **GPT** or **Claude** at the top of the camera before recording. GPT is the initial
selection. Facer remembers the selection and locks it for each recording. Both trackers run
locally on the phone. Neither calls an AI service.

GPT uses the phone's relative rotation and a time-scaled prediction of the head centre
in camera coordinates. It projects the current volume from this predicted pose. A second
hypothesis handles turning the phone in place. In the absence of motion data, the tracker
extrapolates from recent depth poses. It discounts stale motion samples during capture.

During each point-to-plane solve, the Metal kernel weights head points more than shoulders
and downweights outliers. The CPU eliminates translation from the normal equations to
estimate how well the surface constrains rotation. Weak geometry increases the weight of
a soft rotation constraint. Overlap, support, pose plausibility, translation information
and fit determine whether to trust a pose. A tracked frame can still be withheld from
the volume. GPT uses a weighted residual, so its displayed fit is not directly comparable
to Claude's unweighted fit. The grid spacing is not a measurement of accuracy.

After losing the subject, GPT tries previously fused viewpoints with similar phone
orientations and validates the alignment against the model. The first recovered pose
doesn't write depth. If the amber warning persists, return to a previously seen view.
The progress ring measures net camera travel about the estimated head centre on fused
frames. It does not measure surface completeness. Check the blue areas and open edges.
Hold the subject still. The tracker still assumes one rigid surface and can drift on hair
or if the person moves. There is no RGB feature tracking or global pose graph.

Standard saves the live reconstruction. The finer passes can interpolate across short gaps
before aligning saved frames to the completed volume. GPT limits changes in weakly
constrained views and rejects large corrections. Raw session metadata records the mode
in `tracking_mode`. Rebuilding uses that mode even after a preference change.
Legacy sessions without the field use Claude. Model details also retain the mode.

## Reproducing a comparison

Build the Release FacerFuse target on a Mac with Metal. From the repository root, run
the following with the project's Python environment and adjust the binary path if needed.

```sh
python python/scripts/tracking_compare.py ios/build/Build/Products/Release/facerfuse python/data/synth_baseline
python python/scripts/tracking_compare.py ios/build/Build/Products/Release/facerfuse python/data/scans/20261208-080502 --stride 2
```

For a mesh comparison, give FacerFuse separate output directories for each mode and
pass `--tracking GPT` or `--tracking Claude` with `--live-view --views`. The optional
`--tracking-only` writes per-frame poses and diagnostics to tracking.json and skips meshing.

### Local replay results

The synthetic test compares fused poses to ground truth after aligning frame zero.
Both trackers fused every sampled frame. The 95th percentile and maximum errors were:

| Frames | Mode | Position p95 / max (mm) | Rotation p95 / max (degrees) |
|---|---|---|---|
| 380 | Claude | 1.01 / 1.72 | 0.18 / 0.27 |
| 380 | GPT | 0.95 / 1.29 | 0.16 / 0.22 |
| 190 | Claude | 1.05 / 1.60 | 0.19 / 0.25 |
| 190 | GPT | 1.14 / 1.56 | 0.16 / 0.22 |

Phone replays took every second saved frame. The angular columns measure the change
in the difference between tracked and inertial orientation from the first frame, over
each mode's own fused frames. Subject motion, sensor drift and pose error all affect this
number. The sessions have no independent pose truth. More accepted frames can include
bad alignments. The first five sessions informed tuning.

| Recording | Frames | Lost Claude / GPT | Fused Claude / GPT | p95 disagreement Claude / GPT (degrees) |
|---|---:|---:|---:|---:|
| 20261208-080502 | 173 | 7 / 0 | 146 / 173 | 12.79 / 12.07 |
| 20261212-174256 | 322 | 3 / 0 | 300 / 322 | 5.26 / 4.61 |
| 20261212-183118 | 296 | 1 / 0 | 295 / 296 | 7.61 / 6.07 |
| 20261212-182804 | 462 | 0 / 0 | 416 / 462 | 9.14 / 7.01 |
| 20261212-221320 | 227 | 0 / 0 | 192 / 227 | 7.45 / 6.84 |
| 20261207-220024 | 357 | 36 / 10 | 275 / 345 | 14.73 / 17.92 |
| 20261212-173549 | 280 | 0 / 0 | 200 / 280 | 2.51 / 8.74 |
| 20261212-184251 | 279 | 0 / 0 | 251 / 279 | 8.78 / 6.34 |
| 20261212-201603 | 226 | 94 / 0 | 125 / 226 | 12.69 / 13.78 |
| 20261212-173749 | 150 | 0 / 0 | 125 / 150 | 6.21 / 6.41 |

These are Mac replays. They do not measure iPhone latency, thermal throttling, or
the effect of live motion interpolation. A physical validation should repeat the same
orbit around a stationary reference head at several speeds, return to the initial
view, and compare measured landmark distances and surface quality across both modes.
