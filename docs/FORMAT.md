# Scan session format (version 1)

One folder per scan. The iPhone app writes it to `Documents/Scans/<yyyyMMdd-HHmmss>/` (visible in
the Files app and in Finder › iPhone › Files › Facer). The app's Scans screen can also share a
scan as `<name>.zip` (the folder at the top level of the zip). For raw scans, `reconstruct.py` and
`check_gravity.py` accept the zip directly. The synthetic generator writes the same
layout. `python/headscan/session.py` reads it.

```
<session>/
  session.json
  depth/000000.u16     one file per frame
  color/000000.jpg     optional, same instant and orientation as the depth frame
  model/               optional, written by the app's on-device fusion; readers ignore it
    head.stl           legacy or exported binary STL, millimetres, print frame (z up, base at z = 0, centred in x/y)
    head.ply           binary PLY, world frame, metres, per-vertex float "confidence"
                       (live surface uses clamp((weight - 1) / 10, 0, 1), statue uses 0 for fill)
                       and, from 2026-12-07, nx ny nz (shading normal from the field gradient)
    info.json          triangles, size, hole-filled %, timing, up vector, cut height, mesh settings
    volume.bin         the fused volume, for re-meshing with other settings: "FCRV", uint32 header
                       length, JSON header (dims, origin, voxel, trunc, up), then Apple LZ4 frames of
                       int8 distance/trunc*127 (all voxels) followed by uint8 weight*4 (all voxels),
                       voxel index (i * ny + j) * nz + k
    thumb.jpg          small render for the scan list
```

## Compact models

The default iPhone save replaces the raw session after color processing and verification.
`compact.json` stores the frame count (`frames`) and duration (`seconds`). It replaces
`session.json`, `depth/` and `color/`. Keep Raw Scans retains the session layout above.
Both modes save the PLY, model metadata, editable volume and thumbnails. STL is generated on demand.

`model/surface-v1.plist` is a binary property list with world-space `positions` (16-byte
SIMD3<Float> stride), `rgba` (four bytes per vertex), `uv` (two floats per vertex or empty)
and an optional masked PNG `texture`. The alpha channel controls front texture blending.
Samples stay in their original coordinates when the mesh changes. Compact models support
re-meshing but have no source frames for tracking, depth playback or Python reconstruction.

## Optional capture resolution fields

New sessions store `resolution` (standard, hd, ultra), `target_grid_mm` (requested reconstruction spacing) and `color` (actual width, height, jpeg_quality). Older sessions omit these keys. A frame may omit its photo when the encoder is busy. Color and depth cover the same field of view. Apply distortion in depth coordinates, then convert each pixel center with `(x + 0.5) * colorWidth / depthWidth - 0.5` and likewise for y. Use the delivered dimensions, even for fallback camera formats. The actual refined grid is in `model/info.json` under `detailVoxelMM` when available.

## Depth files

* Raw little-endian `uint16`, row-major, `height` rows of `width` values, no header.
* Value × `depth.scale_m` = depth in metres. Default scale is 1e-4 (0.1 mm steps, max 6.55 m).
  0 means no data.
* Depth is the **z coordinate** along the optical axis (what AVDepthData's DepthFloat32 gives),
  not the distance along the ray.
* Stored in the sensor's **native buffer orientation** (landscape for the front camera),
  **unmirrored**, unfiltered. Intrinsics refer to this buffer. Nothing is rotated.
* A 640×480 frame is 600 KB. At 15 frames per second, a 40-second scan is about 360 MB.

Why uint16 and not float16: float16 has only 10 mantissa bits, so at 0.25 to 0.5 m its step is
0.24 mm. 0.1 mm fixed-point is finer, simpler to read, and easy to write from Swift.

## session.json

```jsonc
{
  "format": "headscan-session",
  "version": 1,
  "source": "truedepth" | "synthetic",
  "created": "2026-12-05T15:04:05Z",
  "device": "iPhone16,1",
  "system": "26.1",
  "tracking_mode": "GPT",           // GPT or Claude. Absent on legacy sessions, which replay with Claude.
  "scan_mode": "orbit",             // older sessions may say "swivel"; nothing reads it
  "max_depth_m": 0.8,               // optional: the app's "exclude beyond" distance while recording;
                                    // reconstruct.py uses it as --z-max when that isn't given
  "depth": {"width": 640, "height": 480, "scale_m": 0.0001, "filtered": false,
            "orientation": "sensor-native"},

  // pinhole intrinsics in depth-buffer pixels (pixel centres at integer coordinates),
  // scaled from AVCameraCalibrationData.intrinsicMatrix by width / intrinsicMatrixReferenceDimensions
  "intrinsics": {"fx": 595.1, "fy": 595.1, "cx": 318.2, "cy": 241.7, "width": 640, "height": 480},

  // Apple's radial distortion model; null for synthetic data
  "lens_distortion": {
    "lookup_table": [...],          // lensDistortionLookupTable (undistorted point -> distorted point)
    "inverse_lookup_table": [...],  // inverseLensDistortionLookupTable (distorted -> undistorted)
    "center": [x, y]                // lensDistortionCenter, scaled to depth-buffer pixels
  },
  "calibration_raw": {...},         // the unscaled values as Apple reported them, for debugging

  // rotation taking CoreMotion device axes into camera axes (row-major 3x3).
  // Camera axes: x along a buffer row, y down the rows, z forward. UNVERIFIED on device:
  // check with python/scripts/check_gravity.py.
  "camera_from_device": [[0,-1,0],[1,0,0],[0,0,1]],

  "frames": [
    {
      "index": 0,
      "t": 12345.678,                       // capture timestamp converted to the host clock, seconds
      "depth": "depth/000000.u16",
      "color": "color/000000.jpg",          // optional
      "gravity_device": [gx, gy, gz],       // CMDeviceMotion.gravity, units of g
      "attitude_device_wxyz": [w, x, y, z], // CMDeviceMotion.attitude.quaternion, xArbitraryZVertical
      "rotation_rate_device": [wx, wy, wz], // rad/s
      "imu_t": 12345.676                    // timestamp of the IMU sample used
    }
  ],

  // synthetic sessions only
  "ground_truth": {
    "mesh": "../gt_head_7.ply",             // relative to the session folder, metres
    "poses_world_from_camera": [[[...4x4...]], ...],
    "world_up": [0, 1, 0],
    "sensor_model": {...}
  }
}
```

## Conventions used by the pipeline

* Camera frame: x right along a buffer row, y down, z forward (OpenCV convention).
* Poses are 4×4 **world ← camera** matrices.
* The reconstruction's world frame has its origin at the first frame's camera, y up (against
  gravity, from that frame's IMU sample), and z along the first view direction made horizontal.
* Output STL is in millimetres with z up and the flat neck cut on z = 0.
