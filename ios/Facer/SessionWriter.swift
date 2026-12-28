// Writes a scan session in the format the Python pipeline reads (docs/FORMAT.md):
//
//   Documents/Scans/<yyyyMMdd-HHmmss>/
//     session.json
//     depth/000000.u16   little-endian UInt16, row-major, sensor orientation, 0.1 mm units, 0 = no data
//     color/000000.jpg   BGRA frame from the same instant, same orientation
//
// Compiles; not yet run on a device.

import AVFoundation
import CoreImage
import ImageIO
import UIKit
import simd

final class SessionWriter {
    let root: URL
    private(set) var frameCount = 0
    private var frames: [[String: Any]] = []
    private var calibration: [String: Any]?
    private var depthSize = (width: 0, height: 0)
    private let io = DispatchQueue(label: "headscan.io", qos: .utility)
    let keepRaw = UserDefaults.standard.bool(forKey: AppSettings.keepRawKey)
    private var writeError: Error?
    // Called on the fusion queue after finish has enqueued the manifest.
    func waitForWrites() throws { try io.sync { if let error = writeError { throw error } } }
    // Photos are encoded on the GPU too: let the live fusion go first.
    private let ci = CIContext(options: [.priorityRequestLow: true, .cacheIntermediates: false])
    private let depthScale: Float = 1e-4   // metres per count
    private let orientation: OrientationHint?
    private let gravityAtStart: SIMD3<Double>?
    private let maxDepth: Double
    let trackingMode: TrackingMode
    private let resolution: ScanResolution
    private var colorSize = (width: 0, height: 0)
    // Do not retain an unbounded queue of camera buffers if JPEG compression falls behind.
    private let photoSlots = DispatchSemaphore(value: 3)

    init(orientation: OrientationHint? = nil, gravityAtStart: SIMD3<Double>? = nil, maxDepth: Double = 0.8, resolution: ScanResolution = .standard, trackingMode: TrackingMode = .gpt) throws {
        let fmt = DateFormatter()
        fmt.dateFormat = "yyyyMMdd-HHmmss"
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        root = docs.appendingPathComponent("Scans").appendingPathComponent(fmt.string(from: Date()))
        guard !FileManager.default.fileExists(atPath: root.path) else { throw CocoaError(.fileWriteFileExists) }
        for sub in ["depth", "color"] {
            try FileManager.default.createDirectory(at: root.appendingPathComponent(sub),
                                                    withIntermediateDirectories: true)
        }
        self.orientation = orientation
        self.gravityAtStart = gravityAtStart
        self.maxDepth = maxDepth
        self.trackingMode = trackingMode
        self.resolution = resolution
    }

    /// Called on the capture data queue. Copies what it needs and does file I/O on its own queue.
    func append(depthData: AVDepthData, color: CVPixelBuffer?, time: Double, motion: MotionSample?) {
        let map = depthData.depthDataMap
        let w = CVPixelBufferGetWidth(map), h = CVPixelBufferGetHeight(map)
        if calibration == nil {
            depthSize = (w, h)
            calibration = SessionWriter.describe(depthData.cameraCalibrationData, width: w, height: h)
        }
        let u16 = SessionWriter.quantize(map, scale: depthScale)
        let i = frameCount
        frameCount += 1
        let depthName = String(format: "depth/%06d.u16", i)
        let colorName = String(format: "color/%06d.jpg", i)

        var entry: [String: Any] = ["index": i, "t": time, "depth": depthName]
        var ciImage: CIImage?
        let slots = photoSlots
        if let color, slots.wait(timeout: .now()) == .success {
            colorSize = (CVPixelBufferGetWidth(color), CVPixelBufferGetHeight(color))
            entry["color"] = colorName
            ciImage = CIImage(cvPixelBuffer: color)
        }
        if let m = motion {
            entry["gravity_device"] = [m.gravity.x, m.gravity.y, m.gravity.z]
            entry["attitude_device_wxyz"] = [m.quaternion.real, m.quaternion.imag.x, m.quaternion.imag.y, m.quaternion.imag.z]
            entry["rotation_rate_device"] = [m.rotationRate.x, m.rotationRate.y, m.rotationRate.z]
            entry["imu_t"] = m.t
        }
        frames.append(entry)

        let quality = resolution.jpegQuality
        let photo = ciImage
        let root = self.root
        let ci = self.ci
        io.async {
            defer { if photo != nil { slots.signal() } }
            do {
                try u16.withUnsafeBytes { raw in
                    try Data(raw).write(to: root.appendingPathComponent(depthName))
                }
                if let img = photo {
                    guard let jpg = ci.jpegRepresentation(of: img, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!,
                        options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: quality])
                    else { throw CocoaError(.fileWriteUnknown) }
                    try jpg.write(to: root.appendingPathComponent(colorName))
                }
            } catch { self.writeError = error }
        }
    }

    func finish(completion: @escaping (URL?, Error?) -> Void) {
        let cfd = SessionWriter.cameraFromDevice(orientation, gravity: gravityAtStart)
        var orientationJSON: Any = NSNull()
        if let o = orientation {
            var d: [String: Any] = ["capture_rotation_deg": o.captureAngle, "preview_rotation_deg": o.previewAngle,
                                    "preview_mirrored": o.previewMirrored]
            if let g = gravityAtStart { d["gravity_device_at_start"] = [g.x, g.y, g.z] }
            orientationJSON = d
        }
        let meta: [String: Any] = [
            "format": "headscan-session",
            "version": 1,
            "source": "truedepth",
            "created": ISO8601DateFormatter().string(from: Date()),
            "device": SessionWriter.modelIdentifier(),
            "system": UIDevice.current.systemVersion,
            "tracking_mode": trackingMode.rawValue,
            "scan_mode": "orbit",
            "resolution": resolution.rawValue,
            "color": ["width": colorSize.width, "height": colorSize.height, "jpeg_quality": resolution.jpegQuality],
            "target_grid_mm": resolution.gridMM,
            "max_depth_m": maxDepth,   // the app's "exclude beyond" setting while recording
            "depth": ["width": depthSize.width, "height": depthSize.height, "scale_m": Double(depthScale),
                      "filtered": false, "orientation": "sensor-native"],
            "intrinsics": calibration?["intrinsics"] ?? NSNull(),
            "lens_distortion": calibration?["lens_distortion"] ?? NSNull(),
            "calibration_raw": calibration?["raw"] ?? NSNull(),
            // Rotation taking CoreMotion device axes (x right, y toward the top of the phone, z out of
            // the screen) into the front camera's native buffer axes (x along a buffer row, y down
            // the rows, z forward out of the screen). Derived from the rotation coordinator when
            // the phone was upright at the start; otherwise the old guess. Check it with
            // python/scripts/check_gravity.py on the first real scan.
            "camera_from_device": cfd.matrix,
            "camera_from_device_source": cfd.source,
            "orientation_hint": orientationJSON,
            "frames": frames,
        ]
        let root = self.root
        io.async {
            do {
                let data = try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted])
                try data.write(to: root.appendingPathComponent("session.json"), options: .atomic)
                completion(root, self.writeError)
            } catch {
                self.writeError = error
                completion(nil, error)
            }
        }
    }

    // MARK: helpers

    static let guessedCameraFromDevice: [[Double]] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]

    /// camera_from_device from the rotation coordinator's horizon-level capture angle: the
    /// clockwise rotation (degrees) that makes the unmirrored buffer upright for the phone's
    /// current physical orientation. Only trusted when gravity says the phone was upright
    /// (portrait or upside-down portrait), so the angle can be referred to portrait.
    ///
    /// Derivation: in portrait, world-up is device +y. Rotating the raw buffer clockwise by the
    /// portrait angle a makes it upright, so device +y appears in the raw buffer as image-up
    /// rotated counter-clockwise by a. The front camera looks along device +z, so
    /// z_cam = z_dev, and y_cam = z_cam x x_cam completes the frame. For a = 90 this gives the
    /// old guess [[0,-1,0],[1,0,0],[0,0,1]].
    static func cameraFromDevice(_ o: OrientationHint?, gravity: SIMD3<Double>?) -> (matrix: [[Double]], source: String) {
        guard let o, let g = gravity, simd_length(g) > 0.5 else { return (guessedCameraFromDevice, "default-guess") }
        let gy = g.y / simd_length(g)
        let portraitAngle: Int
        if gy < -0.7 { portraitAngle = o.captureAngle }                 // upright portrait
        else if gy > 0.7 { portraitAngle = o.captureAngle - 180 }       // upside-down portrait
        else { return (guessedCameraFromDevice, "default-guess (phone not upright at start)") }
        switch ((portraitAngle % 360) + 360) % 360 {
        case 0: return ([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], "rotation-coordinator")
        case 90: return ([[0, -1, 0], [1, 0, 0], [0, 0, 1]], "rotation-coordinator")
        case 180: return ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], "rotation-coordinator")
        case 270: return ([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], "rotation-coordinator")
        default: return (guessedCameraFromDevice, "default-guess (angle not a multiple of 90)")
        }
    }

    /// Float32 metres -> UInt16 counts of `scale` metres; NaN, <= 0 or out of range -> 0.
    static func quantize(_ buf: CVPixelBuffer, scale: Float) -> [UInt16] {
        CVPixelBufferLockBaseAddress(buf, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buf, .readOnly) }
        let w = CVPixelBufferGetWidth(buf), h = CVPixelBufferGetHeight(buf)
        let stride = CVPixelBufferGetBytesPerRow(buf) / MemoryLayout<Float32>.size
        var out = [UInt16](repeating: 0, count: w * h)
        guard let base = CVPixelBufferGetBaseAddress(buf)?.assumingMemoryBound(to: Float32.self) else { return out }
        let inv = 1 / scale
        out.withUnsafeMutableBufferPointer { o in
            for y in 0..<h {
                let row = base + y * stride
                for x in 0..<w {
                    let q = row[x] * inv + 0.5
                    if q > 0.5, q < 65535 { o[y * w + x] = UInt16(q) }   // NaN and infinity fail this
                }
            }
        }
        return out   // UInt16 is little-endian on iPhone
    }

    /// Intrinsics scaled to the depth buffer, plus Apple's radial distortion lookup tables.
    static func describe(_ cal: AVCameraCalibrationData?, width: Int, height: Int) -> [String: Any] {
        guard let cal else { return [:] }
        let K = cal.intrinsicMatrix   // column-major: columns.0.x = fx, columns.1.y = fy, columns.2 = (cx, cy, 1)
        let ref = cal.intrinsicMatrixReferenceDimensions
        let sx = Double(width) / Double(ref.width), sy = Double(height) / Double(ref.height)
        let intr: [String: Any] = [
            "fx": Double(K.columns.0.x) * sx, "fy": Double(K.columns.1.y) * sy,
            "cx": Double(K.columns.2.x) * sx, "cy": Double(K.columns.2.y) * sy,
            "width": width, "height": height,
        ]
        func floats(_ d: Data?) -> [Double] {
            guard let d else { return [] }
            return d.withUnsafeBytes { Array($0.bindMemory(to: Float32.self)).map(Double.init) }
        }
        let c = cal.lensDistortionCenter
        let lens: [String: Any] = [
            "lookup_table": floats(cal.lensDistortionLookupTable),
            "inverse_lookup_table": floats(cal.inverseLensDistortionLookupTable),
            "center": [Double(c.x) * sx, Double(c.y) * sy],
            "note": "Apple radial magnification tables; center scaled to the depth buffer",
        ]
        let raw: [String: Any] = [
            "intrinsic_matrix_columns": [[K.columns.0.x, K.columns.0.y, K.columns.0.z],
                                         [K.columns.1.x, K.columns.1.y, K.columns.1.z],
                                         [K.columns.2.x, K.columns.2.y, K.columns.2.z]].map { $0.map(Double.init) },
            "reference_width": Double(ref.width), "reference_height": Double(ref.height),
            "pixel_size_mm": Double(cal.pixelSize),
            "lens_distortion_center_ref": [Double(c.x), Double(c.y)],
        ]
        return ["intrinsics": intr, "lens_distortion": lens, "raw": raw]
    }

    static func modelIdentifier() -> String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { buf in
            String(decoding: buf.prefix(while: { $0 != 0 }), as: UTF8.self)
        }
    }
}
