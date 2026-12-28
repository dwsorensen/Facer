// Reads a scan session folder (docs/FORMAT.md) for fusion: intrinsics, Apple's distortion table,
// IMU-to-camera rotation, per-frame gravity and the depth files. Port of python/headscan/session.py.

import Foundation
import simd

struct FusionIntrinsics {
    var fx, fy, cx, cy: Double
    var width, height: Int

    /// For an image downsampled by 1/s (s = 0.5 halves it), pixel-centre convention.
    func scaled(_ s: Double) -> FusionIntrinsics {
        FusionIntrinsics(fx: fx * s, fy: fy * s, cx: (cx + 0.5) * s - 0.5, cy: (cy + 0.5) * s - 0.5,
                         width: Int((Double(width) * s).rounded()), height: Int((Double(height) * s).rounded()))
    }
}

struct FusionSession {
    struct Frame {
        var depthFile: String
        var colorFile: String? = nil
        var gravityDevice: SIMD3<Double>?
        var attitudeDevice: simd_quatd? = nil     // CoreMotion attitude, reference <- device
        var t: Double? = nil                      // capture time, seconds
    }

    let root: URL
    let intrinsics: FusionIntrinsics
    let depthScale: Double
    /// The app's "exclude beyond" distance while recording (metres), if it saved one.
    let maxDepth: Double?
    let trackingMode: TrackingMode
    let targetGridMM: Double?
    let frames: [Frame]
    let cameraFromDevice: simd_double3x3
    /// For each output pixel, the input pixel to take (nearest, never interpolated), -1 = none.
    let remap: [Int32]
    let photoLens: PhotoLens

    enum LoadError: Error, CustomStringConvertible {
        case badJSON(String)
        var description: String { if case .badJSON(let s) = self { return "session.json: \(s)" }; return "" }
    }

    init(root: URL) throws {
        self.root = root
        let data = try Data(contentsOf: root.appendingPathComponent("session.json"))
        guard let meta = try JSONSerialization.jsonObject(with: data) as? [String: Any] else { throw LoadError.badJSON("not an object") }
        guard meta["format"] as? String == "headscan-session" else { throw LoadError.badJSON("not a headscan session") }
        func num(_ d: [String: Any]?, _ k: String) -> Double? { (d?[k] as? NSNumber)?.doubleValue }
        let k = meta["intrinsics"] as? [String: Any]
        guard let fx = num(k, "fx"), let fy = num(k, "fy"), let cx = num(k, "cx"), let cy = num(k, "cy"),
              let w = num(k, "width"), let h = num(k, "height") else { throw LoadError.badJSON("intrinsics") }
        intrinsics = FusionIntrinsics(fx: fx, fy: fy, cx: cx, cy: cy, width: Int(w), height: Int(h))
        depthScale = num(meta["depth"] as? [String: Any], "scale_m") ?? 1e-4
        trackingMode = TrackingMode(rawValue: meta["tracking_mode"] as? String ?? "") ?? .claude
        targetGridMM = (meta["target_grid_mm"] as? NSNumber)?.doubleValue
        maxDepth = (meta["max_depth_m"] as? NSNumber)?.doubleValue

        var C = matrix_identity_double3x3
        if let m = meta["camera_from_device"] as? [[NSNumber]], m.count == 3 {
            C = simd_double3x3(rows: m.map { SIMD3($0[0].doubleValue, $0[1].doubleValue, $0[2].doubleValue) })
        }
        cameraFromDevice = C

        guard let fr = meta["frames"] as? [[String: Any]], !fr.isEmpty else { throw LoadError.badJSON("no frames") }
        frames = fr.compactMap { f in
            guard let d = f["depth"] as? String else { return nil }
            var g: SIMD3<Double>?
            if let a = f["gravity_device"] as? [NSNumber], a.count == 3 {
                g = SIMD3(a[0].doubleValue, a[1].doubleValue, a[2].doubleValue)
            }
            var q: simd_quatd?
            if let a = f["attitude_device_wxyz"] as? [NSNumber], a.count == 4 {
                q = simd_normalize(simd_quatd(ix: a[1].doubleValue, iy: a[2].doubleValue, iz: a[3].doubleValue, r: a[0].doubleValue))
            }
            return Frame(depthFile: d, colorFile: f["color"] as? String, gravityDevice: g, attitudeDevice: q, t: (f["t"] as? NSNumber)?.doubleValue)
        }

        let n = intrinsics.width * intrinsics.height
        if let ld = meta["lens_distortion"] as? [String: Any],
           let lut = (ld["lookup_table"] as? [NSNumber])?.map({ $0.doubleValue }), lut.count > 1,
           let c = (ld["center"] as? [NSNumber])?.map({ $0.doubleValue }), c.count == 2 {
            photoLens = PhotoLens(center: SIMD2(Float(c[0]),Float(c[1])), lut: lut.map(Float.init), width: intrinsics.width, height: intrinsics.height)
            remap = FusionSession.remapTable(lut: lut, center: (c[0], c[1]), width: intrinsics.width, height: intrinsics.height)
        } else {
            photoLens = PhotoLens()
            remap = (0..<n).map { Int32($0) }
        }
    }

    /// Port of distortion.remap_coords + Undistorter: undistorted output pixel -> distorted input pixel.
    static func remapTable(lut: [Double], center: (Double, Double), width: Int, height: Int) -> [Int32] {
        let (cx, cy) = center
        let rMax = hypot(max(cx, Double(width) - cx), max(cy, Double(height) - cy))
        var out = [Int32](repeating: -1, count: width * height)
        for v in 0..<height {
            for u in 0..<width {
                let dx = Double(u) - cx, dy = Double(v) - cy
                let r = hypot(dx, dy)
                let mag: Double
                if r < rMax {
                    let val = r * Double(lut.count - 1) / rMax
                    let i = min(max(Int(val.rounded(.down)), 0), lut.count - 2)
                    let f = val - Double(i)
                    mag = (1 - f) * lut[i] + f * lut[i + 1]
                } else {
                    mag = lut[lut.count - 1]
                }
                let su = (cx + dx * (1 + mag)).rounded(.toNearestOrEven)
                let sv = (cy + dy * (1 + mag)).rounded(.toNearestOrEven)
                if su >= 0, su < Double(width), sv >= 0, sv < Double(height) {
                    out[v * width + u] = Int32(Int(sv) * width + Int(su))
                }
            }
        }
        return out
    }

    /// Raw (distorted) depth of frame i in metres, 0 = no data.
    func readDepth(_ i: Int) throws -> [Float] {
        let data = try Data(contentsOf: root.appendingPathComponent(frames[i].depthFile))
        let n = intrinsics.width * intrinsics.height
        var out = [Float](repeating: 0, count: n)
        let scale = Float(depthScale)
        data.withUnsafeBytes { raw in
            let u = raw.bindMemory(to: UInt16.self)
            for p in 0..<min(n, u.count) { out[p] = Float(UInt16(littleEndian: u[p])) * scale }
        }
        return out
    }

    /// Frame i's gyro attitude in camera axes (session.attitude_camera) and time, for GyroGate.
    func gyro(_ i: Int) -> GyroSample? {
        guard let q = frames[i].attitudeDevice, let t = frames[i].t else { return nil }
        return GyroSample(R: simd_double3x3(q) * cameraFromDevice.transpose, t: t)
    }

    /// Unit gravity direction in camera axes for frame i.
    func gravityCamera(_ i: Int) -> SIMD3<Double>? {
        guard let g = frames[i].gravityDevice else { return nil }
        let c = cameraFromDevice * g
        return simd_length(c) > 0 ? simd_normalize(c) : nil
    }
}
