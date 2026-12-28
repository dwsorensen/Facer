import Foundation
import simd

enum TrackingMode: String, CaseIterable {
    case gpt = "GPT"
    case claude = "Claude"
}

/// The normal equations describe which directions depth can actually constrain.
/// Use information per unit robust weight, independent of resolution and sample count.
struct SurfaceInformation {
    let lever: Double    // lower bound on weakest rotational lever arm in metres
    let translation: Double

    init(_ h: [Double], weight: Double) {
        func block(_ r: Int, _ c: Int) -> simd_double3x3 {
            func row(_ i: Int) -> SIMD3<Double> {
                let j = (r + i) * 6 + c
                return SIMD3(h[j], h[j+1], h[j+2]) / max(1, weight)
            }
            return simd_double3x3(rows: [row(0), row(1), row(2)])
        }
        // 1/tr(M^-1) <= lambda_min(M) for SPD M. A planar patch has
        // almost no tangential translation information. A sphere can have
        // strong translation information but zero rotation information.
        func bound(_ m: simd_double3x3) -> Double {
            guard m.determinant > 1e-22 else { return 0 }
            let inv = m.inverse
            return max(0, 1 / (inv[0].x + inv[1].y + inv[2].z))
        }
        let t = block(3, 3), b = block(0, 3)
        translation = bound(t)
        // Eliminate translation so turning about an off-centre sphere
        // can't masquerade as a well-determined rotation.
        lever = translation > 1e-8 ? sqrt(bound(block(0, 0) - b * t.inverse * b.transpose)) : 0
    }

    /// Soft SO(3) prior in the same world-frame left perturbation as ICP.
    /// A 1 radian error has the cost of moving each sample by 'radius' metres.
    func constrain(_ h: inout [Double], _ b: inout [Double], weight: Double,
                   rotation: simd_double3x3, target: simd_double3x3, inertial: Bool) {
        let q = simd_quatd(target * rotation.transpose)
        let s = simd_length(q.imag)
        let error = s < 1e-10 ? SIMD3<Double>.zero :
            q.imag * ((q.real < 0 ? -2 : 2) * atan2(s, abs(q.real)) / s)
        let weak = max(0, 1 - lever / 0.020)
        let radius = inertial ? 0.014 + weak * 0.020 : 0.001 + weak * 0.003
        let k = weight * radius * radius
        for i in 0..<3 {
            h[i * 7] += k
            b[i] -= k * error[i]
        }
    }
}

/// Bounded state, reset at the start of every scan. Poses map camera to model.
/// Predict the pivot's location in the camera separately from the phone rotation:
/// during an orbit the phone moves fast but the head stays near the image centre.
struct OrbitTracker {
    typealias Pose = simd_double4x4
    struct View {
        let pose: Pose
        let gyro: GyroSample?
        let time: Double?
        let index: Int
    }
    private var last: View?
    private var previous: View?
    private var keys = [View]()
    private var normalSupport = 0.0
    private(set) var progress = 0.0
    private var lastBearing: Double?
    private var sweep = 0.0

    static func location(_ pose: Pose, _ pivot: SIMD3<Double>) -> SIMD3<Double> {
        FusionMath.rotation(pose).transpose * (pivot - FusionMath.translation(pose))
    }

    static func at(_ r: simd_double3x3, _ p: SIMD3<Double>, _ pivot: SIMD3<Double>) -> Pose {
        FusionMath.pose(r, pivot - r * p)
    }

    mutating func accept(_ view: View, pivot: SIMD3<Double>, info: FrameInfo) {
        previous = last
        last = view
        guard info.fused else { return }
        if info.support > 0 {
            normalSupport = normalSupport == 0 ? info.support : 0.9 * normalSupport + 0.1 * info.support
        }
        let offset = FusionMath.translation(view.pose) - pivot
        if hypot(offset.x, offset.z) > 0.12 {
            let a = atan2(offset.x, -offset.z)
            if let old = lastBearing {
                let delta = atan2(sin(a-old), cos(a-old)) * 180 / .pi
                if abs(delta) < 25 { sweep += delta }
            }
            lastBearing = a
            progress = abs(sweep)
        } else { lastBearing = nil }
        guard let gyro = view.gyro, keys.count < 96 else { return }
        if !keys.contains(where: { GyroGate.angleDeg($0.gyro!.R.transpose * gyro.R) < 9 }) {
            keys.append(view)
        }
    }

    func prediction(gyro: GyroSample?, time: Double?, index: Int, pivot: SIMD3<Double>,
                    lost: Int) -> (pose: Pose, inertial: Bool) {
        guard let last else { return (matrix_identity_double4x4, false) }
        let r = FusionMath.rotation(last.pose)
        var next = r
        var p = Self.location(last.pose, pivot)
        let inertial = gyro != nil && last.gyro != nil
        if let g = gyro, let old = last.gyro { next = r * old.R.transpose * g.R }
        if let previous, lost == 0 {
            var scale = Double(index - last.index) / Double(max(1, last.index - previous.index))
            if let a = previous.time, let b = last.time, let c = time, b > a, c > b {
                scale = (c - b) / (b - a)
                if c - b > 0.25 { scale = 0 }
            }
            scale = min(2.5, max(0, scale))
            let dp = (p - Self.location(previous.pose, pivot)) * scale
            p += dp * min(1, 0.035 / max(1e-9, simd_length(dp)))
            if !inertial {
                let dq = simd_quatd(FusionMath.rotation(previous.pose).transpose * r)
                next = r * simd_double3x3(simd_slerp(simd_quatd(matrix_identity_double3x3), dq, scale))
            }
        }
        return (Self.at(next, p, pivot), inertial)
    }

    /// Revisit a trusted viewing direction after a loss. Use its framing and
    /// transport its orientation by the measured change, then verify against depth.
    func recovery(gyro: GyroSample?, pivot: SIMD3<Double>) -> Pose? {
        guard let g = gyro else { return nil }
        func distance(_ v: View) -> Double { GyroGate.angleDeg(v.gyro!.R.transpose * g.R) }
        guard let key = keys.min(by: { distance($0) < distance($1) }), distance(key) < 24 else { return nil }
        return Self.at(FusionMath.rotation(key.pose) * key.gyro!.R.transpose * g.R,
                       Self.location(key.pose, pivot), pivot)
    }

    func reliable(_ info: FrameInfo, inertial: Bool, recovering: Bool) -> Bool {
        guard info.ok, info.rmsMetres.isFinite, info.rmsMetres < (recovering ? 0.003 : 0.0042),
              info.support >= max(120, normalSupport * (recovering ? 0.16 : 0.07)),
              info.overlap > (recovering ? 0.28 : 0.13), info.translation > 0.002,
              inertial || info.lever > 0.002 else { return false }
        return true
    }
}
