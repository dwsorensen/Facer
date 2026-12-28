import simd

typealias V3 = SIMD3<Float>

func turn(_ axis: V3, _ angle: Float) -> simd_quatf { simd_quatf(angle: angle, axis: axis) }
let axisX = V3(1, 0, 0), axisY = V3(0, 1, 0), axisZ = V3(0, 0, 1)
func mix(_ a: Float, _ b: Float, _ t: Float) -> Float { a + (b - a) * t }
func mix(_ a: V3, _ b: V3, _ t: Float) -> V3 { a + (b - a) * t }
/// 0 below a, 1 above b, smooth between.
func ramp(_ a: Float, _ b: Float, _ x: Float) -> Float { smoothstep((x - a) / (b - a)) }

/// The body's joints. Body frame: x to the character's left, y up from the ground, z forward, metres.
/// Every joint's axes line up with the body frame in the rest pose (arms held 30° out).
enum Joint: Int, CaseIterable {
    case hips, spine, chest
    case clavicleL, armL, foreL, handL, fingersL
    case clavicleR, armR, foreR, handR, fingersR
    case thighL, shinL, footL, toeL
    case thighR, shinR, footR, toeR
    static let count = allCases.count

    var parent: Joint? {
        switch self {
        case .hips: return nil
        case .spine, .thighL, .thighR: return .hips
        case .chest: return .spine
        case .clavicleL, .clavicleR: return .chest
        default: return Joint(rawValue: rawValue - 1)
        }
    }
}

/// Rest joint positions of an adult 1.80 m tall (segment lengths after Winter, Biomechanics and
/// Motor Control of Human Movement), plus 25 mm of sole.
enum Frame {
    static let eyes: Float = 1.707
    static let arm = V3(0.5, -0.8660254, 0)          // left; mirrored for the right
    static let upperArm: Float = 0.30, forearm: Float = 0.26, palm: Float = 0.092
    static let ankle: Float = 0.085                   // height of the joint with the foot flat
    static let ball: Float = 0.125, heel: Float = -0.075   // contact points ahead of the ankle
    static let hip = V3(0.09, 0.935, 0), knee = V3(0.093, 0.505, 0.012), foot = V3(0.097, 0.085, -0.005)
    static let shoulder = V3(0.183, 1.452, -0.008)

    static let rest: [V3] = {
        var p = [V3](repeating: .zero, count: Joint.count)
        func set(_ j: Joint, _ v: V3) { p[j.rawValue] = v }
        set(.hips, V3(0, 0.955, 0)); set(.spine, V3(0, 1.07, -0.01)); set(.chest, V3(0, 1.22, -0.015))
        for (s, k) in [(Float(1), Joint.clavicleL.rawValue), (-1, Joint.clavicleR.rawValue)] {
            func at(_ v: V3) -> V3 { V3(v.x * s, v.y, v.z) }
            p[k] = at(V3(0.03, 1.47, 0.0))
            p[k + 1] = at(shoulder)
            p[k + 2] = at(shoulder + arm * upperArm)
            p[k + 3] = at(shoulder + arm * (upperArm + forearm))
            p[k + 4] = at(shoulder + arm * (upperArm + forearm + palm))
        }
        for (s, k) in [(Float(1), Joint.thighL.rawValue), (-1, Joint.thighR.rawValue)] {
            func at(_ v: V3) -> V3 { V3(v.x * s, v.y, v.z) }
            p[k] = at(hip); p[k + 1] = at(knee); p[k + 2] = at(foot)
            p[k + 3] = at(V3(foot.x + 0.004, 0.024, foot.z + ball))
        }
        return p
    }()
    static let thigh = simd_distance(hip, knee), shin = simd_distance(knee, foot)
}

/// World rotation and position of every joint.
struct Posed {
    var q = [simd_quatf](repeating: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), count: Joint.count)
    var p = Frame.rest

    subscript(_ j: Joint) -> (q: simd_quatf, p: V3) {
        get { (q[j.rawValue], p[j.rawValue]) }
        set { q[j.rawValue] = newValue.q; p[j.rawValue] = newValue.p }
    }
    /// Put a joint where its parent carries it, turned by `r` relative to the parent.
    mutating func attach(_ j: Joint, _ r: simd_quatf) {
        let a = j.parent!.rawValue
        p[j.rawValue] = p[a] + q[a].act(Frame.rest[j.rawValue] - Frame.rest[a])
        q[j.rawValue] = q[a] * r
    }
    /// Moves a rest-pose point of this joint to the world.
    func matrix(_ j: Joint) -> simd_float4x4 {
        var m = simd_float4x4(q[j.rawValue])
        m[3] = SIMD4(p[j.rawValue] - q[j.rawValue].act(Frame.rest[j.rawValue]), 1)
        return m
    }
}
