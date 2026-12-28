import Foundation
import simd

/// The generated body: jacket, trousers, shoes and hands, each a surface with colours, folds and
/// the joints that move it.
struct Garments {
    struct Skin { var joint = SIMD4<UInt8>(0, 0, 0, 0), weight = SIMD4<Float>(1, 0, 0, 0) }
    enum Kind: Float { case jacket = 0, trousers, shoe, sole, skin, cuff }

    var points = [V3]()
    var normals = [V3]()
    var faces = [SIMD3<UInt32>]()
    var skins = [Skin]()
    var colors = [V3]()
    var kinds = [Float]()
    /// Fold depth: -1 deep in a crease, 1 on a ridge.
    var relief = [Float]()
    /// Extra folds that rise as a joint bends: which (elbow L, R, knee L, R; -1 none) and how far, metres.
    var bend = [(which: Int8, rise: Float)]()

    // MARK: outlines

    /// A smooth curve through (position, value) pairs.
    struct Profile {
        let x: [Float], y: [Float], m: [Float]
        init(_ pairs: [(Float, Float)]) {
            x = pairs.map(\.0); y = pairs.map(\.1)
            let n = x.count, xs = x, ys = y
            let s = (0..<n - 1).map { (ys[$0 + 1] - ys[$0]) / (xs[$0 + 1] - xs[$0]) }
            m = (0..<n).map { i in
                if i == 0 { return s[0] }
                if i == n - 1 { return s[n - 2] }
                return s[i - 1] * s[i] <= 0 ? 0 : 2 * s[i - 1] * s[i] / (s[i - 1] + s[i])
            }
        }
        func callAsFunction(_ v: Float) -> Float {
            if v <= x[0] { return y[0] }
            var i = 0
            while i < x.count - 2, v > x[i + 1] { i += 1 }
            if v >= x[x.count - 1] { return y[x.count - 1] }
            let h = x[i + 1] - x[i], t = (v - x[i]) / h, t2 = t * t, t3 = t2 * t
            return y[i] * (2 * t3 - 3 * t2 + 1) + h * m[i] * (t3 - 2 * t2 + t) + y[i + 1] * (3 * t2 - 2 * t3) + h * m[i + 1] * (t3 - t2)
        }
    }

    /// Distance to a rounded cross-section with half width w and depths f (front), b (back).
    static func section(_ x: Float, _ z: Float, _ w: Float, _ f: Float, _ b: Float, _ n: Float = 2.3) -> Float {
        let L = hypotf(x, z)
        guard L > 1e-4 else { return -min(w, f, b) }
        let k = powf(powf(abs(x) / w, n) + powf(abs(z) / (z > 0 ? f : b), n), 1 / n)
        return (L - L / k) * 0.94
    }

    private static let hem: Float = 0.850
    private static let chestW = Profile([(0.84, 0.190), (0.88, 0.190), (0.90, 0.197), (0.96, 0.200), (1.08, 0.188), (1.22, 0.194), (1.34, 0.196), (1.42, 0.186), (1.48, 0.158), (1.54, 0.115), (1.60, 0.08)])
    private static let chestF = Profile([(0.84, 0.130), (0.88, 0.130), (0.90, 0.136), (0.96, 0.139), (1.08, 0.128), (1.22, 0.128), (1.34, 0.127), (1.42, 0.121), (1.48, 0.106), (1.54, 0.08), (1.60, 0.05)])
    private static let chestB = Profile([(0.84, 0.150), (0.88, 0.149), (0.90, 0.154), (0.96, 0.150), (1.08, 0.126), (1.22, 0.138), (1.34, 0.150), (1.42, 0.150), (1.48, 0.142), (1.54, 0.12), (1.60, 0.09)])
    private static let sleeveR = Profile([(-0.06, 0.070), (0, 0.071), (0.08, 0.069), (0.20, 0.062), (0.30, 0.060), (0.40, 0.056), (0.48, 0.050), (0.512, 0.043), (0.525, 0.0385), (0.56, 0.037)])
    private static let sleeveEnd: Float = 0.556
    private static let zip: Float = 0.014

    private static func torso(_ p: V3) -> Float { section(p.x, p.z, chestW(p.y), chestF(p.y), chestB(p.y), 2.4) }

    /// Along the sleeve from the shoulder joint, and distance from its axis.
    private static func sleeve(_ p: V3) -> (t: Float, d: Float) {
        let q = V3(abs(p.x), p.y, p.z) - Frame.shoulder, t = simd_dot(q, Frame.arm)
        return (t, simd_length(q - Frame.arm * max(t, -0.015)))
    }

    private static func jacket(_ p: V3, _ bust: Bust?) -> Float {
        let body = torso(p)
        var d = smax(body, hem - p.y, 0.012)
        if p.y < hem + 0.06 { d = smax(d, -max(body + 0.014, p.y - (hem + 0.035)), 0.008) }
        // Shoulder line from the neck to the sleeve.
        let a = V3(0.05, 1.490, -0.012), b = V3(0.165, 1.462, -0.010), m = V3(abs(p.x), p.y, p.z)
        let u = max(0, min(1, simd_dot(m - a, b - a) / simd_length_squared(b - a)))
        d = smin(d, simd_distance(m, mix(a, b, u)) - 0.062, 0.06)
        let (t, away) = sleeve(p)
        if t > -0.12 {
            var s = away - sleeveR(t)
            if t > sleeveEnd - 0.05 { s = smax(smax(s, t - sleeveEnd, 0.006), -max(away - sleeveR(t) + 0.009, sleeveEnd - 0.03 - t), 0.006) }
            d = smin(d, s, 0.045)
        }
        if let bust, p.y > 1.34 {
            let below = bust.cut(p) - p.y, w = 1 - ramp(0, 0.11, below)
            if w > 0 { d = mix(d, bust.distance(p) - mix(-0.005, 0.0015, ramp(-0.022, 0.0, below)), w) }
        }
        return d
    }

    private static let legX = Profile([(0.085, 0.097), (0.50, 0.093), (0.93, 0.087)])
    private static let legZ = Profile([(0.085, -0.010), (0.30, -0.012), (0.50, 0.004), (0.93, -0.004)])
    private static let legW = Profile([(0.03, 0.059), (0.15, 0.058), (0.30, 0.062), (0.40, 0.065), (0.50, 0.066), (0.62, 0.072), (0.75, 0.081), (0.84, 0.085), (0.90, 0.078)])
    private static let legF = Profile([(0.03, 0.064), (0.15, 0.057), (0.30, 0.057), (0.40, 0.062), (0.50, 0.068), (0.62, 0.078), (0.75, 0.088), (0.84, 0.092), (0.90, 0.084)])
    private static let legB = Profile([(0.03, 0.064), (0.15, 0.064), (0.30, 0.071), (0.40, 0.071), (0.50, 0.066), (0.62, 0.077), (0.75, 0.093), (0.84, 0.108), (0.90, 0.100)])

    private static func trousers(_ p: V3) -> Float {
        let y = p.y, x = abs(p.x)
        let leg = section(x - legX(y), p.z - legZ(y), legW(y), legF(y), legB(y), 2.1)
        let edge: Float = 0.043 + 0.30 * p.z
        var d = smax(smax(leg, edge - y, 0.006), -max(leg + 0.010, y - edge - 0.03), 0.007)
        d = smax(d, y - 0.93, 0.02)
        let hips = smax(section(p.x, p.z, 0.160, 0.100, 0.118, 2.4), 0.835 - y - 0.1 * abs(p.z), 0.05)
        d = smin(d, smax(hips, y - 1.0, 0.01), 0.03)
        return d
    }

    private static let shoeW = Profile([(-0.089, 0.006), (-0.083, 0.021), (-0.068, 0.031), (-0.03, 0.0350), (0.03, 0.0365), (0.08, 0.0455), (0.12, 0.0495), (0.155, 0.0460), (0.182, 0.034), (0.198, 0.019), (0.206, 0.004)])
    private static let shoeC = Profile([(-0.089, 0), (0.04, -0.001), (0.12, 0.003), (0.17, -0.004), (0.206, -0.010)])
    private static let shoeH = Profile([(-0.089, 0.082), (-0.05, 0.100), (0.015, 0.100), (0.05, 0.088), (0.08, 0.073), (0.11, 0.061), (0.15, 0.053), (0.18, 0.046), (0.206, 0.034)])

    // Left shoe, about the foot joint's place on the ground.
    private static func shoe(_ p: V3) -> Float {
        let x = p.x - shoeC(p.z), y = p.y, w = shoeW(p.z)
        let ends = max(p.z - 0.206, -0.089 - p.z)
        let floor = powf(max(0, p.z - 0.14), 2) * 3
        let sole = smax(smax(max(abs(x) - w - 0.0025, ends), y - 0.027, 0.004), floor - y, 0.004)
        let upper = smax(max(abs(x) - w + 0.0015 + max(0, y - 0.03) * 0.13, ends + 0.003 + max(0, y - 0.03) * 0.15), y - shoeH(p.z) + 7 * x * x, 0.020)
        return min(sole, max(upper, floor - y)) * 0.8
    }

    // Left hand about the wrist: d along the arm toward the fingertips, f toward the thumb, n out of the back.
    private static let handN = simd_cross(Frame.arm, V3(0, 0, -1))
    private struct Bone { var a: V3, b: V3, ra: Float, rb: Float }
    private static let digits: [[Bone]] = {
        var out = [[Bone]]()
        let base: [(f: Float, d: Float, l: [Float], r: Float, curl: [Float], fan: Float)] = [
            (0.0290, 0.090, [0.042, 0.025, 0.021], 0.0092, [17, 24, 15], 3), (0.0095, 0.093, [0.046, 0.029, 0.022], 0.0094, [21, 28, 17], 0.5),
            (-0.0105, 0.090, [0.042, 0.027, 0.022], 0.0088, [25, 31, 19], -2), (-0.0290, 0.083, [0.033, 0.020, 0.019], 0.0077, [28, 32, 20], -5)]
        for g in base {
            var p = V3(g.d, g.f, -0.001), a: Float = 0, bones = [Bone]()
            for k in 0..<3 {
                a += g.curl[k] * .pi / 180
                let s = tanf(g.fan * .pi / 180), dir = simd_normalize(V3(cosf(a), s, -sinf(a)))
                let q = p + dir * g.l[k], taper: [Float] = [1.02, 0.95, 0.88, 0.78]
                bones.append(Bone(a: p, b: q, ra: g.r * taper[k], rb: g.r * taper[k + 1]))
                p = q
            }
            out.append(bones)
        }
        let t = V3(0.020, 0.024, -0.006), a = t + simd_normalize(V3(0.72, 0.60, -0.34)) * 0.046
        let b = a + simd_normalize(V3(0.90, 0.22, -0.34)) * 0.033, c = b + simd_normalize(V3(0.96, 0.04, -0.26)) * 0.025
        out.append([Bone(a: t, b: a, ra: 0.0150, rb: 0.0118), Bone(a: a, b: b, ra: 0.0112, rb: 0.0098), Bone(a: b, b: c, ra: 0.0100, rb: 0.0082)])
        return out
    }()

    private static func hand(_ q: V3) -> Float {        // q = (d, f, n)
        func bone(_ b: Bone) -> Float {
            let ab = b.b - b.a, u = max(0, min(1, simd_dot(q - b.a, ab) / simd_length_squared(ab)))
            return simd_distance(q, b.a + ab * u) - mix(b.ra, b.rb, u)
        }
        // Palm: narrower at the wrist, cupped, with the thumb's and little finger's pads.
        let w = mix(0.026, 0.0365, ramp(-0.005, 0.06, q.x)), h = mix(0.0145, 0.0095, ramp(0, 0.09, q.x))
        let e = abs(V3(q.x - 0.047, q.y - 0.0005, q.z + 0.002)) - V3(0.044, w - 0.009, h)
        var d = simd_length(simd_max(e, .zero)) + min(max(e.x, max(e.y, e.z)), 0) - 0.0085
        let arm = hypotf(q.y / 1.30, q.z) - mix(0.0215, 0.0200, ramp(-0.05, 0.0, q.x))
        d = smin(d, smax(arm, abs(q.x + 0.03) - 0.045, 0.01), 0.022)
        d = smin(d, simd_length((q - V3(0.036, 0.020, -0.012)) / V3(1.9, 1.1, 1)) - 0.0135, 0.014)
        d = smin(d, simd_length((q - V3(0.045, -0.024, -0.010)) / V3(2.4, 1, 1)) - 0.0115, 0.012)
        var fingers: Float = 1
        for (i, f) in digits.enumerated() {
            var g: Float = 1
            for b in f { g = smin(g, bone(b), 0.0025) }
            // Knuckles.
            if i < 4 { g = smin(g, simd_length(q - f[0].a - V3(0.0, 0, 0.0035)) - f[0].ra * 0.92, 0.004) }
            fingers = i < 4 ? smin(fingers, g, 0.0015) : fingers
            if i == 4 { d = smin(d, g, 0.012) }
        }
        return smin(d, fingers, 0.007)
    }
    private static func toHand(_ p: V3) -> V3 {
        let q = p - (Frame.shoulder + Frame.arm * (Frame.upperArm + Frame.forearm))
        return V3(simd_dot(q, Frame.arm), q.z, simd_dot(q, handN))
    }

    // MARK: folds

    /// Rounded creases: sharp valleys between soft ridges, -1...1.
    private static func crease(_ p: V3) -> Float {
        let n = noise(p) + 0.45 * noise(p * 2.1 + 7.3)
        return 2.3 * powf(abs(n) + 0.015, 0.62) - 1.15
    }

    private static func jacketFolds(_ p: V3, _ bust: Bust?) -> (Float, bend: Float) {
        let side: Float = p.x > 0 ? 1 : -1
        let (t, _) = sleeve(p)
        let q = V3(abs(p.x), p.y, p.z) - Frame.shoulder - Frame.arm * t
        let inArm = ramp(0.02, 0.10, t) * ramp(-0.03, 0.03, torso(p) - 0.01)
        let round = atan2f(q.z, simd_dot(q, V3(0.866, 0.5, 0)))     // around the sleeve, 0 outside, + front
        var d: Float = 0, b: Float = 0
        if inArm > 0 {
            let c = V3(cosf(round), sinf(round), 0)
            let elbow = expf(-powf((t - 0.30) / 0.075, 2)), cuff = ramp(0.36, 0.46, t) * (1 - ramp(0.500, 0.515, t))
            d += 0.0060 * elbow * crease(V3(c.x * 1.1, c.y * 1.1 + side * 5, t * 27))
            d += 0.0066 * cuff * crease(V3(c.x * 0.9 + 3, c.y * 0.9 + side * 9, t * 34))
            d += 0.0062 * (1 - ramp(0.42, 0.5, t)) * crease(V3(c.x * 1.3 + t * 3, c.y * 1.3 + side * 2, t * 8 + c.y * 1.4))
            b = 0.0065 * elbow * ramp(-0.2, 0.7, c.y) * crease(V3(c.x * 0.7 + 11, side * 3, t * 38 + c.x))
            if t > 0.515 { d += 0.0010 * sinf(round * 34) }
            d *= inArm; b *= inArm
        }
        let body = 1 - inArm, a = atan2f(p.x, p.z), c = V3(sinf(a), 0, cosf(a))
        if body > 0 {
            var e: Float = 0
            let waist = ramp(0.878, 0.90, p.y) * (1 - ramp(0.94, 1.06, p.y))
            e += 0.0085 * waist * crease(V3(c.x * 1.7, p.y * 21 + c.x * 0.8, c.z * 1.7))
            e += 0.0056 * ramp(0.90, 0.98, p.y) * crease(V3(c.x * 2.1 + p.y * 1.2, p.y * 5.2 + abs(c.x) * 2.4, c.z * 2.1 + 4))
            // Pull lines running from the armpits.
            let pit = V3(abs(p.x), p.y, p.z) - V3(0.20, 1.33, p.z > 0 ? 0.07 : -0.08), l = simd_length(pit)
            e += 0.0065 * expf(-l * l / 0.012) * crease(V3(atan2f(pit.y, pit.x) * 2.6 + side * 2, l * 5, p.z > 0 ? 3 : 8))
            if p.y < 0.882 { e = 0.0010 * sinf(a * 110) }
            // The zip and its placket, and the pocket openings.
            let z = abs(p.x - zip)
            if p.z > 0 {
                let on = ramp(0.86, 0.87, p.y)
                e = e * mix(0.35, 1, ramp(0.012, 0.05, z)) + on * (0.0022 * (1 - ramp(0.017, 0.021, z)) - 0.0042 * (1 - ramp(0.002, 0.005, z)))
                let m = pocket(p)
                e -= 0.0040 * (1 - ramp(0.0015, 0.0045, m.away)) * m.on
                e += 0.0022 * (1 - ramp(0.010, 0.014, m.away)) * m.on
            }
            // Panels: a yoke seam across the chest and back.
            e -= 0.0024 * (1 - ramp(0.0015, 0.0045, abs(p.y - yoke(p)))) * (1 - ramp(0.17, 0.18, abs(p.x))) * ramp(0.03, 0.05, z + (p.z < 0 ? 1 : 0))
            d += e * body
        }
        // Nothing rises where the scan takes over.
        if let bust { let k = ramp(0.012, 0.07, bust.cut(p) - p.y); d *= k; b *= k }
        return (d, b)
    }
    private static func pocket(_ p: V3) -> (away: Float, on: Float) {
        let a = V3(0.098, 1.105, 0), b = V3(0.142, 0.975, 0), q = V3(abs(p.x), p.y, 0)
        let u = max(0, min(1, simd_dot(q - a, b - a) / simd_length_squared(b - a)))
        return (simd_distance(q, mix(a, b, u)), p.z > 0 ? 1 : 0)
    }
    private static func yoke(_ p: V3) -> Float { p.z > 0 ? 1.335 : 1.36 }

    private static func trouserFolds(_ p: V3) -> (Float, bend: Float) {
        let side: Float = p.x > 0 ? 1 : -1, a = atan2f(abs(p.x) - legX(p.y), p.z - legZ(p.y)), c = V3(sinf(a), 0, cosf(a))
        let knee = expf(-powf((p.y - 0.50) / 0.07, 2)), stack = 1 - ramp(0.10, 0.24, p.y)
        var d = 0.0050 * knee * crease(V3(c.x * 1.2 + side * 3, p.y * 24 + c.x, c.z * 1.2))
        d += 0.0070 * stack * ramp(0.035, 0.07, p.y) * crease(V3(c.x * 1.0 + side * 6, p.y * 25 + c.z * 1.3, c.z * 1.0))
        d += 0.0036 * crease(V3(c.x * 1.8 + side * 4, p.y * 5 + c.x * 1.2, c.z * 1.8))
        // Folds fanning out from the crotch.
        let q = V3(abs(p.x), p.y - 0.85, 0), l = simd_length(q)
        if p.z > 0 { d += 0.0045 * expf(-l * l / 0.012) * crease(V3(atan2f(q.y, q.x) * 3.2 + side, l * 4, 2)) }
        // Outer seam.
        d -= 0.0020 * (1 - ramp(0.0015, 0.004, abs(a - .pi / 2) * 0.07)) * ramp(0.05, 0.09, p.y)
        let b = 0.0085 * knee * ramp(0.1, 0.8, -c.z) * crease(V3(c.x * 0.8 + side * 7, p.y * 32, c.z * 0.8))
        return (d, b)
    }

    // MARK: joints

    private static func pack(_ list: [(Joint, Float)]) -> Skin {
        var top = list.filter { $0.1 > 0.002 }.sorted { $0.1 > $1.1 }
        if top.count > 4 { top.removeLast(top.count - 4) }
        var s = Skin(joint: .zero, weight: .zero)
        let sum = top.map(\.1).reduce(0, +)
        for (i, e) in top.enumerated() { s.joint[i] = UInt8(e.0.rawValue); s.weight[i] = e.1 / sum }
        return s
    }
    private static func side(_ left: Joint, _ right: Joint, _ p: V3) -> Joint { p.x >= 0 ? left : right }

    private static func jacketSkin(_ p: V3, _ bust: Bust?) -> Skin {
        let (t, away) = sleeve(p)
        let free = bust.map { ramp(0.0, 0.07, $0.cut(p) - p.y) } ?? 1
        let on = smoothstep((torso(p) - (away - sleeveR(t)) + 0.015) / 0.05)
        let arm = on * ramp(-0.05, 0.075, t) * free
        let fore = ramp(0.245, 0.355, t), hand = 0.7 * ramp(0.525, 0.57, t)
        let rest = 1 - arm, y = p.y
        let clav = 0.6 * ramp(0.06, 0.16, abs(p.x)) * ramp(1.30, 1.45, y) * free
        let thigh = mix(0.34, 0.66, ramp(-0.02, 0.07, p.z)) * (1 - ramp(0.85, 1.00, y)) * ramp(0.01, 0.09, abs(p.x))
        let chest = ramp(1.10, 1.28, y), hips = 1 - ramp(0.98, 1.12, y), spine = max(0, 1 - chest - hips)
        let trunk = rest * (1 - clav) * (1 - thigh)
        return pack([(.hips, trunk * hips), (.spine, trunk * spine), (.chest, trunk * chest), (side(.clavicleL, .clavicleR, p), rest * clav),
                     (side(.armL, .armR, p), arm * (1 - fore)), (side(.foreL, .foreR, p), arm * fore * (1 - hand)),
                     (side(.handL, .handR, p), arm * fore * hand), (side(.thighL, .thighR, p), rest * thigh)])
    }
    private static func trouserSkin(_ p: V3) -> Skin {
        let hips = ramp(0.80, 0.965, p.y), shin = 1 - ramp(0.445, 0.565, p.y), l = ramp(-0.025, 0.025, p.x), foot = 0.25 * (1 - ramp(0.04, 0.12, p.y))
        return pack([(.hips, hips), (.thighL, (1 - hips) * (1 - shin) * l), (.thighR, (1 - hips) * (1 - shin) * (1 - l)),
                     (.shinL, (1 - hips) * shin * l * (1 - foot)), (.shinR, (1 - hips) * shin * (1 - l) * (1 - foot)),
                     (side(.footL, .footR, p), shin * foot)])
    }

    // MARK: assembly

    private struct Point { var p: V3, skin: Skin, color: V3, kind: Kind, rise: Float, relief: Float, bend: Float, which: Int8 }

    private mutating func add(_ shell: Shell, mirrored: Bool = false, _ make: (V3) -> Point) {
        let n = shell.points.count, start = UInt32(points.count)
        func normalsOf(_ p: [V3]) -> [V3] {
            var s = [V3](repeating: .zero, count: n)
            for f in shell.faces {
                let a = p[Int(f.x)], c = simd_cross(p[Int(f.y)] - a, p[Int(f.z)] - a)
                s[Int(f.x)] += c; s[Int(f.y)] += c; s[Int(f.z)] += c
            }
            return s.map { simd_normalize($0 + V3(0, 1e-12, 0)) }
        }
        let flip = V3(mirrored ? -1 : 1, 1, 1), first = normalsOf(shell.points)
        var made = [Point?](repeating: nil, count: n)
        made.withUnsafeMutableBufferPointer { M in
            let M = M
            Shell.parallel(n) { for i in $0 { M[i] = make(shell.points[i] * flip) } }
        }
        let moved = (0..<n).map { shell.points[$0] + first[$0] * made[$0]!.rise }
        let final = normalsOf(moved)
        for i in 0..<n {
            let m = made[i]!
            points.append(moved[i] * flip); normals.append(final[i] * flip)
            skins.append(m.skin); colors.append(m.color); kinds.append(m.kind.rawValue); relief.append(m.relief); bend.append((m.which, m.bend))
        }
        for f in shell.faces { faces.append(mirrored ? SIMD3(f.x, f.z, f.y) &+ start : f &+ start) }
    }

    init(bust: Bust?) {
        let cloth = bust?.cloth ?? V3(0.16, 0.27, 0.30), skin = (bust?.skin ?? V3(0.45, 0.25, 0.18)) * V3(0.62, 0.82, 0.80)
        var parts = [Shell?](repeating: nil, count: 4)
        parts.withUnsafeMutableBufferPointer { P in
            let P = P
            DispatchQueue.concurrentPerform(iterations: 4) { k in
                switch k {
                case 0:
                    var s = Shell(lo: V3(-0.53, 0.83, -0.34), hi: V3(0.53, 1.66, 0.22), step: 0.0042) { Self.jacket($0, bust) }
                    if let bust { s.keep { $0.y < bust.cut($0) + mix(0.026, 0.004, ramp(0.25, 0.6, bust.open($0))) } } else { s.keep { $0.y < 1.55 } }
                    P[k] = s
                case 1: P[k] = Shell(lo: V3(-0.21, 0.0, -0.16), hi: V3(0.21, 1.03, 0.14), step: 0.0048) { Self.trousers($0) }
                case 2: P[k] = Shell(lo: V3(-0.07, -0.01, -0.10), hi: V3(0.07, 0.12, 0.22), step: 0.003) { Self.shoe($0) }
                default:
                    let w = Frame.shoulder + Frame.arm * (Frame.upperArm + Frame.forearm)
                    P[k] = Shell(lo: w + V3(-0.07, -0.21, -0.06), hi: w + V3(0.14, 0.08, 0.09), step: 0.0021) { Self.hand(Self.toHand($0)) }
                }
            }
        }
        add(parts[0]!) { p in
            let (rise, bend) = Self.jacketFolds(p, bust)
            var c = cloth, kind = Kind.jacket
            if p.y < 0.90, abs(p.x) < 0.26 { c *= mix(0.62, 1, ramp(0.878, 0.886, p.y)) }
            let t = Self.sleeve(p).t
            // Ribbed cuffs are marked for the shader, which draws the other sharp edges itself.
            if t > 0.40, abs(p.x) > 0.3 { kind = .cuff }
            if let bust {
                let below = bust.cut(p) - p.y, w = 1 - ramp(0.0, 0.17, below)
                if w > 0 { c = mix(c, bust.tint(p), w) }
            }
            return Point(p: p, skin: Self.jacketSkin(p, bust), color: c, kind: kind, rise: rise, relief: max(-1, min(1, rise / 0.006)), bend: bend, which: p.x > 0 ? 0 : 1)
        }
        let denim = V3(0.050, 0.052, 0.058)
        add(parts[1]!) { p in
            let (rise, bend) = Self.trouserFolds(p)
            // Worn paler on the thighs and knees.
            let worn = 0.55 * expf(-powf((p.y - 0.70) / 0.16, 2)) * ramp(0.02, 0.09, p.z) + 0.35 * expf(-powf((p.y - 0.49) / 0.05, 2)) * ramp(0.03, 0.08, p.z)
            return Point(p: p, skin: Self.trouserSkin(p), color: denim * (1 + worn), kind: .trousers, rise: rise, relief: max(-1, min(1, rise / 0.006)), bend: bend, which: p.x > 0 ? 2 : 3)
        }
        let leather = V3(0.150, 0.080, 0.042)
        for right in [false, true] {
            let at = V3(right ? -Frame.foot.x : Frame.foot.x, 0, Frame.foot.z)
            var s = parts[2]!
            for i in s.points.indices { s.points[i] += V3(Frame.foot.x, 0, Frame.foot.z) }
            add(s, mirrored: right) { p in
                let q = V3(abs(p.x) - Frame.foot.x, p.y, p.z - at.z), sole = q.y < 0.0275
                var c = leather, rise: Float = 0
                if !sole {
                    // Laces over a darker tongue, and a toe cap seam.
                    let x = q.x - Self.shoeC(q.z), wide: Float = 0.017
                    if q.z > 0.02, q.z < 0.105, abs(x) < wide + 0.004, q.y > 0.05 {
                        let wave = sinf((q.z + abs(x) * 0.25) * 2 * .pi / 0.0145)
                        if abs(x) < wide { c = wave > 0 ? V3(0.42, 0.38, 0.32) : leather * 0.45; rise = 0.0011 * wave }
                    }
                    if abs(q.z - 0.137 + x * x * 9) < 0.002 { c = leather * 0.5; rise = -0.0008 }
                }
                let toe = ramp(0.098, 0.140, q.z)
                let skin = Self.pack([(right ? .footR : .footL, 1 - toe), (right ? .toeR : .toeL, toe)])
                return Point(p: p, skin: skin, color: c, kind: .shoe, rise: rise, relief: 0, bend: 0, which: -1)
            }
            var h = parts[3]!
            h.keep { Self.toHand($0).x > -0.045 }
            add(h, mirrored: right) { p in
                let q = Self.toHand(V3(abs(p.x), p.y, p.z))
                let fingers = ramp(0.082, 0.106, q.x) * (1 - ramp(0.041, 0.049, q.y))
                // Pinker knuckles and fingertips, paler nails.
                var red: Float = 0, nail = false
                for (i, d) in Self.digits.enumerated() {
                    for b in d { red = max(red, expf(-simd_distance_squared(q, b.a) / 0.00012) * (i < 4 ? 1 : 0.6)) }
                    let tip = d[2], dir = simd_normalize(tip.b - tip.a), v = q - tip.b
                    red = max(red, 0.8 * expf(-simd_length_squared(v) / 0.00016))
                    let back = i < 4 ? simd_normalize(simd_cross(simd_cross(dir, V3(0, 0, 1)), dir)) : simd_normalize(simd_cross(simd_cross(dir, V3(0, 0.75, 0.65)), dir))
                    let along = simd_dot(v, dir), across = simd_length(v - dir * along - back * simd_dot(v, back))
                    if simd_dot(v, back) > tip.rb * 0.55, along > -0.008, along < 0.0065, across < tip.rb * 0.62 { nail = true }
                }
                var c = skin * mix(V3(repeating: 0.92), V3(1.0, 0.76, 0.72), 0.55 * red)
                if nail { c = mix(skin, V3(0.62, 0.42, 0.36), 0.5) }
                let s = Self.pack([(right ? .handR : .handL, 1 - fingers), (right ? .fingersR : .fingersL, fingers)])
                return Point(p: p, skin: s, color: c, kind: .skin, rise: 0, relief: nail ? 0.2 : 0, bend: 0, which: -1)
            }
        }
    }
}
