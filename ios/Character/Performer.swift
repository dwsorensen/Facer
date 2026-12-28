import Foundation
import simd

/// The face over time: mouth shapes from a voice, and the small motions that make a head look
/// alive (blinks, eye darts, head sway, nods and brows on stressed syllables).
struct Performer {
    /// One mouth shape, in face millimetres: how far the jaw drops, how each lip and the corners move.
    struct Shape {
        var jaw: Float = 0, upper: SIMD2<Float> = .zero, lower: SIMD2<Float> = .zero   // lips: (up, out)
        var corner = SIMD3<Float>.zero                                                  // (outward, up, forward)
        var tongue = SIMD2<Float>.zero                                                  // (raise, forward)
    }
    // Order of SpeechTrack.Viseme.
    static let shapes: [Shape] = [
        Shape(),                                                                                            // silence
        Shape(jaw: 2.5, upper: [0, -0.3], lower: [0, -0.3]),                                                // p b m
        Shape(jaw: 4.5, upper: [1.5, 0.2], lower: [2.7, -2.4], corner: [0.8, 0.2, 0]),                       // f v
        Shape(jaw: 6, upper: [0.4, 0], lower: [-0.8, 0], corner: [0.3, 0, 0], tongue: [0.45, 1]),            // th
        Shape(jaw: 4.6, upper: [0.7, 0], lower: [-0.7, 0], corner: [0.6, 0, 0], tongue: [0.9, 0.1]),           // t d n l
        Shape(jaw: 6, upper: [0.6, 0], lower: [-0.6, 0], corner: [0.3, 0, 0], tongue: [0.1, 0]),           // k g
        Shape(jaw: 4, upper: [1.7, 3.0], lower: [-2.0, 3.0], corner: [-6.5, 0, 2], tongue: [0.5, 0]),        // ch sh
        Shape(jaw: 2.4, upper: [0.8, -0.2], lower: [-2.0, 0], corner: [2.2, 0.3, -0.6], tongue: [0.5, 0.1]), // s z
        Shape(jaw: 6, upper: [0.6, 1.9], lower: [-0.6, 1.9], corner: [-5.0, 0, 1.4], tongue: [0.5, 0]),      // r
        Shape(jaw: 16.5, upper: [1.3, 0.3], lower: [-0.8, 0.4], corner: [-2.8, -0.6, 0.4]),                      // ah (father)
        Shape(jaw: 12, upper: [1.0, 0], lower: [-1.3, 0], corner: [2.0, 0.3, -0.6], tongue: [0.1, 0]),     // eh, a (cat)
        Shape(jaw: 5, upper: [1.1, -0.5], lower: [-1.5, -0.3], corner: [3.6, 0.7, -1.2], tongue: [0.35, 0]), // ee, ih
        Shape(jaw: 12.5, upper: [0.8, 3.0], lower: [-0.2, 3.0], corner: [-8.5, 0, 2.6]),                       // aw, oh
        Shape(jaw: 6.5, upper: [-0.7, 5.2], lower: [1.3, 5.2], corner: [-13, 0, 4.2]),                        // oo, w
        Shape(jaw: 9, upper: [0.6, 0.2], lower: [-0.5, 0.2], corner: [-1.5, 0, 0]),                                                    // uh (cup)
    ]

    private static let rate = 100.0
    // Per frame: jaw, upper 2, lower 2, corner 3, tongue 2, seal.
    private var mouth: [[Float]] = []
    private var talking: [Float] = [], accent: [Float] = []
    private var blinks: [Double] = []
    private var darts: [(t: Double, to: SIMD2<Float>)] = []
    let duration: Double

    /// Idle: nothing said, just alive.
    init(idle duration: Double) {
        self.duration = duration
        schedule(pauses: [])
    }

    init(_ track: SpeechTrack) {
        duration = track.duration
        let n = track.frames, V = SpeechTrack.count
        func smooth(_ a: [Float], _ sigma: Float) -> [Float] {
            let r = Int(3 * sigma), k = (-r...r).map { exp(-0.5 * pow(Float($0) / sigma, 2)) }, s = k.reduce(0, +)
            return a.indices.map { i in
                var v: Float = 0
                for j in -r...r { v += k[j + r] * a[min(a.count - 1, max(0, i + j))] }
                return v / s
            }
        }
        func lead(_ a: [Float], _ n: Int) -> [Float] { a.indices.map { a[min(a.count - 1, $0 + n)] } }
        // Settle flicker between look-alike shapes, then favour the likely ones.
        var p = [[Float]](repeating: [], count: V)
        for v in 0..<V { p[v] = smooth((0..<n).map { track.shapes[$0 * V + v] }, 1.6) }
        for i in 0..<n {
            var s: Float = 0
            for v in 0..<V { p[v][i] = pow(p[v][i], 2.2); s += p[v][i] }
            for v in 0..<V { p[v][i] /= max(s, 1e-6) }
        }
        let slow = smooth(track.level, 12), phrase = smooth(track.level, 110)
        let silent = p[0]
        talking = smooth(silent.map { 1 - $0 }, 14)
        accent = zip(slow, phrase).map { min(1, max(0, ($0 - $1 - 0.06) / 0.22)) }
        func channel(_ f: (Shape) -> Float) -> [Float] {
            (0..<n).map { i in var s: Float = 0; for v in 0..<V { s += p[v][i] * f(Self.shapes[v]) }; return s }
        }
        // Louder syllables open wider. The heavy jaw moves more slowly than the lips.
        let raw = channel { $0.jaw }
        let jaw = smooth(raw.indices.map { raw[$0] * (0.66 + 0.70 * slow[$0]) }, 3.0)
        let lips = [channel { $0.upper.x }, channel { $0.upper.y }, channel { $0.lower.x }, channel { $0.lower.y },
                    channel { $0.corner.x }, channel { $0.corner.y }, channel { $0.corner.z }].map { smooth($0, 2.3) }
        let tongue = [channel { $0.tongue.x }, channel { $0.tongue.y }].map { smooth($0, 2.5) }
        // Closures are brief, so hold each one long enough to be seen.
        var seal = p[SpeechTrack.Viseme.pp.rawValue].map { smoothstep(($0 - 0.28) / 0.35) }
        seal = seal.indices.map { i in seal[max(0, i - 2)...min(n - 1, i + 2)].max()! }
        // At rest the lips meet too.
        let rest = smooth(silent, 7).map { smoothstep(($0 - 0.55) / 0.4) }
        seal = zip(smooth(seal, 1.5), rest).map { max($0, $1) }
        // The mouth gets there a little before the sound, and opens for a breath before a phrase.
        var all = [lead(jaw, 4)] + lips.map { lead($0, 5) } + tongue.map { lead($0, 3) } + [lead(seal, 2)]
        var pauses = [Double](), quiet = 0
        for i in 0..<n {
            if silent[i] > 0.6 { quiet += 1; if quiet == 12 { pauses.append(Double(i) / Self.rate) } }
            else {
                if quiet > 45 {
                    for j in max(0, i - 34)..<i {
                        let w = sin(Float(j - i + 34) / 34 * .pi)
                        all[0][j] += 3.2 * w; all[1][j] += 0.5 * w
                        all[10][j] *= 1 - min(1, w * 1.6)
                    }
                }
                quiet = 0
            }
        }
        mouth = all
        schedule(pauses: pauses)
    }

    private static func hash(_ n: Int, _ seed: Int) -> Float {
        var h = UInt32(truncatingIfNeeded: n &* 374761393 &+ seed &* 668265263)
        h = (h ^ (h >> 13)) &* 1274126177
        return Float((h ^ (h >> 16)) & 0xffff) / 65535
    }
    /// Smooth noise, -1...1, wandering at about f per second.
    private static func drift(_ t: Double, _ f: Double, _ seed: Int) -> Float {
        let x = t * f, i = Int(floor(x)), u = smoothstep(Float(x - floor(x)))
        return (hash(i, seed) * (1 - u) + hash(i + 1, seed) * u) * 2 - 1
    }

    private mutating func schedule(pauses: [Double]) {
        // Blink every few seconds, and often at the end of a phrase.
        var t = 0.9, k = 0
        while t < duration + 6 { blinks.append(t); t += 2.2 + 3.6 * Double(Self.hash(k, 1)); k += 1 }
        for (i, p) in pauses.enumerated() where Self.hash(i, 2) < 0.65 { blinks.append(p) }
        blinks.sort()
        blinks = blinks.reduce(into: []) { if $1 - ($0.last ?? -9) > 0.9 { $0.append($1) } }
        // Eyes rest on the viewer, dart about their face, and now and then glance away.
        t = 0.4; k = 0
        while t < duration + 6 {
            let away = Self.hash(k, 3) < 0.13
            let size: Float = away ? 0.17 : 0.030
            darts.append((t, SIMD2(Self.hash(k, 4) * 2 - 1, (Self.hash(k, 5) * 2 - 1) * 0.55) * size))
            t += away ? 0.7 : 0.5 + 1.7 * Double(Self.hash(k, 6))
            k += 1
        }
    }

    func state(at t: Double, strength: Float = 1, warmth: Float = 0.12) -> FaceState {
        var s = FaceState()
        let x = min(max(t * Self.rate, 0), Double(max(0, (mouth.first?.count ?? 1) - 1)))
        func at(_ a: [Float]) -> Float {
            guard a.count > 1 else { return 0 }
            let i = min(Int(x), a.count - 2), f = Float(x - Double(i))
            return a[i] * (1 - f) + a[i + 1] * f
        }
        let speaking = at(talking), stress = at(accent)
        if !mouth.isEmpty {
            let c = mouth.map(at)
            s.handles = Self.handles(jaw: c[0] * strength, upper: SIMD2(c[1], c[2]) * strength, lower: SIMD2(c[3], c[4]) * strength,
                                     corner: SIMD3(c[5], c[6], c[7]) * strength)
            // Cheeks lift as the mouth spreads.
            for h in [FaceHandle.cheekLeft, .cheekRight] { s.handles[h.rawValue].y += max(0, c[5]) * 0.35 * strength }
            s.tongue = simd_clamp(SIMD2(c[8], c[9]), .zero, SIMD2(1, 1))
            s.seal = min(1, max(0, c[10]))
        } else { s.seal = 1 }
        func add(_ h: FaceHandle, _ d: SIMD3<Float>) { s.handles[h.rawValue] += d }
        // Nobody speaks perfectly evenly: one corner leads the other a little.
        let lean = 0.35 * speaking
        add(.mouthLeft, SIMD3(0.2, 0.9, 0) * lean); add(.mouthRight, SIMD3(0, -0.3, 0) * lean)
        for (k, v) in Expression.smile.handles().enumerated() where k != FaceHandle.lidLeft.rawValue && k != FaceHandle.lidRight.rawValue {
            s.handles[k] += v * warmth
        }
        // Brows: up on stressed syllables, plus slow drift.
        let brow = 2.6 * stress + 0.7 * Self.drift(t, 0.5, 20) * (0.4 + speaking)
        for (inner, outer, k) in [(FaceHandle.browInnerLeft, FaceHandle.browOuterLeft, Float(1)), (.browInnerRight, .browOuterRight, 0.85)] {
            add(inner, SIMD3(0, brow * k, 0)); add(outer, SIMD3(0, brow * 0.8 * k, 0))
        }
        // Head: slow sway, and a small nod into each stressed syllable.
        let sway = 0.45 + 0.55 * speaking, deg = Float.pi / 180
        s.head = SIMD3(2.6 * Self.drift(t, 0.45, 11) + 0.9 * Self.drift(t, 1.3, 12) + 3.4 * stress,
                       5.2 * Self.drift(t, 0.33, 13) + 0.9 * Self.drift(t, 1.1, 14),
                       2.9 * Self.drift(t, 0.27, 15)) * sway * deg
        // Eyes: dart in about 40 ms, and stay on the viewer while the head moves.
        if let i = darts.lastIndex(where: { $0.t <= t }) {
            let from = i > 0 ? darts[i - 1].to : .zero
            s.gaze = from + (darts[i].to - from) * smoothstep(Float((t - darts[i].t) / 0.045))
        }
        s.gaze += SIMD2(-s.head.y, s.head.x)
        // Lids: shut in 80 ms, open again in 170 ms.
        for b in blinks where t >= b && t < b + 0.3 {
            let u = Float(t - b)
            let c = u < 0.08 ? smoothstep(u / 0.08) : 1 - smoothstep((u - 0.105) / 0.17)
            s.blink = SIMD2(repeating: max(0, c))
        }
        return s
    }

    static func handles(jaw: Float, upper: SIMD2<Float>, lower: SIMD2<Float>, corner: SIMD3<Float>) -> [SIMD3<Float>] {
        var d = [SIMD3<Float>](repeating: .zero, count: FaceHandle.count)
        d[FaceHandle.chin.rawValue].y = -jaw
        d[FaceHandle.mouthLeft.rawValue] = corner
        d[FaceHandle.mouthRight.rawValue] = SIMD3(-corner.x, corner.y, corner.z)
        for i in 0..<5 {
            let p = FaceHandle.lipProfile[i]
            // The whole lip gathers or spreads with the corners.
            let across = corner.x * FaceHandle.lipSpan[i] * 0.55
            d[FaceHandle.upper[i].rawValue] = SIMD3(0, upper.x, upper.y) * p + SIMD3(across, 0, 0)
            d[FaceHandle.lower[i].rawValue] = SIMD3(0, lower.x, lower.y) * p + SIMD3(across, 0, 0)
        }
        return d
    }

    /// One mouth shape held, for the check renders.
    static func still(_ v: SpeechTrack.Viseme) -> FaceState {
        let q = shapes[v.rawValue]
        var s = FaceState()
        s.handles = handles(jaw: q.jaw, upper: q.upper, lower: q.lower, corner: q.corner)
        s.tongue = q.tongue
        s.seal = v == .pp || v == .sil ? 1 : 0
        return s
    }
}
