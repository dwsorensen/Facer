import Foundation
import CoreGraphics
import simd

// Where the lips meet and where the eyelids are, traced in the scan's photo. The depth sensor
// blurs both (its samples are about 1 mm apart), but the photo shows them at about 0.1 mm.

/// A height (and optionally depth) at regular steps of x, in face millimetres.
struct Curve {
    var x0: Float
    var step: Float
    var ys: [Float]
    var x1: Float { x0 + step * Float(ys.count - 1) }
    func callAsFunction(_ x: Float) -> Float {
        guard ys.count > 1 else { return ys.first ?? 0 }
        let t = min(max((x - x0) / step, 0), Float(ys.count - 1))
        let i = min(Int(t), ys.count - 2), f = t - Float(i)
        return ys[i] * (1 - f) + ys[i + 1] * f
    }
    func smoothed(_ sigma: Float) -> Curve {
        var out = self
        let s = sigma / step, r = Int(3 * s)
        guard r > 0 else { return self }
        for i in ys.indices {
            var a: Float = 0, w: Float = 0
            for k in max(0, i - r)...min(ys.count - 1, i + r) {
                let q = Float(k - i) / s, g = expf(-0.5 * q * q)
                a += g * ys[k]; w += g
            }
            out.ys[i] = a / w
        }
        return out
    }

    /// The path y(x) near `base`, within lo...hi, with the least total cost: a smooth curve through
    /// the image rather than the best pixel of each column on its own.
    static func trace(from x0: Float, to x1: Float, step: Float = 0.25, base: (Float) -> Float,
                      lo: Float, hi: Float, stiffness: Float, cost: (Float, Float) -> Float) -> Curve {
        let n = max(2, Int((x1 - x0) / step) + 1), m = Int((hi - lo) / 0.1) + 1
        var c = [Float](repeating: 0, count: n * m), back = [Int](repeating: 0, count: n * m)
        for i in 0..<n {
            let x = x0 + Float(i) * step, b = base(x)
            for j in 0..<m { c[i * m + j] = cost(x, b + lo + Float(j) * 0.1) }
        }
        for i in 1..<n {
            for j in 0..<m {
                var best = Float.infinity, at = j
                for k in max(0, j - 6)...min(m - 1, j + 6) {
                    let d = Float(k - j) * 0.1, v = c[(i - 1) * m + k] + stiffness * d * d
                    if v < best { best = v; at = k }
                }
                c[i * m + j] += best
                back[i * m + j] = at
            }
        }
        var j = (0..<m).min { c[(n - 1) * m + $0] < c[(n - 1) * m + $1] }!
        var ys = [Float](repeating: 0, count: n)
        for i in stride(from: n - 1, through: 0, by: -1) {
            ys[i] = base(x0 + Float(i) * step) + lo + Float(j) * 0.1
            j = back[i * m + j]
        }
        return Curve(x0: x0, step: step, ys: ys)
    }
}

/// Depth of the front surface on a 1 mm grid over the face.
struct DepthMap {
    private let w = 151, h = 211
    private let lo = SIMD2<Float>(-75, -135)
    private var z: [Float]

    init(_ local: [SIMD3<Float>]) {
        var grid = [Float](repeating: -.infinity, count: 151 * 211)
        for p in local where p.z > -60 {
            let i = Int((p.x - lo.x).rounded()), j = Int((p.y - lo.y).rounded())
            guard i >= 0, j >= 0, i < w, j < h else { continue }
            grid[j * w + i] = max(grid[j * w + i], p.z)
        }
        for _ in 0..<12 {
            let old = grid
            for j in 0..<h { for i in 0..<w where !old[j * w + i].isFinite {
                var s: Float = 0, n: Float = 0
                for (a, b) in [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)] where a >= 0 && b >= 0 && a < w && b < h {
                    let v = old[b * w + a]
                    if v.isFinite { s += v; n += 1 }
                }
                if n > 0 { grid[j * w + i] = s / n }
            } }
        }
        z = grid.map { $0.isFinite ? $0 : -60 }
    }

    func callAsFunction(_ x: Float, _ y: Float) -> Float {
        let u = min(max(x - lo.x, 0), Float(w) - 1.001), v = min(max(y - lo.y, 0), Float(h) - 1.001)
        let i = Int(u), j = Int(v), f = u - Float(i), g = v - Float(j)
        return (z[j * w + i] * (1 - f) + z[j * w + i + 1] * f) * (1 - g)
            + (z[(j + 1) * w + i] * (1 - f) + z[(j + 1) * w + i + 1] * f) * g
    }
}

/// One eye: the lid margins, and the ball behind them.
struct EyeFit {
    static let radius: Float = 12.6
    var upper: Curve
    var lower: Curve
    /// Centre of the ball. At rest the iris faces straight out, where the photo shows it.
    var center: SIMD3<Float>
    var iris: Float
    var texture: CGImage

    var x0: Float { upper.x0 }
    var x1: Float { upper.x1 }

    /// Height of the ball's front surface at (x, y), flattening out beyond its edge.
    func ball(_ x: Float, _ y: Float) -> Float {
        let r2 = Self.radius * Self.radius
        let d = (x - center.x) * (x - center.x) + (y - center.y) * (y - center.y)
        return center.z + sqrt(max(r2 - d, r2 * 0.16))
    }

    /// Where a point near the eye goes when the lids close by c (0 open, 1 shut, below 0 wide).
    func lids(_ p: SIMD3<Float>, _ c: Float, rim: Bool = false) -> SIMD3<Float> {
        guard p.x > x0, p.x < x1 else { return p }
        let u = upper(p.x), l = lower(p.x), meet = l + 0.14 * (u - l)
        var q = p
        let w: Float
        if p.y >= (u + l) / 2 {
            w = 1 - smoothstep(max(0, p.y - u) / 11)
            q.y -= c * (u - meet) * w
        } else {
            w = 1 - smoothstep(max(0, l - p.y) / 8)
            q.y += c * (meet - l) * w
        }
        q.z += (ball(q.x, q.y) - ball(p.x, p.y)) * w
        // Ride over the cornea.
        if !rim {
            let clear: Float = ball(q.x, q.y) + 1.15
            let k: Float = smoothstep(w * 2) * smoothstep(c * 4)
            q.z = max(q.z, q.z + (clear - q.z) * k)
        }
        return q
    }

    static func find(_ view: Closeup, landmarks: [SIMD2<Float>], pupil: SIMD2<Float>?, depth: DepthMap) -> EyeFit? {
        guard landmarks.count >= 6 else { return nil }
        let s = landmarks.sorted { $0.x < $1.x }
        let a = s.first!, b = s.last!, width = b.x - a.x
        guard width > 15, width < 45 else { return nil }
        func t(_ x: Float) -> Float { min(1, max(0, (x - a.x) / width)) }
        func chord(_ x: Float) -> Float { a.y + (b.y - a.y) * t(x) }
        func bump(_ x: Float) -> Float { pow(4 * t(x) * (1 - t(x)), 0.6) }
        func soft(_ x: Float, _ y: Float) -> Float {
            (view.luma([x, y]) * 2 + view.luma([x - 0.15, y]) + view.luma([x + 0.15, y]) + view.luma([x, y - 0.12]) + view.luma([x, y + 0.12])) / 6
        }
        let inner = s.dropFirst().dropLast()
        let high = inner.filter { $0.y > chord($0.x) }
        guard !high.isEmpty else { return nil }
        let rise = high.map { ($0.y - chord($0.x)) / max(0.2, bump($0.x)) }.reduce(0, +) / Float(high.count)
        // Upper margin: just under the dark lash line. Lower: where the eye turns to brighter skin.
        var upper = Curve.trace(from: a.x, to: b.x, base: { chord($0) + rise * bump($0) }, lo: -1.6, hi: 1.2, stiffness: 6) { x, y in
            4 * soft(x, y + 0.3) - 2 * soft(x, y - 0.5)
        }.smoothed(0.9)
        var lower = Curve.trace(from: a.x, to: b.x, base: { chord($0) - 3.6 * bump($0) }, lo: -1.9, hi: 1.5, stiffness: 6) { x, y in
            3 * (soft(x, y + 0.35) - soft(x, y - 0.35))
        }.smoothed(0.9)
        // The margins meet at the corners.
        for i in upper.ys.indices {
            let x = upper.x0 + Float(i) * upper.step
            let k = smoothstep(min(x - a.x, b.x - x) / 2.5)
            let corner = chord(x) - 0.3
            let gap = max(0, upper.ys[i] - lower.ys[i]), mid = (upper.ys[i] + lower.ys[i]) / 2 * k + corner * (1 - k)
            let open = gap * sqrt(k)
            upper.ys[i] = mid + open / 2
            lower.ys[i] = mid - open / 2
        }
        // The iris: the circle with the strongest dark-to-light step across its visible sides.
        let guess = pupil ?? SIMD2((a.x + b.x) / 2, chord((a.x + b.x) / 2))
        var best = (-Float.infinity, guess, Float(6.2))
        for r in stride(from: Float(5.4), through: 7, by: 0.2) {
            for dx in stride(from: Float(-2.5), through: 2.5, by: 0.25) {
                for dy in stride(from: Float(-2.5), through: 1.5, by: 0.25) {
                    let c = guess + SIMD2(dx, dy)
                    var step: Float = 0, n: Float = 0
                    for deg in stride(from: -65, through: 20, by: 7) {
                        for side in [Float(1), -1] {
                            let ang = Float(deg) * .pi / 180, d = SIMD2(side * cos(ang), sin(ang))
                            let o = c + d * (r + 0.5)
                            guard o.y > lower(o.x) + 0.2, o.y < upper(o.x) - 0.3 else { continue }
                            step += view.luma(o) - view.luma(c + d * (r - 0.5)); n += 1
                        }
                    }
                    if n >= 8, step / n > best.0 { best = (step / n, c, r) }
                }
            }
        }
        let c = best.1, r = best.2
        // The ball sits just behind the lid margins.
        var zs = [Float]()
        let R = radius
        for x in stride(from: a.x + 4, through: b.x - 4, by: 1) {
            for y in [upper(x) + 0.6, lower(x) - 0.6] {
                let d2 = simd_distance_squared(SIMD2(x, y), c)
                if d2 < R * R * 0.6 { zs.append(depth(x, y) - 1.4 - sqrt(R * R - d2)) }
            }
        }
        guard zs.count > 6 else { return nil }
        zs.sort()
        guard let texture = paint(view, center: c, iris: r, upper: upper, lower: lower) else { return nil }
        return EyeFit(upper: upper, lower: lower, center: SIMD3(c.x, c.y, zs[zs.count / 2]), iris: r, texture: texture)
    }

    /// The ball's texture, by angle from the iris centre (the edge of the square is 90 degrees).
    /// The iris is taken from the photo, mirrored where the upper lid or a highlight hides it.
    private static func paint(_ view: Closeup, center c: SIMD2<Float>, iris r: Float, upper: Curve, lower: Curve) -> CGImage? {
        // White of the eye: the brighter half of what shows between the iris and the lids.
        var whites = [SIMD3<Float>]()
        for x in stride(from: upper.x0 + 4, through: upper.x1 - 4, by: 0.4) where abs(x - c.x) > r + 0.8 {
            for y in stride(from: lower(x) + 0.8, through: upper(x) - 1.2, by: 0.4) { whites.append(view.color([x, y])) }
        }
        whites.sort { $0.x + $0.y + $0.z < $1.x + $1.y + $1.z }
        var white = whites.isEmpty ? SIMD3<Float>(0.8, 0.72, 0.68) : whites[whites.count * 3 / 4]
        white = (white * 0.6 + SIMD3(0.84, 0.80, 0.77) * 0.4) * 0.93
        let n = 1024
        var px = [UInt8](repeating: 255, count: n * n * 4)
        func hash(_ a: Int, _ b: Int) -> Float {
            var h = UInt32(truncatingIfNeeded: a &* 374761393 &+ b &* 668265263)
            h = (h ^ (h >> 13)) &* 1274126177
            return Float((h ^ (h >> 16)) & 0xffff) / 65535
        }
        func noise(_ x: Float, _ y: Float) -> Float {
            let i = Int(floor(x)), j = Int(floor(y)), f = smoothstep(x - floor(x)), g = smoothstep(y - floor(y))
            return (hash(i, j) * (1 - f) + hash(i + 1, j) * f) * (1 - g) + (hash(i, j + 1) * (1 - f) + hash(i + 1, j + 1) * f) * g
        }
        px.withUnsafeMutableBufferPointer { P in
            DispatchQueue.concurrentPerform(iterations: n) { row in
                for col in 0..<n {
                    let q = (SIMD2(Float(col) + 0.5, Float(row) + 0.5) / Float(n) * 2 - 1) * SIMD2(1, -1)
                    let angle = simd_length(q) * .pi / 2
                    let dir = simd_length(q) > 1e-5 ? q / simd_length(q) : SIMD2(1, 0)
                    let rho = sin(min(angle, .pi / 2)) * radius     // distance from the axis, mm
                    // Sclera: warmer and redder away from the iris, with faint vessels.
                    let far = smoothstep((rho - r) / 6)
                    var color = white * (1 - 0.10 * far)
                    color -= SIMD3(0.0, 0.07, 0.07) * far
                    let v = abs(noise(q.x * 26 + 3 * noise(q.y * 9, 1), q.y * 34) - 0.5)
                    color -= SIMD3(0.02, 0.10, 0.09) * max(0, 1 - v * 16) * far
                    if rho < r + 0.6 {
                        var d = dir
                        // Read the iris from its lower half, which no lid shades.
                        if d.y > -0.12 { d.y = -abs(d.y) - 0.24 * (1 - abs(d.y)); d = simd_normalize(d) }
                        let edge = min(rho, r - 0.35)
                        var iris = SIMD3<Float>.zero
                        for (k, w) in [(Float(-0.06), Float(0.25)), (0, 0.5), (0.06, 0.25)] {
                            let e = SIMD2(d.x * cos(k) - d.y * sin(k), d.x * sin(k) + d.y * cos(k))
                            iris += view.color(c + e * edge) * w
                        }
                        let theta = atan2(dir.y, dir.x)
                        let fibre = noise(theta * 26 + 40, rho * 0.7) * 0.6 + noise(theta * 55 + 90, rho * 1.1) * 0.4
                        iris *= 0.86 + 0.34 * fibre
                        iris *= 1 - 0.45 * smoothstep((rho - (r - 1.3)) / 1.3)          // dark rim
                        let pupil = 1 - smoothstep((rho - r * 0.35) / 0.5)
                        iris = iris * (1 - pupil) + SIMD3(0.012, 0.01, 0.01) * pupil
                        let mix = smoothstep((rho - (r - 0.45)) / 0.95)
                        color = iris * (1 - mix) + color * mix
                    }
                    let o = (row * n + col) * 4
                    for k in 0..<3 { P[o + k] = UInt8(min(255, max(0, color[k] * 255))) }
                }
            }
        }
        return CGImage(width: n, height: n, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: n * 4,
                       space: CGColorSpace(name: CGColorSpace.sRGB)!,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: CGDataProvider(data: Data(px) as CFData)!, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}

/// The line where the closed lips meet, and its depth.
struct LipSeam {
    var line: Curve
    var depth: Curve
    func y(_ x: Float) -> Float { line(x) }
    func z(_ x: Float) -> Float { depth(x) }

    /// Follow the darkest line between the lips in the photo, near the landmark estimate.
    static func find(_ view: Closeup, depth: DepthMap, from x0: Float, to x1: Float, guess: @escaping (Float) -> Float) -> LipSeam {
        let line = Curve.trace(from: x0, to: x1, base: guess, lo: -3.5, hi: 3.5, stiffness: 5) { x, y in
            let l = (view.luma([x - 0.3, y]) + 2 * view.luma([x, y]) + view.luma([x + 0.3, y])) / 4
            let d = y - guess(x)
            return 3 * l + 0.012 * d * d
        }.smoothed(1.1)
        // The surface at the crease, a little behind the lips on either side of it.
        var zs = line
        for i in line.ys.indices {
            let x = line.x0 + Float(i) * line.step
            zs.ys[i] = depth(x, line.ys[i])
        }
        return LipSeam(line: line, depth: zs.smoothed(1.8))
    }
}
