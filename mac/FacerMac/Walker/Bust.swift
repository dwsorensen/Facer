import Foundation
import simd

/// The part of the scan the walking character keeps: head, neck, hood and collar, cut where the
/// capture gets ragged, and a smooth map of its outer surface there for the jacket to continue.
struct Bust {
    /// Scan world -> body frame.
    let toBody: simd_float4x4
    /// Triangles kept, as indices into the mesh the puppet moves.
    let faces: [UInt32]
    /// Typical colours, linear.
    let cloth: V3, skin: V3

    private static let bins = 72
    private static let axis: Float = 0.035            // the neck's centre line, body z
    private let edge: [Float]                         // height of the cut by azimuth
    // Outer surface around a point in the chest: radius and colour by direction, 2.5° steps.
    private static let centre = V3(0, 1.437, 0.010)
    private static let W = 144, H = 72
    private let radius: [Float]
    private let colour: [V3]
    private let lining: [Float]

    static func azimuth(_ p: V3) -> Float { atan2f(p.x, p.z - axis) }

    /// Height of the cut at this point's side of the neck.
    func cut(_ p: V3) -> Float {
        let u = (Self.azimuth(p) / (2 * .pi) + 1) * Float(Self.bins), i = Int(u), f = u - Float(i)
        return edge[i % Self.bins] * (1 - f) + edge[(i + 1) % Self.bins] * f
    }

    private static func cell(_ p: V3) -> (Float, Float, Float) {
        let d = p - centre, r = simd_length(d)
        return ((atan2f(d.x, d.z) / (2 * .pi) + 1) * Float(W), (asinf(max(-1, min(1, d.y / max(r, 1e-6)))) / .pi + 0.5) * Float(H) - 0.5, r)
    }
    private func sample<T>(_ a: [T], _ p: V3, _ blend: (T, T, Float) -> T) -> T {
        let (u, v, _) = Self.cell(p), W = Self.W, H = Self.H
        let c = max(0, min(Float(H) - 1.001, v)), i = Int(u), j = Int(c), f = u - Float(i), g = c - Float(j)
        func at(_ x: Int, _ y: Int) -> T { a[y * W + x % W] }
        return blend(blend(at(i, j), at(i + 1, j), f), blend(at(i, j + 1), at(i + 1, j + 1), f), g)
    }
    /// Signed distance to the scan's outer surface (radially from the chest).
    func distance(_ p: V3) -> Float { simd_distance(p, Self.centre) - sample(radius, p) { $0 + ($1 - $0) * $2 } }
    /// 1 where the scan shows a lining, skin or shirt here rather than the garment's outside.
    func open(_ p: V3) -> Float { sample(lining, p) { $0 + ($1 - $0) * $2 } }
    func tint(_ p: V3) -> V3 { sample(colour, p) { $0 + ($1 - $0) * $2 } }

    init(mesh: FusedMesh, colors: [PhotoPaint.RGBA], rig: FaceRig) {
        // The face looks along body z; gravity stays up.
        let up = simd_normalize(V3(mesh.up))
        let out = rig.axes.columns.2, front = simd_normalize(out - up * simd_dot(out, up)), left = simd_cross(up, front)
        let r = simd_float3x3(columns: (left, up, front)).transpose
        var m = simd_float4x4(columns: (SIMD4(r.columns.0, 0), SIMD4(r.columns.1, 0), SIMD4(r.columns.2, 0), SIMD4(0, 0, 0, 1)))
        m[3] = SIMD4(V3(0, Frame.eyes, 0.150) - r * rig.origin, 1)
        toBody = m
        let t = V3(m[3].x, m[3].y, m[3].z)
        let linear: [Float] = (0...255).map { let c = Float($0) / 255; return c <= 0.04045 ? c / 12.92 : powf((c + 0.055) / 1.055, 2.4) }
        let body = mesh.vertices.map { r * $0 + t }
        func color(_ i: Int) -> V3 { V3(linear[Int(colors[i].x)], linear[Int(colors[i].y)], linear[Int(colors[i].z)]) }

        // How far down each side is solidly captured: outermost points only, in 8 mm steps.
        let B = Self.bins, steps = 24, top: Float = Frame.eyes - 0.092, dy: Float = 0.008
        var reach = [Float](repeating: 0, count: B * steps)
        func slot(_ p: V3) -> Int? {
            let k = Int((top - p.y) / dy)
            guard p.y < top, k < steps else { return nil }
            return k * B + Int((Self.azimuth(p) / (2 * .pi) + 1) * Float(B)) % B
        }
        for p in body { if let s = slot(p) { reach[s] = max(reach[s], hypotf(p.x, p.z - Self.axis)) } }
        var sum = [Float](repeating: 0, count: B * steps), n = sum
        for (i, p) in body.enumerated() {
            guard let s = slot(p), hypotf(p.x, p.z - Self.axis) > reach[s] - 0.018 else { continue }
            sum[s] += mesh.confidence[i]; n[s] += 1
        }
        var low = [Float](repeating: 0, count: B)
        for b in 0..<B {
            var bad = 0, last = 0
            for k in 0..<steps {
                var s: Float = 0, c: Float = 0
                for d in -1...1 { let q = k * B + (b + d + B) % B; s += sum[q]; c += n[q] }
                if c < 12 || s / c < 0.8 { bad += 1 } else { bad = 0; last = k }
                if bad > 2 { break }
            }
            low[b] = top - Float(last) * dy
        }
        // No lower than the open collar, no higher than the jaw; smooth around the neck.
        low = low.map { min(max($0, Frame.eyes - 0.225), top - 0.02) }
        for _ in 0..<10 { low = low.indices.map { (low[($0 + B - 1) % B] + 2 * low[$0] + low[($0 + 1) % B]) / 4 } }
        edge = low.map { $0 + 0.006 }

        // Drop what hangs below the cut and loose crumbs.
        let e = edge
        func cutAt(_ p: V3) -> Float {
            let u = (Self.azimuth(p) / (2 * .pi) + 1) * Float(B), i = Int(u), f = u - Float(i)
            return e[i % B] * (1 - f) + e[(i + 1) % B] * f
        }
        let keep = body.map { $0.y > Frame.eyes - 0.09 || $0.y > cutAt($0) - 0.003 }
        var group = [Int32](0..<Int32(body.count))
        func root(_ a: Int32) -> Int32 {
            var a = a
            while group[Int(a)] != a { group[Int(a)] = group[Int(group[Int(a)])]; a = group[Int(a)] }
            return a
        }
        var list = [SIMD3<UInt32>]()
        list.reserveCapacity(mesh.faces.count)
        for f in mesh.faces where keep[Int(f.x)] && keep[Int(f.y)] && keep[Int(f.z)] {
            list.append(f)
            let a = root(Int32(f.x)), b = root(Int32(f.y)), c = root(Int32(f.z))
            group[Int(b)] = a
            group[Int(root(c))] = root(a)
        }
        var size = [Int32](repeating: 0, count: body.count)
        for f in list { size[Int(root(Int32(f.x)))] += 1 }
        let big = size.max() ?? 0
        var flat = [UInt32]()
        flat.reserveCapacity(list.count * 3)
        // The lining of the mouth and lids is separate from the skin, so keep mid-sized pieces.
        for f in list where size[Int(root(Int32(f.x)))] > min(big / 2, 600) || body[Int(f.x)].z > 0.05 && body[Int(f.x)].y > Frame.eyes - 0.1 {
            flat.append(f.x); flat.append(f.y); flat.append(f.z)
        }
        faces = flat

        // The outer surface near the cut, seen from inside the chest.
        let W = Self.W, H = Self.H
        var far = [Float](repeating: 0, count: W * H), known = [Float](repeating: 0, count: W * H)
        var tone = [V3](repeating: .zero, count: W * H), rad = known, toned = known
        func band(_ i: Int) -> Int? {
            let p = body[i]
            guard mesh.confidence[i] > 0.6, p.y < Frame.eyes - 0.085 else { return nil }
            let h = p.y - cutAt(p)
            guard h > -0.004, h < 0.05 else { return nil }
            let (u, v, _) = Self.cell(p)
            return max(0, min(H - 1, Int(v + 0.5))) * W + Int(u + 0.5) % W
        }
        func median(_ list: [V3]) -> V3? {
            guard list.count > 50 else { return nil }
            return V3((0..<3).map { k in list.map { $0[k] }.sorted()[list.count / 2] })
        }
        // Skin on the cheeks, or the forehead or nose where a beard darkens them; hair at the back of the head.
        var cheek = [V3](), brow = [V3](), nose = [V3](), hair = [V3](), near = [V3]()
        for i in stride(from: 0, to: body.count, by: 3) where mesh.confidence[i] > 0.7 {
            let p = body[i]
            if abs(abs(p.x) - 0.04) < 0.012, p.z > 0.05, abs(p.y - (Frame.eyes - 0.045)) < 0.015 { cheek.append(color(i)) }
            if abs(p.x) < 0.03, p.z > 0.05, abs(p.y - (Frame.eyes + 0.045)) < 0.012 { brow.append(color(i)) }
            if abs(p.x) < 0.012, p.z > 0.12, abs(p.y - (Frame.eyes - 0.038)) < 0.010 { nose.append(color(i)) }
            if p.y > Frame.eyes, p.z < 0.02 { hair.append(color(i)) }
            if band(i) != nil { near.append(color(i)) }
        }
        var flesh = median(cheek) ?? V3(0.45, 0.25, 0.18)
        for b in [median(brow), median(nose)] { if let b, b.x > b.z, flesh.sum() < 0.75 * b.sum() { flesh = b } }
        // Still dark: beard, or a scan in the shade. The hands would look like someone else's, so take the lit part.
        if flesh.sum() < 0.8 {
            let lit = (cheek + nose).filter { $0.x > $0.z * 1.3 }.sorted { $0.sum() > $1.sum() }
            if let b = median(Array(lit.prefix(lit.count / 3))) { flesh = b }
        }
        skin = flesh
        // The garment's outside, as opposed to a lining, skin or a shirt. A cool-coloured shell over
        // anything warm is easy to tell; otherwise it is whatever is neither hair nor skin.
        func cool(_ c: V3) -> Bool { c.x < c.z * 1.05 && c.y > c.x * 1.05 }
        func unlike(_ c: V3, _ d: V3) -> Bool {
            let a = c / max(0.01, c.sum()), b = d / max(0.01, d.sum())
            return simd_distance(a, b) > 0.09 || abs(log2f(max(0.004, c.sum()) / max(0.004, d.sum()))) > 1.3
        }
        let locks = median(hair) ?? V3(0.05, 0.03, 0.02), isCool = near.filter(cool).count > max(50, near.count * 3 / 20)
        let garment = isCool ? nil : median(near.filter { unlike($0, locks) && unlike($0, flesh) && $0.sum() > 0.03 })
        func shell(_ c: V3) -> Bool { isCool ? cool(c) : garment.map { !unlike(c, $0) } ?? false }

        for i in body.indices { if let c = band(i) { far[c] = max(far[c], simd_distance(body[i], Self.centre)) } }
        for i in body.indices {
            guard let c = band(i) else { continue }
            let d = simd_distance(body[i], Self.centre)
            guard d > far[c] - 0.008 else { continue }
            rad[c] += d; known[c] += 1
            let t = color(i)
            if shell(t) { tone[c] += t; toned[c] += 1 }
        }
        for c in 0..<W * H { rad[c] /= max(1, known[c]); tone[c] /= max(1, toned[c]) }
        let sure = known.map { $0 >= 4 }, tinted = toned.map { $0 >= 4 }
        // Fill outward from the known cells, then relax so the fill is smooth.
        let mean = zip(rad, sure).filter { $0.1 }.map { $0.0 }.reduce(0, +) / max(1, Float(sure.filter { $0 }.count))
        var has = sure, hasTone = tinted
        for c in 0..<W * H where !sure[c] { rad[c] = mean }
        for pass in 0..<260 {
            var nr = rad, nt = tone, nh = has, nq = hasTone
            for y in 0..<H { for x in 0..<W {
                let c = y * W + x
                var s: Float = 0, w: Float = 0, t = V3.zero, wt: Float = 0
                for q in [y * W + (x + 1) % W, y * W + (x + W - 1) % W, max(0, y - 1) * W + x, min(H - 1, y + 1) * W + x] {
                    if has[q] { s += rad[q]; w += 1 }
                    if hasTone[q] { t += tone[q]; wt += 1 }
                }
                // Known cells are only lightly smoothed.
                if w > 0, !sure[c] || pass < 4 { nr[c] = has[c] ? rad[c] + (s / w - rad[c]) * (sure[c] ? 0.35 : 1) : s / w; nh[c] = true }
                if wt > 0, !tinted[c] || pass < 4 { nt[c] = hasTone[c] ? tone[c] + (t / wt - tone[c]) * (tinted[c] ? 0.35 : 1) : t / wt; nq[c] = true }
            } }
            rad = nr; tone = nt; has = nh; hasTone = nq
        }
        radius = rad
        var bare = (0..<W * H).map { known[$0] >= 4 ? 1 - toned[$0] / known[$0] : Float(0) }
        for _ in 0..<3 {
            let old = bare
            for y in 1..<H - 1 { for x in 0..<W {
                bare[y * W + x] = max(old[y * W + x], 0.25 * (old[y * W + (x + 1) % W] + old[y * W + (x + W - 1) % W] + old[(y - 1) * W + x] + old[(y + 1) * W + x]))
            } }
        }
        lining = bare

        // The shell's median colour near the front of the cut.
        var coat = [V3]()
        for i in stride(from: 0, to: body.count, by: 3) where mesh.confidence[i] > 0.7 {
            let p = body[i]
            if p.y < Frame.eyes - 0.15, p.z > 0, abs(p.x) > 0.06, p.y - cutAt(p) < 0.05, p.y > cutAt(p) {
                let c = color(i)
                if shell(c) { coat.append(c) }
            }
        }
        // The brighter half: the rest is in the scan's own shadows.
        let bright = coat.sorted { $0.sum() > $1.sum() }.prefix(coat.count / 2)
        cloth = median(Array(bright)) ?? garment ?? V3(0.1, 0.12, 0.15)
        // Nothing of the garment in sight: one plain colour.
        colour = hasTone.contains(true) ? tone : [V3](repeating: cloth, count: W * H)
    }

    /// Enough of a head left to put on a body.
    var usable: Bool { faces.count / 3 > 20_000 }

    var summary: String {
        "cut by azimuth (mm below the eyes): " + stride(from: 0, to: Self.bins, by: 6).map { String(format: "%.0f", (Frame.eyes - edge[$0]) * 1000) }.joined(separator: " ")
            + "; cloth \(cloth), skin \(skin), triangles \(faces.count / 3)"
    }
}
