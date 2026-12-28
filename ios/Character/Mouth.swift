import Foundation
import simd

// The scan made ready to act: cut open between the lips, with the inside of the lips and a
// mouth cavity attached, and opened at the eyes, with lid margins in front of separate eyeballs.
// All face coordinates are millimetres in FaceRig's frame: x toward the subject's left, y up,
// z out of the face.

func smoothstep(_ t: Float) -> Float { let c = min(1, max(0, t)); return c * c * (3 - 2 * c) }

/// How a vertex of the rigged mesh responds to the controls.
struct VertexTag {
    /// 0 upper lip side, 1 lower (jaw) side; NaN: decide from the position.
    var lower: Float = .nan
    /// Part of the mouth interior rather than the scanned skin.
    var interior = false
    /// How much the lip handles move an interior vertex (inside of the lips 1, cavity 0).
    var lip: Float = 1
}

struct RigMesh {
    /// Colour of an added vertex: the inside of the lips fading into the cavity, or a lid margin.
    enum Paint { case lip(Float), lid(upper: Bool, Float) }

    var mesh: FusedMesh
    /// Original vertex each vertex copies its colour from.
    var source: [Int32]
    var tags: [VertexTag]
    /// Vertices from here on were added; `paint` has one entry for each.
    var addedStart: Int
    var paint: [Paint]
    /// Vertices of the original scan on the red of the lower lip.
    var lipSample: [Int32]
    /// Vertices moved within the surface onto a lip or lid edge: their photo coordinates move too.
    var nudged: [(index: Int32, by: SIMD2<Float>, zone: Int)]
    /// Vertices around each edge (lips, then eyes) and where they are, to relate millimetres to the photo.
    var zones: [[(index: Int32, at: SIMD2<Float>)]]
    /// How enclosed a vertex is (the nostrils), 0...1.
    var enclosed: [Int32: Float]
    /// Pairs of vertices (upper, lower) that touch when the lips are closed, by x.
    var pairs: [(upper: Int32, lower: Int32, x: Float)]

    /// Colour for the rigged mesh from colour computed for the original scan.
    func remap(_ s: PhotoPaint.Surface) -> PhotoPaint.Surface {
        guard s.colors.count > 0 else { return s }
        var colors = source.map { s.colors[Int($0)] }
        var lip = SIMD3<Float>(196, 104, 104)
        if !lipSample.isEmpty {
            lip = lipSample.reduce(.zero) { $0 + SIMD3(Float(s.colors[Int($1)].x), Float(s.colors[Int($1)].y), Float(s.colors[Int($1)].z)) } / Float(lipSample.count)
        }
        for (i, k) in enclosed {
            let c = colors[Int(i)], m = 1 - 0.93 * k
            colors[Int(i)] = SIMD4(UInt8(Float(c.x) * m), UInt8(Float(c.y) * m * m), UInt8(Float(c.z) * m * m), UInt8(Float(c.w) * (1 - k)))
        }
        let wet = lip * SIMD3(0.88, 0.66, 0.66), deep = SIMD3<Float>(24, 5, 5)
        for (k, p) in paint.enumerated() {
            let i = addedStart + k
            let own = SIMD3(Float(colors[i].x), Float(colors[i].y), Float(colors[i].z))
            let rgb: SIMD3<Float>
            switch p {
            case .lip(let t): rgb = deep + (wet - deep) * t
            case .lid(let upper, let t):
                rgb = upper ? own * (0.75 - 0.35 * t) : own * 0.45 + SIMD3(214, 142, 128) * (0.52 - 0.2 * t)
            }
            colors[i] = SIMD4(UInt8(min(255, max(0, rgb.x))), UInt8(min(255, max(0, rgb.y))), UInt8(min(255, max(0, rgb.z))), 0)
        }
        var out = PhotoPaint.Surface(colors: colors)
        if s.uv.count == s.colors.count {
            out.uv = source.map { s.uv[Int($0)] }
            // Photo coordinates per millimetre around each edge: a linear fit.
            for (z, zone) in zones.enumerated() where zone.count > 20 {
                let n = Float(zone.count)
                let p0 = zone.reduce(SIMD2<Float>.zero) { $0 + $1.at } / n, t0 = zone.reduce(SIMD2<Float>.zero) { $0 + s.uv[Int($1.index)] } / n
                var a = simd_float2x2(), b = simd_float2x2()
                for v in zone {
                    let p = v.at - p0, t = s.uv[Int(v.index)] - t0
                    a += simd_float2x2(columns: (p * p.x, p * p.y)); b += simd_float2x2(columns: (t * p.x, t * p.y))
                }
                guard abs(a.determinant) > 1e-3 else { continue }
                let j = b * a.inverse
                for m in nudged where m.zone == z { out.uv[Int(m.index)] += j * m.by }
            }
            out.texture = s.texture
        }
        return out
    }

    // The inside of each lip, then the cavity: (depth behind the lip line, height from it, colour).
    private static let lining: [(Float, Float, Float)] = [
        (0.6, 0.25, 0.95), (1.5, 0.9, 0.9), (2.4, 2.2, 0.8), (3.0, 4.5, 0.62), (3.3, 8, 0.45),
        (3.8, 11.5, 0.3), (8, 14, 0.18), (18, 15, 0.1), (32, 13, 0.04),
    ]

    static func build(_ mesh: FusedMesh, rig: FaceRig) -> RigMesh? {
        let n = mesh.vertices.count
        let inverse = rig.axes.transpose
        var local = [SIMD3<Float>](repeating: .zero, count: n)
        local.withUnsafeMutableBufferPointer { L in
            mesh.vertices.withUnsafeBufferPointer { V in
                DispatchQueue.concurrentPerform(iterations: 16) { c in
                    for i in n * c / 16 ..< n * (c + 1) / 16 { L[i] = inverse * (V[i] - rig.origin) / rig.scale }
                }
            }
        }
        var vertices = mesh.vertices, confidence = mesh.confidence, normals = mesh.shadingNormals()
        var source = (0..<n).map { Int32($0) }
        var faces = mesh.faces
        let seam = rig.seam, lo = rig.cutLo, hi = rig.cutHi
        let original = local
        var nudged = [(index: Int32, by: SIMD2<Float>, zone: Int)](), zones = [[(index: Int32, at: SIMD2<Float>)]]()
        zones.append((0..<n).filter { local[$0].z > -20 && abs(local[$0].x - rig.mouth.x) < 32 && abs(local[$0].y - seam.y(local[$0].x)) < 8 }
            .map { (Int32($0), SIMD2(local[$0].x, local[$0].y)) })

        // MARK: lips
        func zone(_ p: SIMD3<Float>) -> Bool {
            p.z > -30 && p.x > lo - 4 && p.x < hi + 4 && abs(p.y - seam.y(p.x)) < 16
        }
        // Label the triangles near the lips as upper or lower by which side of the line they lie.
        var label = [UInt8](repeating: 0, count: faces.count)
        var used = [UInt8](repeating: 0, count: n)  // bit 1 upper, bit 2 lower
        for (fi, f) in faces.enumerated() {
            let a = local[Int(f.x)], b = local[Int(f.y)], c = local[Int(f.z)]
            guard zone(a), zone(b), zone(c) else { continue }
            let m = (a + b + c) / 3
            let l: UInt8 = m.y < seam.y(m.x) ? 2 : 1
            label[fi] = l
            used[Int(f.x)] |= l; used[Int(f.y)] |= l; used[Int(f.z)] |= l
        }
        // Vertices between upper and lower triangles, inside the corners, get a twin for the lower lip.
        var twin = [Int32](repeating: -1, count: n)
        for i in 0..<n where used[i] == 3 && local[i].x > lo && local[i].x < hi {
            // Put both on the line so the lip edges are smooth.
            let x = local[i].x
            let p = SIMD3<Float>(x, seam.y(x), seam.z(x))
            nudged.append((Int32(i), SIMD2(0, p.y - local[i].y), 0))
            nudged.append((Int32(vertices.count), SIMD2(0, p.y - local[i].y), 0))
            local[i] = p
            vertices[i] = rig.world(p)
            twin[i] = Int32(vertices.count)
            vertices.append(vertices[i])
            local.append(p)
            confidence.append(confidence[i])
            normals.append(normals[i])
            source.append(Int32(i))
        }
        guard vertices.count - n >= 8 else { return nil }
        func lowered(_ v: UInt32) -> UInt32 { twin[Int(v)] >= 0 ? UInt32(twin[Int(v)]) : v }
        for fi in faces.indices where label[fi] == 2 {
            let f = faces[fi]
            faces[fi] = SIMD3(lowered(f.x), lowered(f.y), lowered(f.z))
        }
        func isSplit(_ v: UInt32) -> Bool { Int(v) >= n || twin[Int(v)] >= 0 }
        let loops = Self.loops(faces.indices.lazy.filter { label[$0] != 0 }.map { faces[$0] }, touching: isSplit)
        guard let mouthLoop = loops.max(by: { $0.count < $1.count }) else { return nil }
        // The two ends of the opening are the boundary vertices that weren't split.
        let ends = mouthLoop.indices.filter { !isSplit(mouthLoop[$0]) }
        guard ends.count >= 2,
              let a = ends.min(by: { local[Int(mouthLoop[$0])].x < local[Int(mouthLoop[$1])].x }),
              let b = ends.max(by: { local[Int(mouthLoop[$0])].x < local[Int(mouthLoop[$1])].x }) else { return nil }
        func walk(_ from: Int, _ to: Int) -> [UInt32] {
            var out = [UInt32](), i = from
            while true {
                out.append(mouthLoop[i])
                if i == to { return out }
                i = (i + 1) % mouthLoop.count
            }
        }
        let first = walk(a, b), second = walk(b, a)
        // Both chains run from the subject's right corner (A) to the left one (B).
        let originals = first.filter { Int($0) < n && isSplit($0) }.count
        let upperFirst = originals * 2 >= first.count - 2
        let upperChain = upperFirst ? first : Array(second.reversed())
        let lowerChain = upperFirst ? Array(second.reversed()) : first

        var tags = [VertexTag](repeating: VertexTag(), count: vertices.count)
        for i in 0..<n where used[i] != 0 && local[i].x > lo && local[i].x < hi {
            if twin[i] >= 0 { tags[i].lower = 0; tags[Int(twin[i])].lower = 1 }
            else if used[i] == 1 { tags[i].lower = 0 }
            else if used[i] == 2 { tags[i].lower = 1 }
        }

        // MARK: eyes
        let faceCount = faces.count
        var holes = [[UInt32]](), holeEye = [Int]()
        for (e, eye) in rig.eyes.enumerated() {
            // Seat the lids on the ball: the depth sensor sees the eye itself poorly.
            func margin(_ x: Float, _ upper: Bool) -> Float { let y = upper ? eye.upper(x) : eye.lower(x); return eye.ball(x, y) + 1.2 }
            var near = [Int]()
            for i in 0..<n {
                let p = local[i]
                if p.x > eye.x0 - 9, p.x < eye.x1 + 9, abs(p.y - eye.center.y) < 18, p.z > eye.center.z - 4 { near.append(i) }
            }
            zones.append(near.filter { abs(local[$0].y - eye.center.y) < 9 }.map { (Int32($0), SIMD2(local[$0].x, local[$0].y)) })
            // How far the scanned margin is from the ball, per millimetre of x and side.
            let columns = Int(eye.x1 - eye.x0) + 1
            var shift = [[Float]](repeating: [Float](repeating: 0, count: columns), count: 2), count = shift
            for i in near {
                let p = local[i], c = Int((p.x - eye.x0).rounded())
                guard c >= 0, c < columns else { continue }
                for side in 0...1 where abs(p.y - (side == 0 ? eye.upper(p.x) : eye.lower(p.x))) < 0.9 {
                    shift[side][c] += margin(p.x, side == 0) - p.z; count[side][c] += 1
                }
            }
            var curves = [Curve]()
            for side in 0...1 {
                var last: Float = 0
                for c in 0..<columns { if count[side][c] > 0 { last = shift[side][c] / count[side][c] }; shift[side][c] = last }
                curves.append(Curve(x0: eye.x0, step: 1, ys: shift[side]).smoothed(2))
            }
            for i in near {
                let p = local[i]
                let up = p.y >= (eye.upper(p.x) + eye.lower(p.x)) / 2
                let edge = up ? eye.upper(p.x) : eye.lower(p.x)
                let dy = up ? max(0, p.y - edge) : max(0, edge - p.y)
                let dx = max(0, eye.x0 - p.x, p.x - eye.x1)
                local[i].z += curves[up ? 0 : 1](p.x) * (1 - smoothstep(sqrt(dx * dx + dy * dy) / 8))
                vertices[i] = rig.world(local[i])
            }
            // Remove the triangles inside the lids.
            var state = [UInt32: UInt8]()
            var kept = [SIMD3<UInt32>](), region = [SIMD3<UInt32>]()
            kept.reserveCapacity(faces.count)
            for f in faces {
                let m = (local[Int(f.x)] + local[Int(f.y)] + local[Int(f.z)]) / 3
                guard m.x > eye.x0 - 3, m.x < eye.x1 + 3, abs(m.y - eye.center.y) < 14, m.z > eye.center.z - 2 else { kept.append(f); continue }
                let inside = m.x > eye.x0 && m.x < eye.x1 && m.y < eye.upper(m.x) && m.y > eye.lower(m.x)
                for v in [f.x, f.y, f.z] { state[v, default: 0] |= inside ? 1 : 2 }
                if !inside { kept.append(f); region.append(f) }
            }
            for (v, s) in state where s == 3 {
                var p = local[Int(v)]
                p.x = min(max(p.x, eye.x0), eye.x1)
                let up = abs(p.y - eye.upper(p.x)) < abs(p.y - eye.lower(p.x))
                p.y = up ? eye.upper(p.x) : eye.lower(p.x)
                p.z = margin(p.x, up)
                nudged.append((Int32(v), SIMD2(p.x - original[Int(v)].x, p.y - original[Int(v)].y), e + 1))
                local[Int(v)] = p
                vertices[Int(v)] = rig.world(p)
            }
            faces = kept
            guard let hole = Self.loops(region, touching: { state[$0] == 3 }).max(by: { $0.count < $1.count }) else { continue }
            holes.append(hole); holeEye.append(e)
        }
        _ = faceCount

        // MARK: added surfaces
        let start = vertices.count
        var paint = [Paint]()
        func add(_ p: SIMD3<Float>, from parent: UInt32, _ tag: VertexTag, _ color: Paint) -> UInt32 {
            vertices.append(rig.world(p))
            local.append(p)
            confidence.append(1)
            source.append(source[Int(parent)])
            tags.append(tag)
            paint.append(color)
            return UInt32(vertices.count - 1)
        }
        let addedFaces = faces.count
        // Strip between polylines A (walked backwards by the new triangles) and B (forwards).
        func zipper(_ A: [UInt32], _ B: [UInt32]) {
            func arc(_ c: [UInt32]) -> [Float] {
                var s: [Float] = [0]
                for k in 1..<c.count { s.append(s[k - 1] + abs(local[Int(c[k])].x - local[Int(c[k - 1])].x) + 1e-4) }
                return s.map { $0 / s.last! }
            }
            let sa = arc(A), sb = arc(B)
            var i = 0, j = 0
            while i < A.count - 1 || j < B.count - 1 {
                if j >= B.count - 1 || (i < A.count - 1 && sa[i + 1] <= sb[j + 1]) {
                    faces.append(SIMD3(A[i + 1], A[i], B[j])); i += 1
                } else {
                    faces.append(SIMD3(B[j], B[j + 1], A[i])); j += 1
                }
            }
        }
        // Inside of the lips and the cavity: rows that follow each lip edge, meeting at the back.
        func rows(_ chain: [UInt32], lower: Bool) -> [[UInt32]] {
            lining.map { depth, height, shade in
                chain.map { v in
                    let e = local[Int(v)]
                    let dx = e.x - rig.mouth.x
                    let u = min(1, abs(dx) / max(4, dx >= 0 ? hi - rig.mouth.x : rig.mouth.x - lo))
                    let env = sqrt(max(0, 1 - pow(u, 6)))
                    let p = SIMD3(e.x, e.y + (lower ? -height : height) * env, e.z - depth)
                    return add(p, from: v, VertexTag(lower: lower ? 1 : 0, interior: true, lip: 1 - smoothstep((depth - 1.6) / 2.4)), .lip(shade))
                }
            }
        }
        let up = rows(upperChain, lower: false)
        var down = rows(lowerChain, lower: true)
        // Both lips share their end columns, or the corners would gape.
        for r in down.indices {
            for (a, b) in [(0, 0), (down[r].count - 1, up[r].count - 1)] {
                down[r][a] = up[r][b]
                tags[Int(up[r][b])].lower = 0.5
            }
        }
        var previous = upperChain
        for r in up { zipper(previous, r); previous = r }
        for r in down.reversed() { zipper(previous, r); previous = r }
        zipper(previous, lowerChain)
        // Lid margins: a rim turned in to the ball.
        for (h, hole) in holes.enumerated() {
            let eye = rig.eyes[holeEye[h]]
            let middle = SIMD2(eye.center.x, (eye.upper(eye.center.x) + eye.lower(eye.center.x)) / 2)
            var ring = hole
            for (k, step) in [(Float(0.3), Float(0.8)), (0.45, 0.25), (-1.5, -0.8)].enumerated() {
                let next = hole.map { v -> UInt32 in
                    let p = local[Int(v)]
                    let isUpper = p.y > (eye.upper(p.x) + eye.lower(p.x)) / 2
                    let gap = eye.upper(p.x) - eye.lower(p.x)
                    let d = SIMD2(0.25 * (middle.x - p.x) / 14, isUpper ? -1 : 1) * min(1, gap / 3) * step.0
                    let q = SIMD2(p.x + d.x, p.y + d.y)
                    return add(SIMD3(q.x, q.y, eye.ball(q.x, q.y) + step.1), from: v, VertexTag(), .lid(upper: isUpper, Float(k) / 2))
                }
                for i in hole.indices {
                    let j = (i + 1) % hole.count
                    faces.append(SIMD3(ring[j], ring[i], next[i]))
                    faces.append(SIMD3(ring[j], next[i], next[j]))
                }
                ring = next
            }
            // The pink corner of the eye, seen where the ball falls short of the lids.
            let centre = add(SIMD3(eye.center.x, middle.y, eye.center.z + 2), from: hole[0], VertexTag(interior: true, lip: 0), .lid(upper: false, 1.6))
            let inner = hole.map { v -> UInt32 in
                let p = local[Int(v)], q = middle + (SIMD2(p.x, p.y) - middle) * 0.9
                return add(SIMD3(q.x, q.y, min(p.z - 2.2, eye.ball(q.x, q.y) - 0.5)), from: v, VertexTag(interior: true, lip: 0), .lid(upper: false, 1.2))
            }
            for i in hole.indices {
                let j = (i + 1) % hole.count
                faces.append(SIMD3(ring[j], ring[i], inner[i]))
                faces.append(SIMD3(ring[j], inner[i], inner[j]))
                faces.append(SIMD3(inner[j], inner[i], centre))
            }
        }
        // Rare pinches of the cut: close them with a fan.
        for loop in loops where loop != mouthLoop {
            let c = add(loop.map { local[Int($0)] }.reduce(.zero, +) / Float(loop.count), from: loop[0], VertexTag(), .lip(0.5))
            for k in loop.indices { faces.append(SIMD3(loop[(k + 1) % loop.count], loop[k], c)) }
        }
        var acc = [SIMD3<Float>](repeating: .zero, count: vertices.count - start)
        for f in faces[addedFaces...] {
            let a = vertices[Int(f.x)], b = vertices[Int(f.y)], c = vertices[Int(f.z)]
            let fn = simd_cross(b - a, c - a)
            for v in [f.x, f.y, f.z] where Int(v) >= start { acc[Int(v) - start] += fn }
        }
        normals += acc.map { simd_length($0) > 0 ? simd_normalize($0) : rig.axes.columns.2 }

        var out = mesh
        out.vertices = vertices
        out.faces = faces
        out.confidence = confidence
        out.normals = normals
        var sample = [Int32]()
        for i in 0..<n where abs(local[i].x - rig.mouth.x) < 12 && local[i].z > -12 {
            let d = seam.y(local[i].x) - local[i].y
            if d > 2, d < 5 { sample.append(Int32(i)) }
        }
        // The nostrils: skin with more skin close in front of it.
        var enclosed = [Int32: Float]()
        let nose = (0..<n).filter { abs(local[$0].x - rig.mouth.x) < 17 && local[$0].y > rig.mouth.y + 9 && local[$0].y < rig.mouth.y + 34 && local[$0].z > -22 }
        var shut = [Float](repeating: 0, count: nose.count)
        shut.withUnsafeMutableBufferPointer { S in
            DispatchQueue.concurrentPerform(iterations: nose.count) { k in
                let p = local[nose[k]], m = inverse * normals[nose[k]]
                var s: Float = 0
                for j in nose {
                    let d = local[j] - p, l = simd_length_squared(d)
                    if l > 2, l < 90, simd_dot(d, m) > 0.45 * sqrt(l) { s += 1 / l }
                }
                S[k] = s
            }
        }
        for (k, i) in nose.enumerated() where shut[k] > 0.25 {
            var s: Float = 0, w: Float = 0
            for (l, j) in nose.enumerated() where simd_distance_squared(local[i], local[j]) < 3 { s += shut[l]; w += 1 }
            let e = smoothstep((s / w - 0.55) / 1.8)
            if e > 0.01 { enclosed[Int32(i)] = e }
        }
        if CommandLine.arguments.contains("--mouth-check") { print("enclosed: \(enclosed.count) of \(nose.count), median \(shut.sorted()[shut.count / 2]), top \(shut.max() ?? 0)") }
        let pairs = (0..<n).filter { twin[$0] >= 0 }.map { (upper: Int32($0), lower: twin[$0], x: local[$0].x) }.sorted { $0.x < $1.x }
        return RigMesh(mesh: out, source: source, tags: tags, addedStart: start, paint: paint, lipSample: sample,
                       nudged: nudged, zones: zones, enclosed: enclosed, pairs: pairs)
    }

    /// Boundary loops of a set of triangles, following directed edges whose reverse is missing.
    private static func loops<S: Sequence>(_ faces: S, touching: (UInt32) -> Bool) -> [[UInt32]] where S.Element == SIMD3<UInt32> {
        var edges = Set<UInt64>(), candidates = [(UInt32, UInt32)]()
        for f in faces where touching(f.x) || touching(f.y) || touching(f.z) {
            for (a, b) in [(f.x, f.y), (f.y, f.z), (f.z, f.x)] {
                edges.insert(UInt64(a) << 32 | UInt64(b))
                if touching(a) || touching(b) { candidates.append((a, b)) }
            }
        }
        var next = [UInt32: UInt32]()
        for (a, b) in candidates where !edges.contains(UInt64(b) << 32 | UInt64(a)) { next[a] = b }
        var loops = [[UInt32]](), seen = Set<UInt32>()
        for start in next.keys.sorted() where !seen.contains(start) {
            var loop = [UInt32](), v = start
            while !seen.contains(v), let w = next[v] { seen.insert(v); loop.append(v); v = w }
            if v == start, loop.count >= 3 { loops.append(loop) }
        }
        return loops
    }
}

/// Mouth shapes as sliders: each a set of handle displacements in face millimetres.
struct MouthControls: Equatable {
    var open: Float = 0
    var upper: Float = 0
    var lower: Float = 0
    var pucker: Float = 0
    var wide: Float = 0
    var smile: Float = 0

    static let names: [(String, WritableKeyPath<MouthControls, Float>, ClosedRange<Float>)] = [
        ("Open", \.open, 0...1), ("Upper lip", \.upper, -1...1), ("Lower lip", \.lower, -1...1),
        ("Pucker", \.pucker, 0...1), ("Wide", \.wide, 0...1), ("Smile", \.smile, 0...1),
    ]

    var isZero: Bool { self == MouthControls() }

    func handles() -> [SIMD3<Float>] {
        var d = [SIMD3<Float>](repeating: .zero, count: FaceHandle.count)
        func corners(_ v: SIMD3<Float>) {
            d[FaceHandle.mouthLeft.rawValue] += v
            d[FaceHandle.mouthRight.rawValue] += SIMD3(-v.x, v.y, v.z)
        }
        func lip(_ list: [FaceHandle], _ v: SIMD3<Float>, profile: Bool = true) {
            for (i, h) in list.enumerated() { d[h.rawValue] += v * (profile ? FaceHandle.lipProfile[i] : 1) }
        }
        // Open: the jaw swings down; the lips relax and the corners narrow a little.
        d[FaceHandle.chin.rawValue].y -= 22 * open
        lip(FaceHandle.lower, SIMD3(0, -1.5, 0.3) * open)
        lip(FaceHandle.upper, SIMD3(0, 1.0, 0) * open)
        corners(SIMD3(-1.5, -1.0, 0) * open)
        // Upper and lower lip: raise or drop, curling out a little as they go.
        lip(FaceHandle.upper, SIMD3(0, 4, 0.8) * upper)
        lip(FaceHandle.lower, SIMD3(0, -4, 1.2) * lower)
        // Pucker: corners in, lips forward and rounded.
        corners(SIMD3(-7, 0, 4) * pucker)
        lip(FaceHandle.upper, SIMD3(0, -0.8, 5) * pucker)
        lip(FaceHandle.lower, SIMD3(0, 0.8, 5) * pucker)
        // Wide: corners out and back, lips flat against the teeth.
        corners(SIMD3(5, 1, -1.5) * wide)
        lip(FaceHandle.upper, SIMD3(0, 0.6, -1) * wide)
        lip(FaceHandle.lower, SIMD3(0, -0.6, -1) * wide)
        if smile != 0 {
            for (k, v) in Expression.smile.handles().enumerated() { d[k] += v * smile }
        }
        return d
    }
}
