import Foundation
import simd

/// Everything the face can do at one moment, in face millimetres and radians.
struct FaceState {
    var handles = [SIMD3<Float>](repeating: .zero, count: FaceHandle.count)
    /// Lids: 0 as scanned, 1 shut, a little below 0 wide open. Left eye, right eye.
    var blink = SIMD2<Float>.zero
    /// Where the eyes point: right-handed yaw (+ toward the subject's left) and pitch (+ up).
    var gaze = SIMD2<Float>.zero
    /// Head turn about the neck: pitch (+ nods down), yaw (+ to the subject's left), roll.
    var head = SIMD3<Float>.zero
    /// 1 presses the lips together whatever the jaw does (m, b, p).
    var seal: Float = 0
    /// Tongue tip: raise (0 resting, 1 at the ridge behind the teeth) and forward (1 between the teeth).
    var tongue = SIMD2<Float>.zero

    func scaled(_ k: Float) -> FaceState {
        var s = self
        for i in s.handles.indices { s.handles[i] *= k }
        s.blink *= k; s.gaze *= k; s.head *= k; s.seal *= k; s.tongue *= k
        return s
    }

    static func + (a: FaceState, b: FaceState) -> FaceState {
        var s = a
        for k in s.handles.indices { s.handles[k] += b.handles[k] }
        s.blink += b.blink; s.gaze += b.gaze; s.head += b.head; s.seal = max(a.seal, b.seal); s.tongue += b.tongue
        return s
    }
}

// The rig evaluated on one mesh. Weights are stored for the vertices the rig can reach, so a new
// pose costs one weighted sum per vertex, then normals from the moved triangles.
final class FaceField: @unchecked Sendable {
    typealias Point = SIMD3<Float>
    let rig: FaceRig
    let rigged: RigMesh
    /// Handle rest positions in face millimetres, on the surface.
    private(set) var anchors: [Point] = []
    /// Moving vertices, as indices into the mesh.
    let active: [Int32]
    let restPositions: [Point]
    let restNormals: [Point]
    private let local: [Point]
    private var weights: [Float]
    private var jaw: [Float]
    private let eye: [Int8]
    private var slot: [Int32]
    private var anchorSlot: [Int] = []
    // Moving triangles and, per vertex, which triangles touch it.
    private let faces: [SIMD3<Int32>]
    private let faceStart: [Int32]
    private let faceList: [Int32]
    private let rest: [Point]           // positions of all vertices the moving triangles use
    private var restShape: [Point] = [] // triangle-based normals at rest
    private let stations: [(upper: Int, lower: Int)]

    init(rig: FaceRig, rigged: RigMesh) {
        self.rig = rig
        self.rigged = rigged
        let mesh = rigged.mesh, K = FaceHandle.count
        restPositions = mesh.vertices
        restNormals = mesh.shadingNormals()
        let inverse = rig.axes.transpose
        var idx = [Int32](), loc = [Point](), w = [Float](), jw = [Float](), ey = [Int8]()
        var slot = [Int32](repeating: -1, count: mesh.vertices.count)
        var here = [Float](repeating: 0, count: K)
        for (i, v) in mesh.vertices.enumerated() {
            let p = inverse * (v - rig.origin) / rig.scale
            guard p.z > -100, abs(p.x) < 110, p.y < 75, p.y > -180 else { continue }
            let j = rig.weights(p, rigged.tags[i], into: &here)
            var e: Int8 = -1
            for (k, fit) in rig.eyes.enumerated() where !rigged.tags[i].interior && p.x > fit.x0 && p.x < fit.x1 && abs(p.y - fit.center.y) < 18 && p.z > fit.center.z - 3 {
                e = Int8(k)
            }
            guard e >= 0 || j > 2e-4 || here.contains(where: { abs($0) > 2e-4 }) else { continue }
            slot[i] = Int32(idx.count)
            idx.append(Int32(i)); loc.append(p); jw.append(j); w += here; ey.append(e)
        }
        active = idx; local = loc; weights = w; jaw = jw; eye = ey
        self.slot = slot
        // Triangles with a moving corner. Fixed corners are appended after the moving vertices.
        var tris = [SIMD3<Int32>](), all = loc, extra = [Int32: Int32]()
        for f in mesh.faces where slot[Int(f.x)] >= 0 || slot[Int(f.y)] >= 0 || slot[Int(f.z)] >= 0 {
            var t = SIMD3<Int32>()
            for k in 0..<3 {
                let v = Int(f[k])
                if slot[v] >= 0 { t[k] = slot[v] } else if let e = extra[Int32(v)] { t[k] = e } else {
                    t[k] = Int32(all.count); extra[Int32(v)] = t[k]
                    all.append(inverse * (mesh.vertices[v] - rig.origin) / rig.scale)
                }
            }
            tris.append(t)
        }
        faces = tris; rest = all
        let n = idx.count
        var start = [Int32](repeating: 0, count: n + 1)
        for t in tris { for k in 0..<3 where Int(t[k]) < n { start[Int(t[k]) + 1] += 1 } }
        for i in 0..<n { start[i + 1] += start[i] }
        var fill = start, list = [Int32](repeating: 0, count: Int(start[n]))
        for (fi, t) in tris.enumerated() { for k in 0..<3 where Int(t[k]) < n { list[Int(fill[Int(t[k])])] = Int32(fi); fill[Int(t[k])] += 1 } }
        faceStart = start; faceList = list
        stations = FaceHandle.lipSpan.compactMap { u in
            let x = rig.mouth.x + u * (u >= 0 ? rig.cutHi - rig.mouth.x : rig.mouth.x - rig.cutLo)
            guard let p = rigged.pairs.min(by: { abs($0.x - x) < abs($1.x - x) }) else { return nil }
            let a = Int(slot[Int(p.upper)]), b = Int(slot[Int(p.lower)])
            return a >= 0 && b >= 0 ? (a, b) : nil
        }
        spreadCorners()
        restShape = shape(rest)
        // Handles sit on the front surface above their anchor point.
        for (k, a) in rig.anchors().enumerated() {
            let want = rig.anchorTag(k)
            var best = -1, score = Float.infinity
            for s in 0..<n where !rigged.tags[Int(active[s])].interior && Int(active[s]) < rigged.addedStart {
                let p = local[s], d = simd_distance_squared(SIMD2(p.x, p.y), a)
                guard d < 9 else { continue }
                if !want.lower.isNaN, abs(rig.lowerness(p, rigged.tags[Int(active[s])]) - want.lower) > 0.5 { continue }
                let c = d - p.z
                if c < score { score = c; best = s }
            }
            anchorSlot.append(best)
            anchors.append(best >= 0 ? local[best] : Point(a.x, a.y, 0))
        }
    }

    var activeCount: Int { active.count }

    // The cut makes the jaw weight jump from 0 to 1 at the corners of the mouth. Diffuse it over
    // the skin there, along the surface and so never across the open lips: that is what rounds
    // the corners when the mouth opens.
    private func spreadCorners() {
        let K = FaceHandle.count, n = active.count
        let corners = [SIMD2(rig.cutLo, rig.seam.y(rig.cutLo)), SIMD2(rig.cutHi, rig.seam.y(rig.cutHi))]
        var region = [Int](), amount = [Float]()
        for s in 0..<n {
            let p = local[s]
            guard p.z > -70 else { continue }
            let d = corners.map { simd_distance(SIMD2(p.x, p.y), $0) }.min()!
            let m = 1 - smoothstep((d - 6) / 12)
            if m > 0.01 { region.append(s); amount.append(m) }
        }
        var neighbours = [[Int32]]()
        for s in region {
            var set = Set<Int32>()
            for q in faceStart[s]..<faceStart[s + 1] {
                let t = faces[Int(faceList[Int(q)])]
                for k in 0..<3 where Int(t[k]) != s && Int(t[k]) < n { set.insert(t[k]) }
            }
            neighbours.append(Array(set))
        }
        let columns = [12] + Array(13..<K)
        for k in columns {
            var v = k == 12 ? jaw : (0..<n).map { weights[$0 * K + k] }
            var next = v
            for _ in 0..<(k == 12 ? 45 : 60) {
                for (r, s) in region.enumerated() where !neighbours[r].isEmpty {
                    var sum: Float = 0
                    for q in neighbours[r] { sum += v[Int(q)] }
                    next[s] = v[s] + 0.8 * amount[r] * (sum / Float(neighbours[r].count) - v[s])
                }
                swap(&v, &next)
                for s in region { next[s] = v[s] }
            }
            if k == 12 { jaw = v } else { for s in region { weights[s * K + k] = v[s] } }
        }
    }

    // MARK: posing

    private struct Solved {
        var linear: [(Int, Point)]
        var angle: Float
        var close: SIMD2<Float>
    }

    private func place(_ s: Int, _ q: Solved) -> Point {
        let K = FaceHandle.count, p = local[s]
        var d = Point.zero
        for (k, v) in q.linear { d += weights[s * K + k] * v }
        if eye[s] >= 0 {
            let c = q.close[Int(eye[s])]
            if c != 0 { d += rig.eyes[Int(eye[s])].lids(p, c, rim: Int(active[s]) >= rigged.addedStart) - p }
        }
        return rig.hinge + FaceRig.rotate(p + d - rig.hinge, jaw[s] * q.angle)
    }

    private func solve(_ state: FaceState) -> Solved {
        var h = state.handles
        let angle = rig.jawAngle(h)
        h[FaceHandle.chin.rawValue].y = 0
        var close = state.blink
        if rig.eyes.count == 2 {
            for (k, lid) in [FaceHandle.lidLeft, .lidRight].enumerated() {
                close[k] -= h[lid.rawValue].y / 9
                h[lid.rawValue].y = 0
                // The upper lid rides on the eye as it looks up and down.
                close[k] = min(1, max(-0.3, close[k] - state.gaze.y * 0.9 * (1 - min(1, max(0, close[k])))))
            }
        }
        func pack() -> Solved { Solved(linear: h.enumerated().filter { simd_length_squared($0.element) > 1e-10 }.map { ($0.offset, $0.element) }, angle: angle, close: close) }
        // Lips never pass through each other, and touch when sealed.
        if stations.count == 5 {
            for _ in 0..<3 {
                let q = pack()
                var moved = false
                for (i, s) in stations.enumerated() {
                    let gap = place(s.upper, q).y - place(s.lower, q).y
                    let want = max(gap * (1 - state.seal) - 0.25 * state.seal, -0.25)
                    let fix = gap - want
                    guard abs(fix) > 0.02 else { continue }
                    h[FaceHandle.upper[i].rawValue].y -= 0.3 * fix
                    h[FaceHandle.lower[i].rawValue].y += 0.7 * fix
                    moved = true
                }
                if !moved { break }
            }
        }
        return pack()
    }

    func jawAngle(_ state: FaceState) -> Float { rig.jawAngle(state.handles) }
    func lidClose(_ state: FaceState) -> SIMD2<Float> { solve(state).close }

    /// Displacement (face millimetres) of every handle's anchor under the state.
    func displacements(_ state: FaceState) -> [Point] {
        let q = solve(state)
        return anchorSlot.indices.map { anchorSlot[$0] >= 0 ? place(anchorSlot[$0], q) - local[anchorSlot[$0]] : .zero }
    }

    /// Change of handle k's pose that moves its anchor by `delta`.
    func poseChange(_ k: Int, moving delta: Point) -> Point {
        let s = anchorSlot[k]
        if (FaceHandle.lidLeft.rawValue...FaceHandle.lidRight.rawValue).contains(k) { return delta }
        let w = s < 0 ? 1 : k == FaceHandle.chin.rawValue ? jaw[s] : weights[s * FaceHandle.count + k]
        return delta / max(0.15, w)
    }

    // Area-weighted normals of the moving vertices from the triangles around them.
    private func shape(_ p: [Point]) -> [Point] {
        let n = active.count
        var flat = [Point](repeating: .zero, count: faces.count), out = [Point](repeating: .zero, count: n)
        p.withUnsafeBufferPointer { P in
            flat.withUnsafeMutableBufferPointer { F in
                faces.withUnsafeBufferPointer { T in
                    DispatchQueue.concurrentPerform(iterations: 16) { c in
                        for i in T.count * c / 16 ..< T.count * (c + 1) / 16 {
                            let a = P[Int(T[i].x)]
                            F[i] = simd_cross(P[Int(T[i].y)] - a, P[Int(T[i].z)] - a)
                        }
                    }
                }
            }
        }
        out.withUnsafeMutableBufferPointer { O in
        flat.withUnsafeBufferPointer { F in
        faceStart.withUnsafeBufferPointer { S in
        faceList.withUnsafeBufferPointer { L in
            DispatchQueue.concurrentPerform(iterations: 16) { c in
                for i in n * c / 16 ..< n * (c + 1) / 16 {
                    var s = Point.zero
                    for q in S[i]..<S[i + 1] { s += F[Int(L[Int(q)])] }
                    let l = simd_length(s)
                    O[i] = l > 1e-9 ? s / l : Point(0, 0, 1)
                }
            }
        }}}}
        return out
    }

    /// Write the moved vertices (world metres) into full-mesh position and normal arrays.
    func apply(_ state: FaceState, positions P: UnsafeMutablePointer<Point>, normals N: UnsafeMutablePointer<Point>) {
        let q = solve(state), n = active.count
        var moved = rest
        moved.withUnsafeMutableBufferPointer { M in
            DispatchQueue.concurrentPerform(iterations: 16) { c in
                for s in n * c / 16 ..< n * (c + 1) / 16 { M[s] = place(s, q) }
            }
        }
        let now = shape(moved)
        let axes = rig.axes, inverse = axes.transpose, origin = rig.origin, scale = rig.scale
        DispatchQueue.concurrentPerform(iterations: 16) { c in
            for s in n * c / 16 ..< n * (c + 1) / 16 {
                let i = Int(active[s])
                P[i] = origin + axes * moved[s] * scale
                // Turn the scan's smooth normal the way the triangles around it turned.
                let a = restShape[s], b = now[s], m = inverse * restNormals[i]
                let v = simd_cross(a, b), k = simd_dot(a, b)
                N[i] = k > -0.95 ? axes * simd_normalize(m * k + simd_cross(v, m) + v * (simd_dot(v, m) / (1 + k))) : axes * b
            }
        }
    }
}
