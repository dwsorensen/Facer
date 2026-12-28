import Foundation
import simd

/// Turns a signed distance function into triangles (surface nets), skipping empty space.
struct Shell {
    var points = [V3]()
    var faces = [SIMD3<UInt32>]()

    static func parallel(_ n: Int, _ body: (Range<Int>) -> Void) {
        let parts = min(max(1, n), 32)
        DispatchQueue.concurrentPerform(iterations: parts) { body(n * $0 / parts ..< n * ($0 + 1) / parts) }
    }

    init(lo: V3, hi: V3, step h: Float, _ f: (V3) -> Float) {
        let nx = Int((hi.x - lo.x) / h) + 2, ny = Int((hi.y - lo.y) / h) + 2, nz = Int((hi.z - lo.z) / h) + 2
        var d = [Float](repeating: 1, count: nx * ny * nz)
        let B = 6, bx = (nx + B - 1) / B, by = (ny + B - 1) / B, bz = (nz + B - 1) / B
        let far = h * Float(B) * 0.87 * 1.35 + 0.004
        d.withUnsafeMutableBufferPointer { D in
            let D = D
            Self.parallel(bx * by * bz) { range in
                for b in range {
                    let i0 = (b % bx) * B, j0 = (b / bx % by) * B, k0 = (b / (bx * by)) * B
                    let mid = f(lo + (V3(Float(i0), Float(j0), Float(k0)) + Float(B - 1) / 2) * h)
                    for k in k0..<min(k0 + B, nz) { for j in j0..<min(j0 + B, ny) { for i in i0..<min(i0 + B, nx) {
                        D[(k * ny + j) * nx + i] = abs(mid) > far ? mid : f(lo + V3(Float(i), Float(j), Float(k)) * h)
                    } } }
                }
            }
        }
        // One vertex per crossed cell, at the mean of its edge crossings.
        var id = [Int32](repeating: -1, count: nx * ny * nz)
        let corner = [0, 1, nx, nx + 1, nx * ny, nx * ny + 1, nx * ny + nx, nx * ny + nx + 1]
        let edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
        let at = (0..<8).map { V3(Float($0 & 1), Float($0 >> 1 & 1), Float($0 >> 2)) }
        var v = [Float](repeating: 0, count: 8)
        for k in 0..<nz - 1 { for j in 0..<ny - 1 { for i in 0..<nx - 1 {
            let c = (k * ny + j) * nx + i
            var inside = 0
            for q in 0..<8 { v[q] = d[c + corner[q]]; if v[q] < 0 { inside += 1 } }
            guard inside > 0, inside < 8 else { continue }
            var s = V3.zero, n: Float = 0
            for (a, b) in edges where (v[a] < 0) != (v[b] < 0) { s += mix(at[a], at[b], v[a] / (v[a] - v[b])); n += 1 }
            id[c] = Int32(points.count)
            points.append(lo + (V3(Float(i), Float(j), Float(k)) + s / n) * h)
        } } }
        for k in 1..<nz - 1 { for j in 1..<ny - 1 { for i in 1..<nx - 1 {
            let c = (k * ny + j) * nx + i, a = d[c] < 0
            for (step, u, w) in [(1, nx, nx * ny), (nx, nx * ny, 1), (nx * ny, 1, nx)] where (d[c + step] < 0) != a {
                let q = [id[c], id[c - u], id[c - u - w], id[c - w]]
                guard q.allSatisfy({ $0 >= 0 }) else { continue }
                let r = (a ? q : q.reversed()).map { UInt32($0) }
                let short = simd_distance_squared(points[Int(r[0])], points[Int(r[2])]) < simd_distance_squared(points[Int(r[1])], points[Int(r[3])])
                if short { faces.append(SIMD3(r[0], r[1], r[2])); faces.append(SIMD3(r[0], r[2], r[3])) }
                else { faces.append(SIMD3(r[0], r[1], r[3])); faces.append(SIMD3(r[1], r[2], r[3])) }
            }
        } } }
        // Pull the vertices onto the surface.
        points.withUnsafeMutableBufferPointer { P in
            let P = P, e = h * 0.3
            Self.parallel(P.count) { for i in $0 {
                for _ in 0..<2 {
                    let p = P[i], v = f(p)
                    let g = V3(f(p + V3(e, 0, 0)) - v, f(p + V3(0, e, 0)) - v, f(p + V3(0, 0, e)) - v) / e
                    let l = simd_length_squared(g)
                    if l > 0.05 { let s = g * (v / l), m = simd_length(s); P[i] = p - s * min(1, 0.5 * h / max(m, 1e-9)) }
                }
            } }
        }
    }

    /// Keep only the triangles whose corners all pass, and the points they use.
    mutating func keep(_ test: (V3) -> Bool) {
        let ok = points.map(test)
        faces = faces.filter { ok[Int($0.x)] && ok[Int($0.y)] && ok[Int($0.z)] }
        var map = [Int32](repeating: -1, count: points.count), out = [V3]()
        for (i, f) in faces.enumerated() { for k in 0..<3 {
            let v = Int(f[k])
            if map[v] < 0 { map[v] = Int32(out.count); out.append(points[v]) }
            faces[i][k] = UInt32(map[v])
        } }
        points = out
    }
}

/// Smooth value noise, about -1...1.
func noise(_ p: V3) -> Float {
    let c = floor(p), f = p - c, u = f * f * (3 - 2 * f)
    let i = SIMD3<Int32>(Int32(c.x), Int32(c.y), Int32(c.z))
    func h(_ x: Int32, _ y: Int32, _ z: Int32) -> Float {
        var n = UInt32(bitPattern: (i.x &+ x) &* 374761393 &+ (i.y &+ y) &* 668265263 &+ (i.z &+ z) &* 1440662683)
        n = (n ^ (n >> 13)) &* 1274126177
        return Float((n ^ (n >> 16)) & 0xffff) / 32767.5 - 1
    }
    let a = mix(mix(h(0, 0, 0), h(1, 0, 0), u.x), mix(h(0, 1, 0), h(1, 1, 0), u.x), u.y)
    let b = mix(mix(h(0, 0, 1), h(1, 0, 1), u.x), mix(h(0, 1, 1), h(1, 1, 1), u.x), u.y)
    return mix(a, b, u.z)
}

func smin(_ a: Float, _ b: Float, _ k: Float) -> Float {
    let h = max(k - abs(a - b), 0) / k
    return min(a, b) - h * h * k * 0.25
}
func smax(_ a: Float, _ b: Float, _ k: Float) -> Float { -smin(-a, -b, k) }
