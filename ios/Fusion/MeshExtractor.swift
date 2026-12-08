// Fused volume -> closed, printable mesh. Port of python/headscan/mesh.py. Marching cubes is done
// by tracing each cell's contour loops instead of skimage's lookup tables, so triangle counts
// and saddle choices differ slightly; the surface is the same to well under a voxel.
//
// Closing rule (unchanged): never-seen voxels count as solid, observed empty space and the
// observed surface band keep their values, a flat cut below the chin makes the base, and the
// volume is padded with "empty" so the surface is always closed.

import Foundation
import Metal
import simd

struct FusedMesh {
    var vertices: [SIMD3<Float>]       // world frame, metres
    var faces: [SIMD3<UInt32>]
    var confidence: [Float]            // 0 = hole-filled, 1 = well observed
    var cutHeight: Double
    var up: SIMD3<Double>

    var isEmpty: Bool { faces.isEmpty }
}

extension FusionEngine {
    func extractMesh(neckCutBelowTop: Double = 0.25, minWeight: Float = 0.5, smoothIters: Int = 10) -> FusedMesh? {
        let nx = Int(dims.x), ny = Int(dims.y), nz = Int(dims.z)
        let nv = nx * ny * nz
        let T = tsdf.contents().bindMemory(to: Float.self, capacity: nv)
        let W = weight.contents().bindMemory(to: Float.self, capacity: nv)
        let vs = params.voxel
        let upN = simd_normalize(up)

        // highest observed surface voxel along up -> cut height (99.9th percentile, as in Python)
        var heights: [Double] = []
        heights.reserveCapacity(1 << 20)
        for i in 0..<nx {
            let px = origin.x + (Double(i) + 0.5) * vs
            for j in 0..<ny {
                let py = origin.y + (Double(j) + 0.5) * vs
                let row = (i * ny + j) * nz
                for k in 0..<nz where W[row + k] >= minWeight && abs(T[row + k]) < 0.5 {
                    let pz = origin.z + (Double(k) + 0.5) * vs
                    heights.append(px * upN.x + py * upN.y + pz * upN.z)
                }
            }
        }
        guard !heights.isEmpty else { return nil }
        let cut = FusionMath.percentile(heights, 99.9) - neckCutBelowTop

        guard let field = closedField(cut: cut, minWeight: minWeight) else { return nil }
        let F = field.contents().bindMemory(to: Float.self, capacity: nv)
        var mesh = MarchingCubes.extract(F, nx: nx, ny: ny, nz: nz, origin: origin, voxel: vs)
        guard !mesh.faces.isEmpty else { return nil }

        func conf(_ p: SIMD3<Float>) -> Float {
            let g = (SIMD3<Double>(p) - origin) / vs - 0.5
            let i = min(max(Int(g.x.rounded(.toNearestOrEven)), 0), nx - 1)
            let j = min(max(Int(g.y.rounded(.toNearestOrEven)), 0), ny - 1)
            let k = min(max(Int(g.z.rounded(.toNearestOrEven)), 0), nz - 1)
            return min(max(W[(i * ny + j) * nz + k] / 8, 0), 1)
        }
        mesh = MeshOps.keepMostObserved(mesh, confidence: conf)
        if MeshOps.signedVolume(mesh) < 0 { mesh.faces = mesh.faces.map { SIMD3($0.x, $0.z, $0.y) } }
        let c = mesh.vertices.map(conf)
        let upF = SIMD3<Float>(upN)
        let pinned = mesh.vertices.map { abs(Double(simd_dot($0, upF)) - cut) < 1.5 * vs }
        if smoothIters > 0 { MeshOps.smoothUnconfident(&mesh, confidence: c, pinned: pinned, iters: smoothIters) }
        return FusedMesh(vertices: mesh.vertices, faces: mesh.faces, confidence: c, cutHeight: cut, up: upN)
    }

    /// mesh.closed_field on the GPU: unseen -> solid, Gaussian-blurred where data is thin, cut plane.
    private func closedField(cut: Double, minWeight: Float) -> MTLBuffer? {
        let nx = Int(dims.x), ny = Int(dims.y), nz = Int(dims.z)
        let nv = nx * ny * nz
        guard let F = device.makeBuffer(length: nv * 4, options: .storageModeShared),
              let A = device.makeBuffer(length: nv * 4, options: .storageModeShared),
              let B = device.makeBuffer(length: nv * 4, options: .storageModeShared),
              let lib = try? device.makeLibrary(source: FusionShaders.source, options: nil),
              let queue = device.makeCommandQueue(), let cb = queue.makeCommandBuffer() else { return nil }
        func pipe(_ n: String) -> MTLComputePipelineState { try! device.makeComputePipelineState(function: lib.makeFunction(name: n)!) }

        // scipy.ndimage.gaussian_filter(sigma=1.5): radius int(4 * 1.5 + 0.5) = 6, normalised taps
        let sigma = 1.5, radius = 6
        var taps = (-radius...radius).map { Float(exp(-0.5 * Double($0 * $0) / (sigma * sigma))) }
        let sum = taps.reduce(0, +)
        taps = taps.map { $0 / sum }

        var mw = minWeight
        var n = UInt32(nv)
        let e0 = cb.makeComputeCommandEncoder()!
        let p0 = pipe("closed_init")
        e0.setComputePipelineState(p0)
        e0.setBuffer(tsdf, offset: 0, index: 0); e0.setBuffer(weight, offset: 0, index: 1); e0.setBuffer(F, offset: 0, index: 2)
        e0.setBytes(&mw, length: 4, index: 3); e0.setBytes(&n, length: 4, index: 4)
        e0.dispatchThreads(MTLSize(width: nv, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        e0.endEncoding()

        let blur = pipe("blur_axis")
        var r = Int32(radius)
        let grid = MTLSize(width: nz, height: ny, depth: nx)
        let tg = MTLSize(width: 32, height: 4, depth: 1)
        for (axis, (src, dst)) in [(F, A), (A, B), (B, A)].enumerated() {
            var da = SIMD4<Int32>(Int32(nx), Int32(ny), Int32(nz), Int32(axis))
            let e = cb.makeComputeCommandEncoder()!
            e.setComputePipelineState(blur)
            e.setBuffer(src, offset: 0, index: 0); e.setBuffer(dst, offset: 0, index: 1)
            e.setBytes(&da, length: 16, index: 2); e.setBytes(&taps, length: taps.count * 4, index: 3)
            e.setBytes(&r, length: 4, index: 4)
            e.dispatchThreads(grid, threadsPerThreadgroup: tg)
            e.endEncoding()
        }

        var vp = volGPU
        let u = simd_normalize(up)
        var upCut = SIMD4<Float>(Float(u.x), Float(u.y), Float(u.z), Float(cut))
        let e2 = cb.makeComputeCommandEncoder()!
        e2.setComputePipelineState(pipe("blend_cut"))
        e2.setBuffer(F, offset: 0, index: 0); e2.setBuffer(A, offset: 0, index: 1); e2.setBuffer(weight, offset: 0, index: 2)
        e2.setBuffer(B, offset: 0, index: 3)
        e2.setBytes(&vp, length: MemoryLayout<VolGPU>.size, index: 4); e2.setBytes(&upCut, length: 16, index: 5)
        e2.dispatchThreads(grid, threadsPerThreadgroup: tg)
        e2.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return B
    }
}

// MARK: - marching cubes

/// Marching cubes without lookup tables: in each cell the surface's boundary loops are traced face
/// by face, then fanned into triangles. Every face decides its own ambiguous (saddle) case from its
/// four values alone, so the two cells sharing a face always agree, and every segment is directed
/// with the inside on a fixed side. Result: closed, manifold, consistently oriented (normals point
/// from negative to positive), vertices shared through the grid edges they lie on.
enum MarchingCubes {
    // corner c = (c & 1, (c >> 1) & 1, (c >> 2) & 1); edges as (corner a, corner b, axis)
    static let edges: [(Int, Int)] = [(0, 1), (2, 3), (4, 5), (6, 7),     // along x
                                      (0, 2), (1, 3), (4, 6), (5, 7),     // along y
                                      (0, 4), (1, 5), (2, 6), (3, 7)]     // along z
    /// Faces: corners counter-clockwise seen from outside the cube.
    static let faces: [[Int]] = [[0, 4, 6, 2], [1, 3, 7, 5],    // x = 0, x = 1
                                 [0, 1, 5, 4], [2, 6, 7, 3],    // y = 0, y = 1
                                 [0, 2, 3, 1], [4, 5, 7, 6]]    // z = 0, z = 1
    static let edgeOf: [[Int]] = {
        var m = [[Int]](repeating: [Int](repeating: -1, count: 8), count: 8)
        for (e, (a, b)) in edges.enumerated() { m[a][b] = e; m[b][a] = e }
        return m
    }()
    static let faceEdges: [[Int]] = faces.map { f in (0..<4).map { edgeOf[f[$0]][f[($0 + 1) % 4]] } }

    /// Isosurface F = 0 of a field that is negative inside, with an implicit 1-voxel border of +1
    /// (so the result is closed). F is indexed (i * ny + j) * nz + k. Positions: world metres.
    static func extract(_ F: UnsafePointer<Float>, nx: Int, ny: Int, nz: Int,
                        origin: SIMD3<Double>, voxel: Double) -> (vertices: [SIMD3<Float>], faces: [SIMD3<UInt32>]) {
        let Nx = nx + 2, Ny = ny + 2, Nz = nz + 2      // padded grid points
        @inline(__always) func f(_ i: Int, _ j: Int, _ k: Int) -> Float {
            if i == 0 || j == 0 || k == 0 || i == Nx - 1 || j == Ny - 1 || k == Nz - 1 { return 1 }
            return F[((i - 1) * ny + (j - 1)) * nz + (k - 1)]
        }
        var vertices: [SIMD3<Float>] = []
        var tris: [SIMD3<UInt32>] = []
        let plane = Ny * Nz
        // vertex index per grid edge: x-edges leaving plane i; y- and z-edges in planes i and i + 1
        var xE = [Int32](repeating: -1, count: plane)
        var yA = [Int32](repeating: -1, count: plane), zA = [Int32](repeating: -1, count: plane)
        var yB = [Int32](repeating: -1, count: plane), zB = [Int32](repeating: -1, count: plane)
        let o = SIMD3<Float>(origin) - Float(voxel) * 0.5      // padded index p -> origin + (p - 1 + 0.5) * voxel
        let vsz = Float(voxel)
        let corner: [SIMD3<Int>] = (0..<8).map { SIMD3($0 & 1, ($0 >> 1) & 1, ($0 >> 2) & 1) }

        var v = [Float](repeating: 0, count: 8)
        var next = [Int](repeating: -1, count: 12)
        var vid = [Int32](repeating: -1, count: 12)
        var loop: [Int32] = []
        loop.reserveCapacity(12)
        for i in 0..<(Nx - 1) {
            for j in 0..<(Ny - 1) {
                for k in 0..<(Nz - 1) {
                    var mask = 0
                    for c in 0..<8 {
                        let val = f(i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1))
                        v[c] = val
                        if val < 0 { mask |= 1 << c }
                    }
                    if mask == 0 || mask == 255 { continue }
                    @inline(__always) func neg(_ c: Int) -> Bool { (mask >> c) & 1 == 1 }
                    for e in 0..<12 { next[e] = -1; vid[e] = -1 }
                    var saddle = false
                    // directed segments per face: from the crossing entered outside -> inside (going
                    // counter-clockwise) to the one left inside -> outside
                    for (fi, fc) in faces.enumerated() {
                        let fe = faceEdges[fi]
                        var cross = 0
                        for q in 0..<4 where neg(fc[q]) != neg(fc[(q + 1) % 4]) { cross += 1 }
                        if cross == 2 {
                            var inE = -1, outE = -1
                            for q in 0..<4 where neg(fc[q]) != neg(fc[(q + 1) % 4]) {
                                if neg(fc[(q + 1) % 4]) { inE = fe[q] } else { outE = fe[q] }
                            }
                            next[inE] = outE
                        } else if cross == 4 {
                            saddle = true
                            // saddle: inside diagonal joined iff its corner product beats the other's
                            // (asymptotic decider; symmetric, so both cells sharing the face agree)
                            let n0 = neg(fc[0])
                            let pIn = n0 ? v[fc[0]] * v[fc[2]] : v[fc[1]] * v[fc[3]]
                            let pOut = n0 ? v[fc[1]] * v[fc[3]] : v[fc[0]] * v[fc[2]]
                            let cutInside = !(pIn > pOut)       // inside corners separated -> cut them off
                            for q in 0..<4 where neg(fc[q]) == cutInside {
                                let before = fe[(q + 3) % 4], after = fe[q]
                                if cutInside { next[before] = after } else { next[after] = before }
                            }
                        }
                    }
                    // vertices on crossing edges (shared with neighbouring cells)
                    for e in 0..<12 where next[e] >= 0 {
                        let (a, b) = edges[e]
                        let ca = corner[a]
                        let gi = i + ca.x, gj = j + ca.y, gk = k + ca.z
                        let slot = gj * Nz + gk
                        let axis = e / 4
                        var idx: Int32
                        if axis == 0 { idx = xE[slot] } else if ca.x == 0 { idx = axis == 1 ? yA[slot] : zA[slot] } else { idx = axis == 1 ? yB[slot] : zB[slot] }
                        if idx < 0 {
                            let t = v[a] / (v[a] - v[b])
                            var p = SIMD3<Float>(Float(gi), Float(gj), Float(gk))
                            p[axis] += t
                            idx = Int32(vertices.count)
                            vertices.append(o + p * vsz)
                            if axis == 0 { xE[slot] = idx } else if ca.x == 0 {
                                if axis == 1 { yA[slot] = idx } else { zA[slot] = idx }
                            } else {
                                if axis == 1 { yB[slot] = idx } else { zB[slot] = idx }
                            }
                        }
                        vid[e] = idx
                    }
                    // trace loops and fan them
                    for start in 0..<12 where next[start] >= 0 {
                        loop.removeAll(keepingCapacity: true)
                        var e = start
                        while next[e] >= 0 {
                            loop.append(vid[e])
                            let n = next[e]
                            next[e] = -1
                            e = n
                        }
                        if loop.count < 3 { continue }
                        if saddle && loop.count > 3 {
                            // a loop can visit a saddle face twice; a plain fan could then put a
                            // diagonal between two vertices of that face, which the neighbouring
                            // cell may use too. Fan around a centre vertex of this cell instead.
                            var c = SIMD3<Float>(0, 0, 0)
                            for q in loop { c += vertices[Int(q)] }
                            let ci = UInt32(vertices.count)
                            vertices.append(c / Float(loop.count))
                            for q in 0..<loop.count {
                                tris.append(SIMD3(ci, UInt32(loop[q]), UInt32(loop[(q + 1) % loop.count])))
                            }
                        } else {
                            for q in 1..<(loop.count - 1) {
                                tris.append(SIMD3(UInt32(loop[0]), UInt32(loop[q]), UInt32(loop[q + 1])))
                            }
                        }
                    }
                }
            }
            // move on to the next slab of cells
            swap(&yA, &yB); swap(&zA, &zB)
            for q in 0..<plane { yB[q] = -1; zB[q] = -1; xE[q] = -1 }
        }
        return (vertices, tris)
    }
}

// MARK: - mesh clean-up

enum MeshOps {
    typealias Mesh = (vertices: [SIMD3<Float>], faces: [SIMD3<UInt32>])

    static func signedVolume(_ m: Mesh) -> Double {
        var s = 0.0
        for f in m.faces {
            let a = SIMD3<Double>(m.vertices[Int(f.x)]), b = SIMD3<Double>(m.vertices[Int(f.y)]), c = SIMD3<Double>(m.vertices[Int(f.z)])
            s += simd_dot(a, simd_cross(b, c))
        }
        return s / 6
    }

    /// Keep the connected piece with the most observed area (area x confidence at face centres):
    /// never-seen pockets at the volume edge are solid too and can be bigger than the head.
    static func keepMostObserved(_ m: Mesh, confidence: (SIMD3<Float>) -> Float) -> Mesh {
        var parent = Array(0..<m.vertices.count)
        func find(_ x: Int) -> Int {
            var r = x
            while parent[r] != r { r = parent[r] }
            var y = x
            while parent[y] != r { let n = parent[y]; parent[y] = r; y = n }
            return r
        }
        for f in m.faces {
            let a = find(Int(f.x)), b = find(Int(f.y)), c = find(Int(f.z))
            parent[b] = a
            parent[find(c)] = a
        }
        var score: [Int: Double] = [:]
        for f in m.faces {
            let a = m.vertices[Int(f.x)], b = m.vertices[Int(f.y)], c = m.vertices[Int(f.z)]
            let area = Double(simd_length(simd_cross(b - a, c - a))) / 2
            score[find(Int(f.x)), default: 0] += area * Double(confidence((a + b + c) / 3))
        }
        guard score.count > 1, let best = score.max(by: { $0.value < $1.value })?.key else { return m }
        var remap = [Int32](repeating: -1, count: m.vertices.count)
        var verts: [SIMD3<Float>] = []
        var faces: [SIMD3<UInt32>] = []
        for f in m.faces where find(Int(f.x)) == best {
            var idx = SIMD3<UInt32>(0, 0, 0)
            for c in 0..<3 {
                let v = Int(f[c])
                if remap[v] < 0 { remap[v] = Int32(verts.count); verts.append(m.vertices[v]) }
                idx[c] = UInt32(remap[v])
            }
            faces.append(idx)
        }
        return (verts, faces)
    }

    /// Laplacian smoothing that moves low-confidence (hole-filled) vertices only.
    static func smoothUnconfident(_ m: inout Mesh, confidence: [Float], pinned: [Bool], iters: Int) {
        let n = m.vertices.count
        var pairs: [(Int32, Int32)] = []
        pairs.reserveCapacity(m.faces.count * 6)
        for f in m.faces {
            let a = Int32(f.x), b = Int32(f.y), c = Int32(f.z)
            pairs += [(a, b), (b, a), (b, c), (c, b), (c, a), (a, c)]
        }
        pairs.sort { $0.0 != $1.0 ? $0.0 < $1.0 : $0.1 < $1.1 }
        var start = [Int](repeating: 0, count: n + 1)
        var nbr: [Int32] = []
        nbr.reserveCapacity(pairs.count / 2)
        var last: (Int32, Int32) = (-1, -1)
        for p in pairs where !(p.0 == last.0 && p.1 == last.1) {
            nbr.append(p.1)
            start[Int(p.0) + 1] += 1
            last = p
        }
        for i in 0..<n { start[i + 1] += start[i] }
        let alpha = (0..<n).map { pinned[$0] ? Float(0) : (1 - confidence[$0]) * 0.6 }
        var v = m.vertices
        for _ in 0..<iters {
            var nv = v
            for i in 0..<n where alpha[i] > 0 && start[i + 1] > start[i] {
                var s = SIMD3<Float>(0, 0, 0)
                for q in start[i]..<start[i + 1] { s += v[Int(nbr[q])] }
                let mean = s / Float(start[i + 1] - start[i])
                nv[i] = v[i] + alpha[i] * (mean - v[i])
            }
            v = nv
        }
        m.vertices = v
    }
}

// MARK: - export

extension FusedMesh {
    /// Copy in millimetres, z up, base on z = 0, centred in x/y (mesh.to_print_frame).
    func printFrameVertices() -> [SIMD3<Float>] {
        let z = up
        var x = abs(z.z) < 0.9 ? simd_cross(SIMD3<Double>(0, 0, 1), z) : SIMD3<Double>(1, 0, 0)
        x -= z * simd_dot(x, z)
        x = simd_normalize(x)
        let y = simd_cross(z, x)
        var out = vertices.map { p -> SIMD3<Float> in
            let q = SIMD3<Double>(p)
            return SIMD3<Float>(SIMD3(simd_dot(x, q), simd_dot(y, q), simd_dot(z, q)) * 1000)
        }
        let minZ = out.map(\.z).min() ?? 0
        var mean = SIMD2<Double>(0, 0)
        for p in out { mean += SIMD2(Double(p.x), Double(p.y)) }
        mean /= Double(max(out.count, 1))
        for i in out.indices { out[i] -= SIMD3(Float(mean.x), Float(mean.y), minZ) }
        return out
    }

    /// Binary STL in millimetres (print frame).
    func stlData() -> Data {
        let v = printFrameVertices()
        var d = Data(count: 80)
        func put<T>(_ x: T) { withUnsafeBytes(of: x) { d.append(contentsOf: $0) } }
        put(UInt32(faces.count).littleEndian)
        for f in faces {
            let a = v[Int(f.x)], b = v[Int(f.y)], c = v[Int(f.z)]
            let nrm = simd_normalize(simd_cross(b - a, c - a))
            for p in [nrm.x.isFinite ? nrm : .zero, a, b, c] {
                put(p.x.bitPattern.littleEndian); put(p.y.bitPattern.littleEndian); put(p.z.bitPattern.littleEndian)
            }
            put(UInt16(0))
        }
        return d
    }

    /// Binary PLY in world metres with per-vertex confidence (same frame as reconstruct.py's head.ply).
    func plyData() -> Data {
        var d = Data("""
        ply
        format binary_little_endian 1.0
        comment Facer fused head, world frame, metres
        element vertex \(vertices.count)
        property float x
        property float y
        property float z
        property float confidence
        element face \(faces.count)
        property list uchar int vertex_indices
        end_header

        """.utf8)
        func put<T>(_ x: T) { withUnsafeBytes(of: x) { d.append(contentsOf: $0) } }
        for (p, c) in zip(vertices, confidence) {
            put(p.x.bitPattern.littleEndian); put(p.y.bitPattern.littleEndian); put(p.z.bitPattern.littleEndian)
            put(c.bitPattern.littleEndian)
        }
        for f in faces {
            put(UInt8(3)); put(Int32(f.x).littleEndian); put(Int32(f.y).littleEndian); put(Int32(f.z).littleEndian)
        }
        return d
    }

    /// Smooth per-vertex normals (area-weighted), world frame.
    func vertexNormals() -> [SIMD3<Float>] {
        var n = [SIMD3<Float>](repeating: .zero, count: vertices.count)
        for f in faces {
            let a = vertices[Int(f.x)], b = vertices[Int(f.y)], c = vertices[Int(f.z)]
            let fn = simd_cross(b - a, c - a)
            n[Int(f.x)] += fn; n[Int(f.y)] += fn; n[Int(f.z)] += fn
        }
        return n.map { simd_length($0) > 0 ? simd_normalize($0) : SIMD3(0, 1, 0) }
    }
}

// MARK: - reading back

extension FusedMesh {
    /// Reads a PLY written by plyData() (and only that layout).
    init?(ply d: Data, cutHeight: Double, up: SIMD3<Double>) {
        guard let end = d.range(of: Data("end_header\n".utf8)),
              let header = String(data: d.subdata(in: 0..<end.lowerBound), encoding: .utf8) else { return nil }
        var nv = 0, nf = 0
        for line in header.split(separator: "\n") {
            let w = line.split(separator: " ")
            if w.count == 3, w[0] == "element" { if w[1] == "vertex" { nv = Int(w[2]) ?? 0 } else if w[1] == "face" { nf = Int(w[2]) ?? 0 } }
        }
        let start = end.upperBound
        guard nv > 0, nf > 0, d.count - start >= nv * 16 + nf * 13 else { return nil }
        var v = [SIMD3<Float>](repeating: .zero, count: nv), c = [Float](repeating: 0, count: nv)
        var f = [SIMD3<UInt32>](repeating: .zero, count: nf)
        d.withUnsafeBytes { raw in
            let base = raw.baseAddress! + start
            func fl(_ o: Int) -> Float { Float(bitPattern: UInt32(littleEndian: (base + o).loadUnaligned(as: UInt32.self))) }
            for i in 0..<nv {
                let o = i * 16
                v[i] = SIMD3(fl(o), fl(o + 4), fl(o + 8))
                c[i] = fl(o + 12)
            }
            let fb = base + nv * 16
            for i in 0..<nf {
                let o = i * 13 + 1
                func ix(_ k: Int) -> UInt32 { UInt32(bitPattern: Int32(littleEndian: (fb + o + 4 * k).loadUnaligned(as: Int32.self))) }
                f[i] = SIMD3(ix(0), ix(1), ix(2))
            }
        }
        self.init(vertices: v, faces: f, confidence: c, cutHeight: cutHeight, up: up)
    }
}
