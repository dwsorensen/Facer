// Align short segments of a scan to each other, so the start and the end agree
// (python/headscan/segments.py; keep the two in step).
//
// Frame-to-model tracking keeps neighbouring frames consistent but not distant ones: slow drift,
// and the person shifting, leave the first and second half of a real scan 1-2 mm apart, and
// re-aligning single frames to the already blurred model does not undo that. Here every ~3 s of
// frames becomes its own small model of the head, all models are aligned to each other at once
// (point-to-surface, one rigid correction per segment), and the corrections are interpolated
// over time onto the frames. The models are fused and ray-cast on the GPU one after the other;
// the solve runs on the CPU. Memory: one 150^3 volume (27 MB) plus 3.4 MB per segment.

import Foundation
import simd

enum SegmentAlign {
    static let seconds = 3.0
    static let maxSegments = 24          // longer scans get longer segments
    static let minFrames = 5             // a segment with fewer usable frames gets no model
    static let framesPerSegment = 24     // fused per segment, evenly spaced
    static let views = 4                 // ray casts that sample a segment's surface
    static let points = 4000             // surface samples per segment
    static let voxel = 0.002, half = 0.15, trunc = 0.006
    static let minPair = 200.0           // overlapping samples two segments need to be compared
    static let sigma = 0.0015, correlated = 20.0, robust = 0.002
    static let priorRot = 2.0 * .pi / 180, priorPos = 0.006
    static let maxRot = 10.0 * .pi / 180, maxPos = 0.020   // more is a failed solve
    static let unseen: Int8 = -128

    /// A surface sample relative to the head centre, and its normal.
    struct Sample { var p: SIMD3<Float>, n: SIMD3<Float> }
    /// x -> R (x - centre) + d + centre
    struct Correction { var R = matrix_identity_double3x3; var d = SIMD3<Double>.zero }
    struct Info {
        var segments = 0
        var failed = false
        var maxMM = 0.0
        var maxDeg = 0.0
    }

    static func segmentCount(duration: Double, seconds: Double) -> Int { min(maxSegments, Int(duration / seconds + 0.5)) }

    /// One byte per voxel: distance / trunc * 127, or `unseen` where hardly observed.
    static func pack(_ e: FusionEngine) -> [Int8] {
        let n = Int(e.dims.x) * Int(e.dims.y) * Int(e.dims.z)
        let T = e.tsdf.contents().bindMemory(to: Float.self, capacity: n)
        let W = e.weight.contents().bindMemory(to: Float.self, capacity: n)
        return [Int8](unsafeUninitializedCapacity: n) { q, count in
            for i in 0..<n { q[i] = W[i] <= 2 ? unseen : Int8((min(max(T[i], -1), 1) * 127).rounded(.toNearestOrEven)) }
            count = n
        }
    }

    /// Normal equations of segment k's samples against segment l's surface, for a small motion
    /// (rotation about the head centre, translation) of k; l gets the opposite sign.
    /// 28 sums: 21 upper triangle, 6 right-hand side, count.
    private static func pair(_ P: [Sample], _ q: UnsafePointer<Int8>, dim: Int, _ K: Correction, _ L: Correction,
                             into out: UnsafeMutablePointer<Double>) {
        func f3(_ m: simd_double3x3) -> simd_float3x3 { simd_float3x3(SIMD3<Float>(m.columns.0), SIMD3<Float>(m.columns.1), SIMD3<Float>(m.columns.2)) }
        let Rk = f3(K.R), dk = SIMD3<Float>(K.d), Rl = f3(L.R), dl = SIMD3<Float>(L.d), Rlt = Rl.transpose
        let inv = Float(1 / voxel), off = Float(half / voxel - 0.5), top = Float(dim - 1)
        let dd = dim * dim, tr = Float(trunc) / 127
        let scale = 1 / (sigma * sigma * correlated)
        for s in P {
            let w = Rk * s.p + dk
            let g = (Rlt * (w - dl)) * inv + off
            guard g.x >= 0, g.y >= 0, g.z >= 0, g.x < top, g.y < top, g.z < top else { continue }
            let i = Int(g.x), j = Int(g.y), k = Int(g.z)
            let a = g.x - Float(i), b = g.y - Float(j), c = g.z - Float(k)
            let o = q + i * dd + j * dim + k
            let c0 = o[0], c1 = o[1], c2 = o[dim], c3 = o[dim + 1]
            let c4 = o[dd], c5 = o[dd + 1], c6 = o[dd + dim], c7 = o[dd + dim + 1]
            if min(min(min(c0, c1), min(c2, c3)), min(min(c4, c5), min(c6, c7))) == unseen { continue }
            let v000 = Float(c0), v010 = Float(c2), v100 = Float(c4), v110 = Float(c6)
            let z00 = Float(c1) - v000, z01 = Float(c3) - v010, z10 = Float(c5) - v100, z11 = Float(c7) - v110
            // along z, then y, then x
            let e00 = v000 + z00 * c, e01 = v010 + z01 * c, e10 = v100 + z10 * c, e11 = v110 + z11 * c
            let f0 = e00 + (e01 - e00) * b, f1 = e10 + (e11 - e10) * b
            let f = f0 + (f1 - f0) * a
            guard abs(f) < 0.9 * 127 else { continue }
            let grad = SIMD3<Float>(f1 - f0, (e01 - e00) * (1 - a) + (e11 - e10) * a,
                                    (z00 * (1 - b) + z01 * b) * (1 - a) + (z10 * (1 - b) + z11 * b) * a)
            let gn = simd_length(grad)
            guard gn > 1e-6 else { continue }
            let n = Rl * (grad / gn)
            guard simd_dot(n, Rk * s.n) >= 0.7 else { continue }
            let r = Double(f * tr)
            let wt = scale / (1 + (r / robust) * (r / robust))
            let m = simd_cross(w, n)
            let J = (Double(m.x), Double(m.y), Double(m.z), Double(n.x), Double(n.y), Double(n.z))
            withUnsafeBytes(of: J) { raw in
                let J = raw.bindMemory(to: Double.self)
                var c = 0
                for x in 0..<6 {
                    let wx = wt * J[x]
                    for y in x..<6 { out[c] += wx * J[y]; c += 1 }
                    out[21 + x] += wx * r
                }
            }
            out[27] += 1
        }
    }

    /// Rigid corrections that bring the segments' surfaces together; the first stays where it is.
    /// nil if the solve fails.
    static func solve(_ P: [[Sample]], _ Q: [[Int8]], dim: Int, iterations: Int = 20) -> [Correction]? {
        let n = P.count
        var X = [Correction](repeating: Correction(), count: n)
        let prior = [Double](repeating: 1 / (priorRot * priorRot), count: 3) + [Double](repeating: 1 / (priorPos * priorPos), count: 3)
        for _ in 0..<iterations {
            var S = [Double](repeating: 0, count: n * n * 28)
            let now = X
            S.withUnsafeMutableBufferPointer { s in
                let base = s.baseAddress!
                DispatchQueue.concurrentPerform(iterations: n * n) { kl in
                    let k = kl / n, l = kl % n
                    if k != l { Q[l].withUnsafeBufferPointer { pair(P[k], $0.baseAddress!, dim: dim, now[k], now[l], into: base + kl * 28) } }
                }
            }
            let m = 6 * n
            var A = [Double](repeating: 0, count: m * m), b = [Double](repeating: 0, count: m)
            for k in 0..<n {
                let w = logSO3(X[k].R), e = [w.x, w.y, w.z, X[k].d.x, X[k].d.y, X[k].d.z]
                for i in 0..<6 {
                    A[(6 * k + i) * (m + 1)] += prior[i] * (k == 0 ? 1e8 : 1)
                    b[6 * k + i] += prior[i] * e[i]
                }
                for l in 0..<n where S[(k * n + l) * 28 + 27] >= minPair {
                    let o = (k * n + l) * 28
                    var c = 0
                    for i in 0..<6 {
                        for j in i..<6 {
                            let h = S[o + c]; c += 1
                            for (r, q) in (i == j ? [(i, j)] : [(i, j), (j, i)]) {
                                A[(6 * k + r) * m + 6 * k + q] += h
                                A[(6 * l + r) * m + 6 * l + q] += h
                                A[(6 * k + r) * m + 6 * l + q] -= h
                                A[(6 * l + r) * m + 6 * k + q] -= h
                            }
                        }
                        b[6 * k + i] += S[o + 21 + i]
                        b[6 * l + i] -= S[o + 21 + i]
                    }
                }
            }
            guard let x = cholesky(A, b) else { return nil }
            var stepRot = 0.0, stepPos = 0.0
            for k in 0..<n {
                let w = -SIMD3(x[6 * k], x[6 * k + 1], x[6 * k + 2]), v = -SIMD3(x[6 * k + 3], x[6 * k + 4], x[6 * k + 5])
                let dR = FusionMath.expSO3(w)
                X[k] = Correction(R: dR * X[k].R, d: dR * X[k].d + v)
                stepRot = max(stepRot, simd_reduce_max(abs(w))); stepPos = max(stepPos, simd_reduce_max(abs(v)))
            }
            if stepRot < 5e-5 && stepPos < 1e-5 { break }
        }
        guard X.allSatisfy({ simd_length($0.d) <= maxPos && simd_length(logSO3($0.R)) <= maxRot }) else { return nil }   // false for NaN
        return X
    }

    static func logSO3(_ R: simd_double3x3) -> SIMD3<Double> {
        let q = simd_quatd(R)
        let s = simd_length(q.imag)
        return s < 1e-12 ? .zero : q.imag * ((q.real < 0 ? -2 : 2) * atan2(s, abs(q.real)) / s)
    }

    /// A x = b for a symmetric positive definite A (row-major).
    static func cholesky(_ Ain: [Double], _ bin: [Double]) -> [Double]? {
        var L = Ain, x = bin
        let n = bin.count
        for j in 0..<n {
            var d = L[j * n + j]
            for k in 0..<j { d -= L[j * n + k] * L[j * n + k] }
            guard d > 0, d.isFinite else { return nil }
            d = d.squareRoot()
            L[j * n + j] = d
            for i in (j + 1)..<max(n, j + 1) {
                var v = L[i * n + j]
                for k in 0..<j { v -= L[i * n + k] * L[j * n + k] }
                L[i * n + j] = v / d
            }
        }
        for i in 0..<n {
            for k in 0..<i { x[i] -= L[i * n + k] * x[k] }
            x[i] /= L[i * n + i]
        }
        for i in stride(from: n - 1, through: 0, by: -1) {
            for k in (i + 1)..<max(n, i + 1) { x[i] -= L[k * n + i] * x[k] }
            x[i] /= L[i * n + i]
        }
        return x
    }

    /// Correction at time t from those at the segment times (held constant beyond the ends).
    static func interpolate(_ t: Double, _ tc: [Double], _ X: [Correction]) -> Correction {
        guard let i = tc.lastIndex(where: { $0 <= t }) else { return X[0] }
        guard i + 1 < tc.count else { return X[i] }
        let u = (t - tc[i]) / (tc[i + 1] - tc[i])
        return Correction(R: simd_double3x3(simd_slerp(simd_quatd(X[i].R), simd_quatd(X[i + 1].R), u)),
                          d: (1 - u) * X[i].d + u * X[i + 1].d)
    }

    /// `times`, `poses` (world <- camera) and `use` per frame, in time order; `read(k)`: the k-th
    /// frame's raw depth. Returns the corrected poses, or the same ones if there is nothing to
    /// align or the solve fails.
    static func run(engine coarse: FusionEngine, intrinsics: FusionIntrinsics, remap: [Int32], times t: [Double],
                    poses: [simd_double4x4], use: [Bool], centre: SIMD3<Double>, seconds: Double = SegmentAlign.seconds,
                    cancelled: () -> Bool = { false }, read: (Int) throws -> [Float]) throws -> ([simd_double4x4], Info) {
        guard t.count == poses.count, let t0 = t.first, let t1 = t.last, use.filter({ $0 }).count >= 2 * minFrames else { return (poses, Info()) }
        let n = segmentCount(duration: t1 - t0, seconds: seconds)
        guard n >= 2 else { return (poses, Info()) }
        var p = coarse.params
        p.voxel = voxel
        p.volumeSize = SIMD3(repeating: 2 * half)
        p.trunc = trunc
        let engine = try FusionEngine(intrinsics: intrinsics, remap: remap, params: p, device: coarse.device)
        var P: [[Sample]] = [], Q: [[Int8]] = [], tc: [Double] = []
        for s in 0..<n {
            let all = t.indices.filter { use[$0] && min(Int((t[$0] - t0) / (t1 - t0) * Double(n)), n - 1) == s }
            guard all.count >= minFrames else { continue }
            let step = (all.count + framesPerSegment - 1) / framesPerSegment
            let ks = stride(from: 0, to: all.count, by: step).map { all[$0] }
            engine.place(origin: centre - half, up: coarse.up)
            for k in ks {
                if cancelled() { throw ModelCancelled() }
                engine.fuse(depth: try read(k), pose: poses[k])
            }
            var samples: [Sample] = []
            let c = SIMD3<Float>(centre)
            for v in 0..<views {
                let T = poses[ks[(2 * v + 1) * ks.count / (2 * views)]]
                let axis = SIMD3<Float>(SIMD3(T[2][0], T[2][1], T[2][2]))
                engine.surface(from: T) { q, m in
                    if abs(simd_dot(m, axis)) > 0.45 && simd_length(q - c) < Float(half) { samples.append(Sample(p: q - c, n: m)) }
                }
            }
            guard samples.count >= Int(minPair) else { continue }
            let skip = (samples.count + points - 1) / points
            P.append(stride(from: 0, to: samples.count, by: skip).map { samples[$0] })
            Q.append(pack(engine))
            tc.append(ks.reduce(0) { $0 + t[$1] } / Double(ks.count))
        }
        guard P.count >= 2 else { return (poses, Info()) }
        guard let X = solve(P, Q, dim: Int(engine.dims.x)) else { return (poses, Info(segments: P.count, failed: true)) }
        let out = zip(poses, t).map { T, tk -> simd_double4x4 in
            let C = interpolate(tk, tc, X)
            return FusionMath.pose(C.R * FusionMath.rotation(T), C.R * (FusionMath.translation(T) - centre) + C.d + centre)
        }
        return (out, Info(segments: P.count, maxMM: X.map { simd_length($0.d) }.max()! * 1e3,
                          maxDeg: X.map { simd_length(logSO3($0.R)) }.max()! * 180 / .pi))
    }
}
