// A person-shaped guess for space the camera never saw: the Swift twin of
// python/headscan/prior.py (radial_map and its helpers; the per-voxel field and the diffusion
// run on the GPU, kernels prior_field / prior_relax in FusionShaders.swift).
//
// The person's outer surface is described as a radius r(height, angle) around the head's
// vertical axis. Observed bins take the outermost observed radius; unseen bins take a fitted
// skull ellipsoid + neck cylinder plus the data's departure from it carried in from the nearest
// observed bins. Unobserved voxels then start from that shape and relax towards the observed
// data, so holes in the face continue the surrounding surface and an unseen back of the head
// closes as a skull instead of a slab.

import Foundation
import simd

struct RadialMap {
    var centre: SIMD3<Double>
    var e1: SIMD3<Double>, up: SIMD3<Double>, e3: SIMD3<Double>
    var h0: Double, dh: Double
    var nh: Int, nt: Int
    var r: [Float]                  // row-major [height][angle]
    var observedFraction: Double
    var skull: [Double]             // fitted template parameters (prior.py _template_radii)
}

enum ShapePrior {
    static let thetaBins = 180
    static let heightStep = 0.002
    static let residualReach = 0.03     // RESIDUAL_REACH
    static let fillIterations = 4000
    static let reach = 0.006            // mesh.CLOSING["reach"]

    static func basis(_ up: SIMD3<Double>) -> (SIMD3<Double>, SIMD3<Double>, SIMD3<Double>) {
        let u = simd_normalize(up)
        var e3 = SIMD3<Double>(0, 0, 1) - u * u.z
        if simd_length(e3) < 1e-3 { e3 = SIMD3(1, 0, 0) - u * u.x }
        e3 = simd_normalize(e3)
        return (simd_cross(u, e3), u, e3)
    }

    /// (alpha, iterations) of the screened diffusion (prior.diffusion_steps).
    /// prior.RELAX_VOXEL / relax_factor / FINE_STEPS: the diffusion runs on cells no finer than 1.5 mm.
    static let relaxVoxel = 0.0015
    static let fineSteps = 32
    static func relaxFactor(voxel: Double) -> Int { max(1, Int((relaxVoxel / voxel).rounded(.toNearestOrEven))) }

    static func diffusionSteps(voxel: Double) -> (Float, Int) {
        let k = (reach / voxel) * (reach / voxel)
        return (Float(1 / (1 + 6 * k)), Int(max(300, 20 * k)) / 2 * 2)
    }

    /// prior.radial_map. `top`: the 99.9th percentile of observed surface heights along up.
    static func radialMap(T: UnsafePointer<Float>, W: UnsafePointer<Float>, dims: SIMD3<Int32>, origin: SIMD3<Double>,
                          voxel vs: Double, up upIn: SIMD3<Double>, top: Double, cutHeight: Double,
                          minWeight: Float, freeWeight: Float) -> RadialMap? {
        let tStart = Date()
        let nx = Int(dims.x), ny = Int(dims.y), nz = Int(dims.z)
        let (e1, up, e3) = basis(upIn)
        // head_centre: median of the surface within 22 cm of the crown, put 11 cm below it
        var hx = [Double](), hy = [Double](), hz = [Double]()
        var surf = [SIMD3<Double>]()      // |tsdf| < 0.3, world
        func world(_ i: Int, _ j: Int, _ k: Int) -> SIMD3<Double> {
            origin + (SIMD3<Double>(Double(i), Double(j), Double(k)) + 0.5) * vs
        }
        for i in 0..<nx { for j in 0..<ny {
            let row = (i * ny + j) * nz
            for k in 0..<nz where W[row + k] >= minWeight {
                let t = abs(T[row + k])
                guard t < 0.5 else { continue }
                let p = world(i, j, k)
                if simd_dot(p, up) > top - 0.22 { hx.append(p.x); hy.append(p.y); hz.append(p.z) }
                if t < 0.3 { surf.append(p) }
            }
        } }
        guard hx.count > 100, surf.count >= 1000 else { return nil }
        var c = SIMD3(FusionMath.median(hx), FusionMath.median(hy), FusionMath.median(hz))
        c = c - simd_dot(c, up) * up + (top - 0.11) * up
        func local(_ p: SIMD3<Double>) -> SIMD3<Double> { let d = p - c; return SIMD3(simd_dot(d, e1), simd_dot(d, up), simd_dot(d, e3)) }
        var L = surf.map(local)
        let topH = top - simd_dot(c, up)
        if let (a, b) = circleCentre(L, topH: topH) {
            c += a * e1 + b * e3
            L = L.map { SIMD3($0.x - a, $0.y, $0.z - b) }
        }
        let dh = heightStep, nt = thetaBins
        let h0 = cutHeight - simd_dot(c, up) - 0.01
        let h1 = top - simd_dot(c, up) + 0.004
        let nh = Int(((h1 - h0) / dh).rounded(.up))
        guard nh >= 10 else { return nil }
        func bin(_ l: SIMD3<Double>) -> Int {
            let th = atan2(l.x, l.z)
            let it = Int((th + .pi) / (2 * .pi) * Double(nt)) % nt
            let ih = Int((l.y - h0) / dh)
            return ih * nt + it
        }
        var rObs = [Double](repeating: 0, count: nh * nt), cnt = [Int](repeating: 0, count: nh * nt)
        for l in L {
            let rho = (l.x * l.x + l.z * l.z).squareRoot()
            guard rho < 0.30, l.y >= h0, l.y < h1 else { continue }
            let b = bin(l)
            rObs[b] = max(rObs[b], rho)
            cnt[b] += 1
        }
        let obs = cnt.map { $0 >= 2 }
        // upper bound from confidently empty space
        var rFree = [Double](repeating: .infinity, count: nh * nt)
        for i in 0..<nx { for j in 0..<ny {
            let row = (i * ny + j) * nz
            for k in 0..<nz {
                let w = W[row + k], t = T[row + k]
                guard w >= minWeight, t >= 0.99, w >= freeWeight else { continue }
                let l = local(world(i, j, k))
                let rho = (l.x * l.x + l.z * l.z).squareRoot()
                guard rho < 0.35, l.y >= h0, l.y < h1 else { continue }
                let b = bin(l)
                rFree[b] = min(rFree[b], rho)
            }
        } }
        for b in 0..<(nh * nt) where obs[b] { rObs[b] = min(rObs[b], rFree[b]) }
        let hs = (0..<nh).map { h0 + (Double($0) + 0.5) * dh }
        let ths = (0..<nt).map { (Double($0) + 0.5) / Double(nt) * 2 * .pi - .pi }
        let tFit = Date()
        let q = fitTemplate(rObs, obs, hs, ths, topH: topH)
        let tpl = templateRadii(q, hs, ths)
        let tFill = Date()
        let res = harmonicFill((0..<(nh * nt)).map { obs[$0] ? rObs[$0] - tpl[$0] : 0 }, obs, nh: nh, nt: nt, dh: dh,
                               iters: fillIterations, screen: 1 / (residualReach * residualReach))
        var r = [Float](repeating: 0, count: nh * nt)
        for b in 0..<(nh * nt) { r[b] = Float(min(tpl[b] + res[b], max(rFree[b] - 0.002, 0))) }
        for j in 0..<nt { r[(nh - 1) * nt + j] = 0 }
        if ProcessInfo.processInfo.environment["FACER_TIMING"] != nil {
            print(String(format: "  prior: scan+bins %.2f s, fit %.2f s, fill %.2f s", tFit.timeIntervalSince(tStart),
                         tFill.timeIntervalSince(tFit), Date().timeIntervalSince(tFill)))
        }
        return RadialMap(centre: c, e1: e1, up: up, e3: e3, h0: h0, dh: dh, nh: nh, nt: nt, r: r,
                         observedFraction: Double(obs.filter { $0 }.count) / Double(obs.count), skull: q)
    }

    /// prior._circle_centre: robust algebraic circle fit 3-14 cm below the crown.
    static func circleCentre(_ L: [SIMD3<Double>], topH: Double) -> (Double, Double)? {
        let band = L.filter { $0.y < topH - 0.03 && $0.y > topH - 0.14 && ($0.x * $0.x + $0.z * $0.z).squareRoot() < 0.2 }
        guard band.count >= 200 else { return nil }
        var keep = [Bool](repeating: true, count: band.count)
        var a = 0.0, b = 0.0, R = 0.0
        for _ in 0..<5 {
            var M = [Double](repeating: 0, count: 9), v = [Double](repeating: 0, count: 3)
            for (p, k) in zip(band, keep) where k {
                let row = [p.x, p.z, 1.0], y = p.x * p.x + p.z * p.z
                for r in 0..<3 { for s in 0..<3 { M[r * 3 + s] += row[r] * row[s] }; v[r] += row[r] * y }
            }
            guard let sol = solve(M, v, n: 3) else { return nil }
            a = sol[0] / 2; b = sol[1] / 2
            R = max(sol[2] + a * a + b * b, 0).squareRoot()
            keep = band.map { abs((($0.x - a) * ($0.x - a) + ($0.z - b) * ($0.z - b)).squareRoot() - R) < 0.015 }
            if keep.filter({ $0 }).count < 100 { return nil }
        }
        guard R > 0.06, R < 0.14, (a * a + b * b).squareRoot() <= 0.08 else { return nil }
        return (a, b)
    }

    /// prior._template_radii: skull ellipsoid (ex ey ez a b c yaw) unioned with a neck
    /// cylinder (radius, dx, dz), as a radius per (height, angle) bin.
    static func templateRadii(_ q: [Double], _ hs: [Double], _ ths: [Double]) -> [Double] {
        let (ex, ey, ez, a, b, c, yaw, rn, nxq, nzq) = (q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8], q[9])
        let cs = cos(yaw), sn = sin(yaw)
        let ox = cs * -ex + sn * -ez, oz = -sn * -ex + cs * -ez
        var out = [Double](repeating: 0, count: hs.count * ths.count)
        for (i, H) in hs.enumerated() {
            let s2 = max(1 - ((H - ey) / b) * ((H - ey) / b), 0)
            for (j, th) in ths.enumerated() {
                let dx = sin(th), dz = cos(th)
                let ux = cs * dx + sn * dz, uz = -sn * dx + cs * dz
                let A = (ux / a) * (ux / a) + (uz / c) * (uz / c)
                let Bq = 2 * (ox * ux / (a * a) + oz * uz / (c * c))
                let C = (ox / a) * (ox / a) + (oz / c) * (oz / c) - s2
                let disc = Bq * Bq - 4 * A * C
                let rHead = disc > 0 && s2 > 0 ? (-Bq + disc.squareRoot()) / (2 * A) : 0
                let B2 = 2 * -(nxq * dx + nzq * dz)
                let C2 = nxq * nxq + nzq * nzq - rn * rn
                let d2 = B2 * B2 - 4 * C2
                let rNeck = H < ey && d2 > 0 ? (-B2 + d2.squareRoot()) / 2 : 0
                out[i * ths.count + j] = max(max(rHead, rNeck), 0)
            }
        }
        return out
    }

    /// prior._fit_radial_template (robust data term + soft priors on typical proportions).
    static func fitTemplate(_ rObs: [Double], _ obs: [Bool], _ hs: [Double], _ ths: [Double], topH: Double) -> [Double] {
        let q0 = [0.0, topH - 0.11, 0.0, 0.078, 0.112, 0.098, 0.0, 0.058, 0.0, -0.01]
        let sig: [Double] = [0.03, 0.02, 0.03, 0.010, 0.012, 0.012, .infinity, 0.010, 0.02, 0.02]
        let lo = [-0.05, topH - 0.16, -0.05, 0.06, 0.09, 0.075, -Double.pi, 0.04, -0.04, -0.06]
        let hi = [0.05, topH - 0.08, 0.05, 0.12, 0.14, 0.13, Double.pi, 0.08, 0.04, 0.05]
        let nt = ths.count
        let m = (0..<obs.count).filter { obs[$0] && hs[$0 / nt] > topH - 0.26 }
        let f = 0.006
        let w = Double(max(m.count, 1)).squareRoot() * f * 0.5
        func res(_ q: [Double]) -> [Double] {
            let t = templateRadii(q, hs, ths)
            var r = m.map { b -> Double in
                let d = t[b] - rObs[b]
                return (d < 0 ? -1 : (d > 0 ? 1 : 0)) * (2 * f * f * ((1 + (d / f) * (d / f)).squareRoot() - 1)).squareRoot()
            }
            for k in 0..<q.count where sig[k].isFinite { r.append((q[k] - q0[k]) / sig[k] * w) }
            return r
        }
        var best: ([Double], Double)?
        for yaw in [0.0, Double.pi / 2] {
            var q = q0
            q[6] = yaw
            let fit = lmFit(res, q, lo, hi)
            if best == nil || fit.1 < best!.1 { best = fit }
        }
        return best!.0
    }

    /// prior.lm_fit: Levenberg-Marquardt, forward-difference Jacobian, steps clipped to bounds.
    static func lmFit(_ res: ([Double]) -> [Double], _ q0: [Double], _ lo: [Double], _ hi: [Double],
                      iters: Int = 60, step: Double = 1e-5) -> ([Double], Double) {
        let n = q0.count
        func clip(_ q: [Double]) -> [Double] { (0..<n).map { min(max(q[$0], lo[$0]), hi[$0]) } }
        func cost(_ r: [Double]) -> Double { 0.5 * r.reduce(0) { $0 + $1 * $1 } }
        var q = clip(q0)
        var r = res(q)
        var c = cost(r)
        var lam = 1e-3
        for _ in 0..<iters {
            var J = [[Double]](repeating: [], count: n)
            for k in 0..<n {
                var dq = q
                dq[k] += step
                let rk = res(dq)
                J[k] = (0..<r.count).map { (rk[$0] - r[$0]) / step }
            }
            var A = [Double](repeating: 0, count: n * n), g = [Double](repeating: 0, count: n)
            for a in 0..<n {
                for b in a..<n {
                    var s = 0.0
                    for i in 0..<r.count { s += J[a][i] * J[b][i] }
                    A[a * n + b] = s; A[b * n + a] = s
                }
                var s = 0.0
                for i in 0..<r.count { s += J[a][i] * r[i] }
                g[a] = s
            }
            var improved = false
            var delta = [Double](repeating: 0, count: n)
            for _ in 0..<10 {
                var Ad = A
                for k in 0..<n { Ad[k * n + k] += lam * (A[k * n + k] + 1e-12) }
                guard let d = solve(Ad, g.map { -$0 }, n: n) else { lam *= 4; continue }
                delta = d
                let qn = clip((0..<n).map { q[$0] + d[$0] })
                let rn = res(qn)
                let cn = cost(rn)
                if cn < c {
                    q = qn; r = rn; c = cn
                    lam = max(lam / 3, 1e-9)
                    improved = true
                    break
                }
                lam *= 4
            }
            if !improved || delta.map(abs).max()! < 1e-7 { break }
        }
        return (q, c)
    }

    /// prior._harmonic_fill with screening (fixed bins kept, top row 0, angle periodic).
    static func harmonicFill(_ rObs: [Double], _ obs: [Bool], nh: Int, nt: Int, dh: Double, iters: Int, screen: Double) -> [Double] {
        var r = rObs
        for i in 0..<nh {
            var s = 0.0, n = 0
            for j in 0..<nt where obs[i * nt + j] { s += rObs[i * nt + j]; n += 1 }
            let m = n > 0 && screen == 0 ? s / Double(n) : 0
            for j in 0..<nt where !obs[i * nt + j] { r[i * nt + j] = m }
        }
        for j in 0..<nt { r[(nh - 1) * nt + j] = 0 }
        let ds = 2 * Double.pi * 0.09 / Double(nt)
        let wa = 1 / (ds * ds), wh = 1 / (dh * dh)
        let den = 2 * wa + 2 * wh + screen
        var tmp = r
        r.withUnsafeMutableBufferPointer { R in
            tmp.withUnsafeMutableBufferPointer { Tm in
                for _ in 0..<iters {
                    for i in 0..<(nh - 1) {
                        for j in 0..<nt {
                            let b = i * nt + j
                            if obs[b] { Tm[b] = R[b]; continue }
                            let jl = (j + nt - 1) % nt, jr = (j + 1) % nt
                            let upv = R[(i + 1) * nt + j]
                            let dn = i > 0 ? R[(i - 1) * nt + j] : upv
                            Tm[b] = (wa * (R[i * nt + jl] + R[i * nt + jr]) + wh * (upv + dn)) / den
                        }
                    }
                    for b in 0..<((nh - 1) * nt) { R[b] = Tm[b] }
                }
            }
        }
        return r
    }

    /// Gaussian elimination with partial pivoting; nil if singular.
    static func solve(_ Ain: [Double], _ bin: [Double], n: Int) -> [Double]? {
        var A = Ain, b = bin
        for col in 0..<n {
            var p = col
            for r in (col + 1)..<max(n, col + 1) where abs(A[r * n + col]) > abs(A[p * n + col]) { p = r }
            guard abs(A[p * n + col]) > 1e-300 else { return nil }
            if p != col {
                for k in 0..<n { A.swapAt(col * n + k, p * n + k) }
                b.swapAt(col, p)
            }
            for r in (col + 1)..<max(n, col + 1) {
                let f = A[r * n + col] / A[col * n + col]
                if f == 0 { continue }
                for k in col..<n { A[r * n + k] -= f * A[col * n + k] }
                b[r] -= f * b[col]
            }
        }
        var x = [Double](repeating: 0, count: n)
        for r in stride(from: n - 1, through: 0, by: -1) {
            var s = b[r]
            for k in (r + 1)..<max(n, r + 1) { s -= A[r * n + k] * x[k] }
            x[r] = s / A[r * n + r]
        }
        return x
    }
}
