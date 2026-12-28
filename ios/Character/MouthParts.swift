import SceneKit
import simd

/// Teeth, gums, tongue and eyeballs, modelled in face millimetres. The scan shows none of the
/// mouth's inside, so these are generic adult shapes and sizes, not the subject's own.
enum MouthParts {
    typealias P3 = SIMD3<Float>

    struct Builder {
        var v = [P3](), c = [P3](), f = [UInt32](), uv = [SIMD2<Float>]()
        /// Append a grid of rows; `closed` joins the last column to the first.
        mutating func grid(_ rows: [[(P3, P3)]], closed: Bool) {
            let base = UInt32(v.count), w = UInt32(rows[0].count)
            for r in rows { for (p, q) in r { v.append(p); c.append(q) } }
            for r in 0..<UInt32(rows.count - 1) {
                for i in 0..<(closed ? w : w - 1) {
                    let j = (i + 1) % w
                    let a = base + r * w + i, b = base + r * w + j, d = a + w, e = b + w
                    f += [a, b, e, a, e, d]
                }
            }
        }
        func geometry(_ material: SCNMaterial) -> SCNGeometry {
            var n = [P3](repeating: .zero, count: v.count)
            for t in stride(from: 0, to: f.count, by: 3) {
                let i = Int(f[t]), j = Int(f[t + 1]), k = Int(f[t + 2])
                let m = simd_cross(v[j] - v[i], v[k] - v[i])
                n[i] += m; n[j] += m; n[k] += m
            }
            n = n.map { simd_length($0) > 1e-9 ? simd_normalize($0) : P3(0, 0, 1) }
            func source(_ a: [P3], _ s: SCNGeometrySource.Semantic) -> SCNGeometrySource {
                SCNGeometrySource(data: a.withUnsafeBytes { Data($0) }, semantic: s, vectorCount: a.count,
                                  usesFloatComponents: true, componentsPerVector: 3, bytesPerComponent: 4,
                                  dataOffset: 0, dataStride: 16)
            }
            var sources = [source(v, .vertex), source(n, .normal)]
            if uv.count == v.count {
                sources.append(SCNGeometrySource(data: uv.withUnsafeBytes { Data($0) }, semantic: .texcoord, vectorCount: uv.count,
                                                 usesFloatComponents: true, componentsPerVector: 2, bytesPerComponent: 4, dataOffset: 0, dataStride: 8))
            } else { sources.append(source(c, .color)) }
            let g = SCNGeometry(sources: sources, elements: [SCNGeometryElement(indices: f, primitiveType: .triangles)])
            g.materials = [material]
            return g
        }
    }

    /// A dental arch: half an ellipse opening backward, measured by arc length from the midline.
    struct Arch {
        let a: Float, b: Float
        private var table = [(s: Float, t: Float)]()
        init(_ a: Float, _ b: Float) {
            self.a = a; self.b = b
            var s: Float = 0, last = SIMD2<Float>(0, 0)
            for i in 0...300 {
                let t = Float(i) / 300 * 1.65
                let p = SIMD2(a * sin(t), -b * (1 - cos(t)))
                s += simd_distance(p, last); last = p
                table.append((s, t))
            }
        }
        /// Position, outward direction and tangent at signed arc length s.
        func at(_ s: Float) -> (P3, P3, P3) {
            let k = table.firstIndex { $0.s >= abs(s) } ?? table.count - 1
            let t = table[k].t * (s < 0 ? -1 : 1)
            let tangent = simd_normalize(P3(a * cos(t), 0, -b * sin(t)))
            return (P3(a * sin(t), 0, -b * (1 - cos(t))), P3(-tangent.z, 0, tangent.x), tangent)
        }
    }

    // Crown widths and heights (mm), from the middle back: incisors, canine, premolars, molars.
    private static let upperTeeth: [(Float, Float)] = [(8.6, 10.2), (6.7, 8.9), (7.6, 10.0), (7.0, 8.4), (6.7, 7.7), (9.8, 7.2), (9.2, 6.8)]
    private static let lowerTeeth: [(Float, Float)] = [(5.3, 8.6), (5.9, 9.0), (6.8, 10.2), (7.0, 8.6), (7.1, 8.0), (10.6, 7.4), (10.0, 7.0)]
    private static let ivory = P3(0.86, 0.74, 0.58), root = P3(0.74, 0.55, 0.36), gum = P3(0.46, 0.13, 0.12)

    /// One row of teeth with its gum. Crowns run from the biting edge at y = 0 toward `up` (+1 upper jaw).
    static func teeth(upper: Bool, teeth material: SCNMaterial, gum gumMaterial: SCNMaterial) -> [SCNGeometry] {
        let list = upper ? upperTeeth : lowerTeeth
        let arch = upper ? Arch(26.5, 45) : Arch(24, 42)
        let up: Float = upper ? 1 : -1
        var b = Builder(), g = Builder()
        var necks = [(s: Float, half: Float, height: Float, depth: Float)]()
        var s: Float = -0.12
        for (k, size) in list.enumerated() {
            let (w, h) = size
            let mid = s + w / 2
            s += w - 0.08
            let front = k < 3
            for side in [Float(1), -1] {
                // Nobody's teeth are perfectly regular.
                let wobble = sin(Float(k * 7 + (side > 0 ? 3 : 11)) * 2.3)
                let (o, out, along) = arch.at(side * mid)
                let turn = wobble * 0.05, drop = (k == 1 && upper ? 0.4 : 0) + abs(wobble) * 0.15 + Float(k) * (upper ? 0.12 : 0.18)
                let x = simd_normalize(along * cos(turn) + out * sin(turn)), z = simd_normalize(out * cos(turn) - along * sin(turn))
                let neckDepth: Float = front ? (k == 2 ? 3.9 : 3.2) : 4.6
                var rows = [[(P3, P3)]]()
                let levels: [Float] = [0, 0.012, 0.035, 0.08, 0.16, 0.28, 0.42, 0.58, 0.74, 0.88, 1, 1.12]
                for v in levels {
                    let wide = (front ? 0.93 + 0.09 * smoothstep(v / 0.3) : 0.9 + 0.12 * smoothstep(v / 0.35)) - 0.24 * smoothstep((v - 0.4) / 0.65)
                    let deep = front ? 0.75 + (neckDepth - 0.75) * pow(min(1, v), 0.8) : neckDepth * (0.86 + 0.14 * smoothstep(v / 0.3))
                    let cap = v < 0.08 ? sqrt(max(0, 1 - pow(1 - v / 0.08, 2))) : 1
                    let hw = w / 2 * wide * (0.82 + 0.18 * cap), hd = deep * (front ? 0.55 : 0.75) * cap + 0.02
                    // The front face stays nearly flat; the back bulges toward the tongue.
                    let shift = front ? (neckDepth - deep) * 0.42 - 0.5 * v * v : 0
                    rows.append((0..<28).map { i in
                        let t = Float(i) / 28 * 2 * .pi
                        let c = cos(t), n = sin(t), e: Float = 0.72
                        let px = hw * (c < 0 ? -1 : 1) * pow(abs(c), e), pz = hd * (n < 0 ? -1 : 1) * pow(abs(n), e)
                        var y = v * h + drop
                        if k == 2 { y += (1 - v) * abs(px) / (w / 2) * 1.5 }          // canine point
                        if !front { y += (1 - v) * (0.9 * cos(pz / hd * .pi) * -0.5 + 0.4 * cos(px / hw * 2 * .pi)) * cap }
                        if front && k < 2 { y += (1 - smoothstep(v / 0.2)) * 0.35 * pow(abs(px) / (w / 2), 4) }
                        let q = o + x * px + z * (pz + shift) + P3(0, up * y, 0)
                        let shade = 1 - 0.06 * Float(k) / 6 + 0.03 * wobble
                        var color = ivory * shade * (1 - 0.0 * v) + (root - ivory) * smoothstep((v - 0.55) / 0.5) * 0.65
                        // Enamel at the biting edge lets the dark mouth show through a little.
                        color = color * (1 - 0.16 * (1 - smoothstep(v / 0.14)))
                        // Grooves between neighbours.
                        color *= 1 - 0.55 * smoothstep((abs(px) / hw - 0.80) / 0.2) * (0.5 + 0.5 * v)
                        return (q, color)
                    })
                }
                if up * side > 0 || true { b.grid(up > 0 ? rows : rows.map { $0.reversed() }, closed: true) }
                necks.append((side * mid, w / 2, h + drop, neckDepth * (front ? 0.55 : 0.75)))
            }
        }
        // Gum: a band round the arch whose edge dips over each crown and rises between them,
        // closed over the palate (or the floor of the mouth).
        necks.sort { $0.s < $1.s }
        let end = s
        var rows = [[(P3, P3)]]()
        let n = 220
        let profile: [(Float, Float, Float)] = [ // out from the arch line, height above the edge, shade
            (-0.6, -0.5, 0.6), (0.4, -0.35, 0.85), (0.75, 0.3, 1), (0.95, 1.4, 1), (1.0, 3.5, 0.95), (0.6, 7, 0.8), (-1.5, 9.5, 0.6)]
        for (out, rise, shade) in profile {
            rows.append((0...n).map { i in
                let q = -end + 2 * end * Float(i) / Float(n)
                let (o, z, _) = arch.at(q)
                var edge: Float = 0, depth: Float = 0, sum: Float = 0
                for t in necks { let w = exp(-0.5 * pow((q - t.s) / (t.half * 0.9), 2)); edge += w * t.height; depth += w * t.depth; sum += w }
                edge /= sum; depth /= sum
                let near = necks.min { abs($0.s - q) / $0.half < abs($1.s - q) / $1.half }!
                let u = min(1, abs(q - near.s) / near.half)
                let scallop = -2.3 * pow(u, 2.6) + 0.35
                let bulge = depth * (1 - 0.22 * u * u)
                let y = edge * 0.93 + scallop * (1 - smoothstep(rise / 4)) + rise
                return (o + z * (bulge + out) + P3(0, up * y, 0), gum * shade * (1 + 0.10 * (1 - u)))
            })
        }
        // Roof: from the band inward to the middle.
        let last = rows.last!
        for (t, rise) in [(Float(0.35), Float(1.5)), (0.7, 3), (1.0, 3.6)] {
            rows.append(last.map { p, _ in
                let c = P3(0, p.y, min(p.z, -14))
                return (p + (c - p) * t + P3(0, up * rise, 0), gum * 0.55)
            })
        }
        var lingual = [[(P3, P3)]]()
        for (inward, rise, shade) in [(Float(0.2), Float(-0.2), Float(0.7)), (1.4, 1.0, 0.7), (2.2, 4, 0.6), (4.5, 8.5, 0.5)] {
            lingual.append((0...n).map { i in
                let q = -end + 2 * end * Float(i) / Float(n)
                let (o, z, _) = arch.at(q)
                let near = necks.min { abs($0.s - q) / $0.half < abs($1.s - q) / $1.half }!
                return (o - z * (near.depth + inward) + P3(0, up * (near.height * 0.85 + rise), 0), gum * shade)
            })
        }
        g.grid(up > 0 ? rows : rows.map { $0.reversed() }, closed: false)
        g.grid(up > 0 ? lingual.map { $0.reversed() } : lingual, closed: false)
        return [b.geometry(material), g.geometry(gumMaterial)]
    }

    /// The tongue at rest in the lower arch (tip near z = 0, biting plane at y = 0).
    /// raise lifts the tip toward the ridge behind the upper teeth; forward slides it between the teeth.
    static func tongue(raise: Float, forward: Float, material: SCNMaterial) -> SCNGeometry {
        var b = Builder()
        let rows = 30, cols = 26
        var grid = [[(P3, P3)]]()
        for r in 0...rows {
            let t = Float(r) / Float(rows)                    // 0 tip ... 1 root
            let nose = sqrt(max(0, 1 - pow(1 - min(1, t / 0.32), 2)))
            let half = 14 * nose * (1 + 0.12 * t), thick = (4.2 + 4.5 * t) * pow(nose, 0.8)
            let lift = pow(1 - t, 1.6)
            let z = -4.5 - 47 * t + forward * 8 * lift - raise * 1.0 * lift
            let y = -5.8 + 4.2 * sin(min(1, t * 1.35) * .pi * 0.62) + raise * 9.5 * lift + forward * 2.6 * lift
            grid.append((0..<cols).map { c in
                let a = Float(c) / Float(cols) * 2 * .pi, x = cos(a), s = sin(a)
                let groove = s > 0 ? 1.1 * exp(-pow(x / 0.16, 2)) * smoothstep(t / 0.25) : 0
                let bumps = 0.10 * sin(Float(r) * 2.4 + Float(c) * 5.1)
                let p = P3(half * x, y + thick * s * (s > 0 ? 0.62 : 1) - groove + bumps, z)
                return (p, P3(0.62, 0.19, 0.17) * (1 - 0.35 * smoothstep(t / 0.8)) * (s > 0 ? 1 - 0.18 * exp(-pow(x / 0.12, 2)) : 0.8))
            })
        }
        b.grid(grid.map { $0.reversed() }, closed: true)
        return b.geometry(material)
    }

    /// An eyeball facing +z about its own centre, with the slight dome of the cornea.
    static func eyeball(_ eye: EyeFit, material: SCNMaterial) -> SCNGeometry {
        var b = Builder()
        let R = EyeFit.radius, rows = 48, cols = 64
        var grid = [[(P3, P3)]]()
        for r in 0...rows {
            let a = Float(r) / Float(rows) * .pi * 0.62, rho = R * sin(a)
            let dome = 0.75 * smoothstep((eye.iris + 0.6 - rho) / 3.5) * (a < .pi / 2 ? 1 : 0)
            grid.append((0..<cols).map { c in
                let t = Float(c) / Float(cols) * 2 * .pi
                let d = SIMD2(cos(t), sin(t))
                let e = d * a / (.pi / 2)
                b.uv.append(SIMD2(0.5 + 0.5 * e.x, 0.5 - 0.5 * e.y))
                return (P3(rho * d.x, rho * d.y, R * cos(a) + dome), P3(1, 1, 1))
            })
        }
        b.grid(grid.map { $0 }, closed: true)
        return b.geometry(material)
    }
}
