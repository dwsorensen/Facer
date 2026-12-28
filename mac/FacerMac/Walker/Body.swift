import SceneKit
import simd

/// Draws the generated body in a pose. The skin and cloth move on the CPU like the face does,
/// about 1-2 ms for the whole body.
final class Body {
    let node = SCNNode()
    let garments: Garments
    let material: SCNMaterial
    private var buffers = [(p: MTLBuffer, n: MTLBuffer, t: MTLBuffer)]()
    private var meshes = [SCNGeometry]()
    private var turn = 0
    private let count: Int
    private let faceStart: [Int32], faceList: [Int32]
    private let blockers: [UInt16]                  // capsules that may shade each vertex

    private static let capsules: [(a: Joint, b: Joint, r: Float)] = [
        (.hips, .chest, 0.135), (.armL, .foreL, 0.058), (.foreL, .handL, 0.048), (.armR, .foreR, 0.058), (.foreR, .handR, 0.048),
        (.thighL, .shinL, 0.078), (.shinL, .footL, 0.060), (.thighR, .shinR, 0.078), (.shinR, .footR, 0.060)]

    init?(_ g: Garments, device: MTLDevice) {
        garments = g
        count = g.points.count
        let n = count
        var start = [Int32](repeating: 0, count: n + 1)
        for f in g.faces { for k in 0..<3 { start[Int(f[k]) + 1] += 1 } }
        for i in 0..<n { start[i + 1] += start[i] }
        var fill = start, list = [Int32](repeating: 0, count: Int(start[n]))
        for (i, f) in g.faces.enumerated() { for k in 0..<3 { let v = Int(f[k]); list[Int(fill[v])] = Int32(i); fill[v] += 1 } }
        faceStart = start; faceList = list
        blockers = g.skins.map { s in
            // A limb does not shade itself, nor the trunk the trunk.
            var on = Set<Int>()
            for k in 0..<4 where s.weight[k] > 0.05 { on.insert(Int(s.joint[k])) }
            func has(_ j: Joint...) -> Bool { j.contains { on.contains($0.rawValue) } }
            var m: UInt16 = 0x1ff
            if has(.hips, .spine, .chest, .clavicleL, .clavicleR) { m &= ~1 }
            if has(.armL, .foreL, .handL, .fingersL) { m &= ~0b110 }
            if has(.armR, .foreR, .handR, .fingersR) { m &= ~0b11000 }
            if has(.thighL, .shinL, .footL, .toeL) { m &= ~0b1100000 }
            if has(.thighR, .shinR, .footR, .toeR) { m &= ~0b110000000 }
            return m
        }
        for _ in 0..<3 {
            guard let p = device.makeBuffer(length: n * 16, options: .storageModeShared), let q = device.makeBuffer(length: n * 16, options: .storageModeShared),
                  let t = device.makeBuffer(length: n * 8, options: .storageModeShared) else { return nil }
            buffers.append((p, q, t))
        }
        material = Self.cloth()
        func fixed<T>(_ a: [T], _ s: SCNGeometrySource.Semantic, _ k: Int) -> SCNGeometrySource {
            SCNGeometrySource(data: a.withUnsafeBufferPointer { Data(buffer: $0) }, semantic: s, vectorCount: a.count, usesFloatComponents: true,
                              componentsPerVector: k, bytesPerComponent: 4, dataOffset: 0, dataStride: MemoryLayout<T>.stride)
        }
        let color = fixed(g.colors.map { SIMD4<Float>($0, 1) }, .color, 4)
        let xy = fixed(g.points.map { SIMD2<Float>($0.x, $0.y) }, .texcoord, 2)
        let zk = fixed((0..<n).map { SIMD2<Float>(g.points[$0].z, g.kinds[$0]) }, .texcoord, 2)
        var packed = [UInt32]()
        packed.reserveCapacity(g.faces.count * 3)
        for f in g.faces { packed.append(f.x); packed.append(f.y); packed.append(f.z) }
        let element = SCNGeometryElement(data: packed.withUnsafeBufferPointer { Data(buffer: $0) }, primitiveType: .triangles, primitiveCount: g.faces.count, bytesPerIndex: 4)
        meshes = buffers.map { b in
            func moving(_ m: MTLBuffer, _ s: SCNGeometrySource.Semantic, _ f: MTLVertexFormat, _ stride: Int) -> SCNGeometrySource {
                SCNGeometrySource(buffer: b.p === m ? b.p : m, vertexFormat: f, semantic: s, vertexCount: n, dataOffset: 0, dataStride: stride)
            }
            let e = SCNGeometry(sources: [moving(b.p, .vertex, .float3, 16), moving(b.n, .normal, .float3, 16), moving(b.t, .texcoord, .float2, 8), xy, zk, color], elements: [element])
            e.materials = [material]
            e.boundingBox = (SCNVector3(-50, -5, -50), SCNVector3(50, 5, 50))
            return e
        }
        node.castsShadow = true
        apply(Posed())
    }

    /// Move the body. Positions are written in the parent node's frame.
    func apply(_ pose: Posed) {
        turn = (turn + 1) % 3
        let b = buffers[turn], n = count, g = garments
        let P = b.p.contents().bindMemory(to: V3.self, capacity: n), N = b.n.contents().bindMemory(to: V3.self, capacity: n)
        let T = b.t.contents().bindMemory(to: SIMD2<Float>.self, capacity: n)
        let m = Joint.allCases.map { pose.matrix($0) }
        // Bend of elbows and knees, 0 straight to 1 at a right angle.
        func bent(_ a: Joint, _ b: Joint) -> Float { min(1.3, 2 * acosf(min(1, abs((pose[a].q.inverse * pose[b].q).real))) / (.pi / 2)) }
        let bends = [bent(.armL, .foreL), bent(.armR, .foreR), bent(.thighL, .shinL), bent(.thighR, .shinR)]
        let caps = Self.capsules.map { (pose[$0.a].p, pose[$0.b].p, $0.r) }
        g.points.withUnsafeBufferPointer { rest in g.normals.withUnsafeBufferPointer { restN in g.skins.withUnsafeBufferPointer { skin in
        g.bend.withUnsafeBufferPointer { fold in g.faces.withUnsafeBufferPointer { F in
            m.withUnsafeBufferPointer { M in
                Shell.parallel(n) { for i in $0 {
                    let s = skin[i]
                    var a = M[Int(s.joint.x)] * s.weight.x
                    if s.weight.y > 0 { a += M[Int(s.joint.y)] * s.weight.y }
                    if s.weight.z > 0 { a += M[Int(s.joint.z)] * s.weight.z }
                    if s.weight.w > 0 { a += M[Int(s.joint.w)] * s.weight.w }
                    var p = rest[i]
                    let f = fold[i]
                    if f.which >= 0 { p += restN[i] * (f.rise * bends[Int(f.which)]) }
                    P[i] = simd_make_float3(a * SIMD4(p, 1))
                } }
            }
            var flat = [V3](repeating: .zero, count: F.count)
            flat.withUnsafeMutableBufferPointer { S in
                let S = S
                Shell.parallel(F.count) { for i in $0 {
                    let t = F[i], o = P[Int(t.x)]
                    S[i] = simd_cross(P[Int(t.y)] - o, P[Int(t.z)] - o)
                } }
                faceStart.withUnsafeBufferPointer { A in faceList.withUnsafeBufferPointer { L in blockers.withUnsafeBufferPointer { K in g.relief.withUnsafeBufferPointer { R in
                    Shell.parallel(n) { for i in $0 {
                        var s = V3.zero
                        for q in A[i]..<A[i + 1] { s += S[Int(L[Int(q)])] }
                        let l = simd_length(s), u = l > 1e-12 ? s / l : axisY, p = P[i]
                        N[i] = u
                        var open: Float = 1
                        for (k, c) in caps.enumerated() where K[i] >> UInt16(k) & 1 == 1 {
                            let ab = c.1 - c.0, w = max(0, min(1, simd_dot(p - c.0, ab) / simd_length_squared(ab)))
                            let d = c.0 + ab * w - p, e = simd_length(d)
                            guard e < c.2 * 4 else { continue }
                            let r = min(1, c.2 / max(e, 1e-4)), facing = max(0, min(1, (simd_dot(u, d) / max(e, 1e-4) + 0.25) / 1.25))
                            open *= 1 - 0.80 * facing * r * r
                        }
                        T[i] = SIMD2(open, R[i])
                    } }
                } } } }
            }
        } } } } }
        SCNTransaction.begin()
        SCNTransaction.disableActions = true
        node.geometry = meshes[turn]
        SCNTransaction.commit()
    }

    /// The character's own lighting, plus the sun's shadow map, cloth grain and creases.
    static func cloth() -> SCNMaterial {
        let m = SCNMaterial()
        m.lightingModel = .lambert
        m.diffuse.contents = CGColor(gray: 1, alpha: 1)
        m.isDoubleSided = true
        m.shaderModifiers = [
            .geometry: """
            #pragma varyings
            float3 rest;
            float3 more;
            #pragma body
            out.rest = float3(_geometry.texcoords[1], _geometry.texcoords[2].x);
            out.more = float3(_geometry.texcoords[0], _geometry.texcoords[2].y);
            """,
            .fragment: """
            #pragma arguments
            \(Shading.arguments)
            float3 groundLight;
            float3 sunDir;
            #pragma declaration
            \(Shading.functions)
            \(noiseSource)
            #pragma body
            float3 base = _surface.diffuse.rgb;
            float3 q = in.rest;
            float open = in.more.x, relief = in.more.y;
            int kind = int(in.more.z + 0.5);
            float3 N = normalize(_surface.normal), V = normalize(_surface.view);
            float4x4 vt = scn_frame.viewTransform;
            float gloss = 0.05, power = 12.0; float3 wrap = float3(0.18);
            float dist = length(_surface.position);
            float fine = 1.0 - smoothstep(0.5, 1.6, dist);
            float px = max(1e-5, length(fwidth(q)));   // metres per pixel, to keep drawn edges smooth
            if (kind == 0 || kind == 5) { // nylon shell: soft sheen
                gloss = 0.15; power = 14.0;
                float dark = 0.0;
                if (kind == 5) {
                    float t = (abs(q.x) - 0.183) * 0.5 - (q.y - 1.452) * 0.8660254;
                    dark = smoothstep(0.513 - px, 0.513 + px, t);
                    base *= 1.0 - 0.38 * dark;
                } else if (q.z > 0.0) {
                    float zip = abs(q.x - 0.014), on = smoothstep(0.858, 0.862, q.y);
                    // Teeth between two tapes.
                    float tape = 1.0 - smoothstep(0.0055 - px, 0.0055 + px, zip), teeth = 1.0 - smoothstep(0.0024 - px, 0.0024 + px, zip);
                    base = mix(base, float3(0.030, 0.036, 0.040), tape * on);
                    float bite = 0.5 + 0.5 * sin(q.y * 2200.0) * saturate(1.0 - px * 700.0);
                    base = mix(base, float3(0.22, 0.20, 0.16) * (0.5 + bite), teeth * on);
                    gloss = mix(gloss, 0.5, teeth * on);
                    float stitch = abs(zip - 0.0165);
                    base *= 1.0 - 0.30 * (1.0 - smoothstep(0.0006, 0.0012 + px, stitch)) * on;
                    float2 a = float2(0.098, 1.105), b = float2(0.142, 0.975), g = float2(abs(q.x), q.y);
                    float h = saturate(dot(g - a, b - a) / dot(b - a, b - a)), d = length(g - mix(a, b, h));
                    base = mix(base, float3(0.075, 0.055, 0.018), 1.0 - smoothstep(0.0022 - px, 0.0022 + px, d));
                    base *= 1.0 - 0.28 * (1.0 - smoothstep(0.0006, 0.0012 + px, abs(d - 0.0095)));
                }
                if (kind == 0) {
                    float seam = abs(q.y - (q.z > 0.0 ? 1.335 : 1.36));
                    base *= 1.0 - 0.22 * (1.0 - smoothstep(0.0006, 0.0012 + px, abs(seam - 0.005))) * (1.0 - smoothstep(0.172, 0.178, abs(q.x)));
                }
                float g = wkNoise(q * 420.0) * 0.5 + wkNoise(q * 90.0) * 0.5;
                base *= 1.0 + fine * 0.07 * g + 0.10 * wkNoise(q * 9.0);
            } else if (kind == 1) {     // cotton twill
                gloss = 0.02; power = 8.0;
                float tw = sin((q.x + q.z + q.y) * 2600.0);
                base *= 1.0 + fine * (0.10 * tw + 0.16 * wkNoise(q * 500.0)) + 0.14 * wkNoise(q * float3(28.0, 9.0, 28.0));
            } else if (kind == 2) {     // leather over a rubber sole
                gloss = 0.16; power = 22.0;
                base *= 1.0 + 0.16 * wkNoise(q * 60.0) + fine * 0.10 * wkNoise(q * 480.0);
                float rubber = 1.0 - smoothstep(0.0275 - px * 0.7, 0.0275 + px * 0.7, q.y);
                float3 sole = float3(0.50, 0.47, 0.41) * (1.0 - 0.22 * saturate(0.5 + wkNoise(q * 45.0)) * smoothstep(0.022, 0.0, q.y));
                sole *= 1.0 - 0.35 * (1.0 - smoothstep(0.0010, 0.0016 + px, abs(q.y - 0.0185)));
                base = mix(base * (0.72 + 0.28 * smoothstep(0.027, 0.036, q.y)), sole, rubber);
                gloss = mix(gloss, 0.05, rubber);
            } else if (kind == 4) {     // skin
                gloss = 0.11; power = 22.0; wrap = float3(0.50, 0.24, 0.17);
                base *= 1.0 + 0.05 * wkNoise(q * 150.0) + fine * 0.05 * wkNoise(q * 900.0);
            }
            float cavity = mix(0.80, 1.0, smoothstep(-1.0, 0.1, relief));
            float3 key = facerView(keyDir, vt), up = facerView(upDir, vt);
            // Shade the key light out where the sun is blocked, and everything where the body closes in.
            float facing = dot(N, facerView(sunDir, vt));
            float sun = mix(1.0, saturate(_lightingContribution.diffuse.r / max(0.02, facing)), smoothstep(0.02, 0.20, facing));
            float3 full = facerLight(base, N, V, key, facerView(fillDir, vt), facerView(rimDir, vt), up, wrap, gloss, power);
            float3 dim = facerLight(base, N, V, -key, facerView(fillDir, vt), facerView(rimDir, vt), up, wrap * 0.0, 0.0, power);
            float3 c = mix(dim, full, sun) * 1.06;
            // Light bounced off the floor onto what faces down.
            c += base * groundLight * saturate(0.35 - 0.65 * dot(N, up)) * smoothstep(1.6, 0.0, q.y);
            c *= cavity * mix(0.25, 1.0, open);
            if (dot(_surface.geometryNormal, V) < 0.0 && (kind == 0 || kind == 5)) c *= 0.25;
            _output.color.rgb = facerTone(c);
            _output.color.a = 1.0;
            """]
        m.setValue(NSValue(scnVector3: SCNVector3(0.10, 0.10, 0.11)), forKey: "groundLight")
        return m
    }

    static let noiseSource = """
        float wkHash(float3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
        float wkNoise(float3 x) {
            float3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
            float a = mix(mix(mix(wkHash(i), wkHash(i + float3(1, 0, 0)), f.x), mix(wkHash(i + float3(0, 1, 0)), wkHash(i + float3(1, 1, 0)), f.x), f.y),
                          mix(mix(wkHash(i + float3(0, 0, 1)), wkHash(i + float3(1, 0, 1)), f.x), mix(wkHash(i + float3(0, 1, 1)), wkHash(i + float3(1, 1, 1)), f.x), f.y), f.z);
            return a * 2.0 - 1.0;
        }
        """
}
