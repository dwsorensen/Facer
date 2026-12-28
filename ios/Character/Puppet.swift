import SceneKit
import simd

/// The scan as a character: the moving skin, separate teeth, tongue and eyes, and the lighting
/// they share. `apply` poses all of it for one moment.
final class Puppet {
    typealias P3 = SIMD3<Float>
    enum Look { case clay, photo, lit }

    let field: FaceField
    private let model: ModelScene
    private let head = SCNNode(), jawNode = SCNNode(), upperNode = SCNNode(), tongueNode = SCNNode()
    private var eyeNodes = [SCNNode]()
    private var materials = [SCNMaterial]()      // of the parts
    private var tongueMaterial = SCNMaterial()
    private var skinMaterial: SCNMaterial?
    // Three copies of the moving mesh, so the one being drawn is never written.
    private var buffers = [(MTLBuffer, MTLBuffer)]()
    private var skins = [SCNGeometry]()
    private var turn = 0
    private var lastTongue = SIMD2<Float>(repeating: .nan)
    private(set) var state = FaceState()
    private let pivot: P3
    /// Riding on something that moves (the Mac's walking body): scan to scene, and an extra head turn.
    var place = matrix_identity_float4x4
    var lookMore = P3.zero
    private var kept: SCNGeometryElement?        // the triangles to draw; nil for all
    private var look = Look.clay

    init?(_ field: FaceField, model: ModelScene) {
        self.field = field
        self.model = model
        let rig = field.rig
        pivot = rig.world(P3(0, -72, -92))
        guard let device = MTLCreateSystemDefaultDevice() else { return nil }
        let count = field.restPositions.count, bytes = count * MemoryLayout<P3>.stride
        for _ in 0..<3 {
            guard let p = field.restPositions.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: bytes, options: .storageModeShared) }),
                  let n = field.restNormals.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: bytes, options: .storageModeShared) })
            else { return nil }
            buffers.append((p, n))
        }
        // Parts live in face millimetres under one node that carries the face frame.
        head.name = "head"
        model.scene.rootNode.addChildNode(head)
        let teeth = Shading.part(gloss: 0.55, power: 90, occlusion: true), gums = Shading.part(gloss: 0.4, power: 50, occlusion: true)
        tongueMaterial = Shading.part(gloss: 0.4, power: 32, occlusion: true)
        materials = [teeth, gums, tongueMaterial]
        let lip = P3(rig.mouth.x, rig.seam.y(rig.mouth.x), rig.seam.z(rig.mouth.x))
        for g in MouthParts.teeth(upper: true, teeth: teeth, gum: gums) { upperNode.addChildNode(SCNNode(geometry: g)) }
        upperNode.simdPosition = lip + P3(0, -2.3, -7.0)
        head.addChildNode(upperNode)
        let lower = SCNNode()
        for g in MouthParts.teeth(upper: false, teeth: teeth, gum: gums) { lower.addChildNode(SCNNode(geometry: g)) }
        lower.addChildNode(tongueNode)
        lower.simdPosition = lip + P3(0, -3.0, -10.0) - rig.hinge
        jawNode.simdPosition = rig.hinge
        jawNode.addChildNode(lower)
        head.addChildNode(jawNode)
        for eye in rig.eyes {
            let m = Shading.eye(eye.texture)
            materials.append(m)
            let node = SCNNode(geometry: MouthParts.eyeball(eye, material: m))
            node.simdPosition = eye.center
            head.addChildNode(node)
            eyeNodes.append(node)
        }
        rebind(.clay)
    }

    func remove() { head.removeFromParentNode() }

    /// The mesh the face moves, at rest.
    var skinMesh: FusedMesh { field.rigged.mesh }

    /// Hang the head on `node` and draw only `faces` of it; nil puts it back.
    func ride(_ node: SCNNode?, faces: [UInt32]?) {
        let parent = node ?? model.scene.rootNode
        parent.addChildNode(head)
        parent.addChildNode(model.node)
        if node == nil { place = matrix_identity_float4x4; lookMore = .zero }
        kept = faces.map { f in
            SCNGeometryElement(data: f.withUnsafeBufferPointer { Data(buffer: $0) }, primitiveType: .triangles, primitiveCount: f.count / 3, bytesPerIndex: 4)
        }
        rebind(look)
    }

    /// Take over the skin geometry the model scene shows now (clay, colour or coverage).
    func rebind(_ look: Look) {
        self.look = look
        guard let base = model.node.geometry, let material = base.firstMaterial?.copy() as? SCNMaterial else { return }
        Shading.turnable(material, lit: look == .lit, photo: !base.sources(for: .texcoord).isEmpty)
        skinMaterial = material
        let others = base.sources.filter { $0.semantic != .vertex && $0.semantic != .normal }
        let n = field.restPositions.count
        var lo = P3(repeating: .infinity), hi = -lo
        for p in field.restPositions { lo = simd_min(lo, p); hi = simd_max(hi, p) }
        skins = buffers.map { p, m in
            func source(_ b: MTLBuffer, _ s: SCNGeometrySource.Semantic) -> SCNGeometrySource {
                SCNGeometrySource(buffer: b, vertexFormat: .float3, semantic: s, vertexCount: n, dataOffset: 0, dataStride: 16)
            }
            let g = SCNGeometry(sources: [source(p, .vertex), source(m, .normal)] + others, elements: kept.map { [$0] } ?? base.elements)
            g.materials = [material]
            g.boundingBox = (SCNVector3(lo - 0.03), SCNVector3(hi + 0.03))
            return g
        }
        for m in materials { m.setValue(look == .clay ? Float(1) : Float(0), forKey: "clay") }
        lighting()
        apply(state)
    }

    /// Where the light comes from, in the resting face's axes.
    static let lights: [(String, P3)] = [("keyDir", P3(-0.62, 0.55, 0.75)), ("fillDir", P3(0.9, 0.05, 0.6)), ("rimDir", P3(0.75, 0.45, -0.75)), ("upDir", P3(0, 1, 0))]

    private func lighting() {
        let axes = field.rig.axes
        for m in materials + [skinMaterial].compactMap({ $0 }) {
            for (key, v) in Self.lights { m.setValue(NSValue(scnVector3: SCNVector3(simd_normalize(axes * v))), forKey: key) }
        }
    }

    func apply(_ s: FaceState) {
        state = s
        guard !skins.isEmpty else { return }
        turn = (turn + 1) % skins.count
        let (p, n) = buffers[turn]
        let count = field.restPositions.count
        field.apply(s, positions: p.contents().bindMemory(to: P3.self, capacity: count),
                    normals: n.contents().bindMemory(to: P3.self, capacity: count))
        SCNTransaction.begin()
        SCNTransaction.disableActions = true
        model.node.geometry = skins[turn]
        let rig = field.rig
        // Head turn: rigid for the parts, faded out down the neck for the skin.
        let nod = s.head + lookMore
        let q = simd_quatf(angle: nod.y, axis: simd_normalize(rig.axes.columns.1))
            * simd_quatf(angle: nod.x, axis: simd_normalize(rig.axes.columns.0))
            * simd_quatf(angle: nod.z, axis: simd_normalize(rig.axes.columns.2))
        let angle = q.angle, axis = abs(angle) > 1e-5 ? q.axis : P3(0, 1, 0)
        var frame = matrix_identity_float4x4
        for k in 0..<3 { frame[k] = SIMD4(rig.axes[k] * rig.scale, 0) }
        frame[3] = SIMD4(rig.origin, 1)
        var spin = simd_float4x4(q)
        spin[3] = SIMD4(pivot - q.act(pivot), 1)
        head.simdTransform = spin * frame
        skinMaterial?.setValue(NSValue(scnVector4: SCNVector4(axis.x, axis.y, axis.z, abs(angle) > 1e-5 ? angle : 0)), forKey: "turn")
        skinMaterial?.setValue(NSValue(scnVector3: SCNVector3(pivot)), forKey: "pivot")
        // The neck bends between the collar and the underside of the jaw.
        let up = rig.axes.columns.1
        skinMaterial?.setValue(simd_dot(up, rig.world(P3(0, -172, -40))), forKey: "neckLow")
        skinMaterial?.setValue(simd_dot(up, rig.world(P3(0, -116, -40))), forKey: "neckHigh")
        let open = field.jawAngle(s)
        jawNode.simdOrientation = simd_quatf(angle: open, axis: P3(1, 0, 0))
        // How far the lips let light into the mouth.
        let light = 0.55 + 0.45 * smoothstep(open / 0.14)
        func scene(_ v: P3, _ w: Float) -> NSValue { let q = place * SIMD4(v, w); return NSValue(scnVector3: SCNVector3(q.x, q.y, q.z)) }
        for m in materials.prefix(3) {
            m.setValue(light, forKey: "openness")
            m.setValue(scene(rig.world(P3(rig.mouth.x, rig.seam.y(rig.mouth.x), rig.seam.z(rig.mouth.x) - 4)), 1), forKey: "mouthAt")
            m.setValue(scene(rig.axes.columns.2, 0), forKey: "mouthOut")
        }
        let t = simd_clamp(s.tongue, .zero, SIMD2(1, 1))
        if !(simd_distance(t, lastTongue) < 0.015) {
            tongueNode.geometry = MouthParts.tongue(raise: t.x, forward: t.y, material: tongueMaterial)
            lastTongue = t
        }
        let close = field.lidClose(s)
        for (k, node) in eyeNodes.enumerated() {
            node.simdOrientation = simd_quatf(angle: s.gaze.x, axis: P3(0, 1, 0)) * simd_quatf(angle: -s.gaze.y, axis: P3(1, 0, 0))
            // The upper lid shades the top of the eye.
            let eye = rig.eyes[k], x = eye.center.x
            let lid = eye.upper(x) - close[k] * (eye.upper(x) - eye.lower(x)) * 0.86
            let m = materials[3 + k]
            let at = head.simdTransform * SIMD4(x, lid, eye.center.z + EyeFit.radius, 1)
            m.setValue(scene(P3(at.x, at.y, at.z), 1), forKey: "lidAt")
            m.setValue(scene(simd_normalize(simd_make_float3(head.simdTransform.columns.1)), 0), forKey: "headUp")
            m.setValue(rig.scale, forKey: "unit")
        }
        SCNTransaction.commit()
    }
}

/// One small lighting model for every surface of the character, so skin, teeth and eyes sit in
/// the same light: a warm key from the upper left, a dim cool fill, a rim, and a soft sky.
enum Shading {
    static let arguments = """
        float3 keyDir;
        float3 fillDir;
        float3 rimDir;
        float3 upDir;
        float clay;
        """
    static let functions = """
        float3 facerView(float3 d, float4x4 m) { return normalize((m * float4(d, 0.0)).xyz); }
        float3 facerLight(float3 base, float3 N, float3 V, float3 key, float3 fill, float3 rim, float3 up,
                          float3 wrap, float gloss, float power) {
            float3 k = saturate((dot(N, key) + wrap) / (1.0 + wrap));
            float3 f = saturate((dot(N, fill) + 0.35) / 1.35);
            float sky = 0.5 + 0.5 * dot(N, up);
            float3 ambient = mix(float3(0.30, 0.235, 0.22), float3(0.46, 0.48, 0.52), sky);
            float3 c = base * (ambient + k * float3(0.80, 0.745, 0.68) + f * float3(0.12, 0.15, 0.20));
            float edge = pow(1.0 - saturate(dot(N, V)), 4.0);
            float3 h = normalize(key + V);
            float spec = pow(saturate(dot(N, h)), power) * (0.6 + 0.4 * edge);
            float3 hf = normalize(fill + V);
            spec += 0.25 * pow(saturate(dot(N, hf)), power);
            // Dark hollows (mouth, nostrils, deep hair) catch no sheen.
            float lively = smoothstep(0.03, 0.22, dot(base, float3(0.3, 0.59, 0.11)));
            c += lively * gloss * spec * float3(1.0, 0.95, 0.88);
            c += edge * saturate(dot(N, rim) + 0.25) * float3(0.20, 0.22, 0.25) * lively;
            return c;
        }
        float3 facerTone(float3 c) { c = max(c, 0.0); return c * (1.0 + 0.12 * c) / (0.93 + 0.32 * c); }
        """

    /// Let a skin material turn with the head, and light it if asked.
    static func turnable(_ m: SCNMaterial, lit: Bool, photo: Bool) {
        var mods = m.shaderModifiers ?? [:]
        mods[.geometry] = """
            #pragma arguments
            float4 turn;
            float3 pivot;
            float neckLow;
            float neckHigh;
            float3 upDir;
            #pragma body
            float w = smoothstep(neckLow, neckHigh, dot(_geometry.position.xyz, upDir));
            float a = turn.w * w, ca = cos(a), sa = sin(a);
            float3 ax = turn.xyz, p = _geometry.position.xyz - pivot, nn = _geometry.normal;
            _geometry.position.xyz = pivot + p * ca + cross(ax, p) * sa + ax * dot(ax, p) * (1.0 - ca);
            _geometry.normal = nn * ca + cross(ax, nn) * sa + ax * dot(ax, nn) * (1.0 - ca);
            """
        if lit {
            let base = photo ? "mix(float3(_surface.diffuse.rgb), float3(_surface.emission.rgb), float(_surface.multiply.r))"
                             : "float3(_surface.diffuse.rgb)"
            mods[.fragment] = """
                #pragma arguments
                \(arguments)
                #pragma declaration
                \(functions)
                #pragma body
                float3 base = \(base);
                float3 N = normalize(_surface.normal), V = normalize(_surface.view), P = _surface.position;
                // Fine relief from the photo: dark pores, creases and hairs sit a little lower.
                float lum = dot(base, float3(0.3, 0.59, 0.11));
                float3 px = dfdx(P), py = dfdy(P), r1 = cross(py, N), r2 = cross(N, px);
                float det = dot(px, r1);
                float3 g = sign(det) * (dfdx(lum) * r1 + dfdy(lum) * r2);
                float3 B = normalize(abs(det) * N - 0.0011 * clamp(g, -2.0 * abs(det) * 1000.0, 2.0 * abs(det) * 1000.0));
                float4x4 vt = scn_frame.viewTransform;
                float red = saturate((base.r - base.b) * 2.2);
                float3 c = facerLight(base, B, V, facerView(keyDir, vt), facerView(fillDir, vt), facerView(rimDir, vt), facerView(upDir, vt),
                                      mix(float3(0.15), float3(0.50, 0.24, 0.17), red), 0.05 + 0.09 * red, 22.0);
                _output.color.rgb = facerTone(c);
                _output.color.a = 1.0;
                """
        }
        m.shaderModifiers = mods
        m.setValue(Float(0), forKey: "clay")
    }

    /// Teeth, gums, tongue: vertex-coloured and wet, darker deeper in the mouth.
    static func part(gloss: Float, power: Float, occlusion: Bool) -> SCNMaterial {
        let m = SCNMaterial()
        m.lightingModel = .constant
        m.diffuse.contents = CGColor(gray: 1, alpha: 1)
        m.isDoubleSided = true
        m.shaderModifiers = [.fragment: """
            #pragma arguments
            \(arguments)
            float openness;
            float3 mouthAt;
            float3 mouthOut;
            #pragma declaration
            \(functions)
            #pragma body
            float4x4 vt = scn_frame.viewTransform;
            float3 base = mix(float3(_surface.diffuse.rgb), float3(0.42), clay);
            float3 N = normalize(_surface.normal), V = normalize(_surface.view);
            float3 at = (vt * float4(mouthAt, 1.0)).xyz;
            float deep = max(0.0, dot(at - _surface.position, facerView(mouthOut, vt)));
            float under = dot(at - _surface.position, facerView(upDir, vt));
            float shade = openness * mix(0.42, 1.0, smoothstep(-0.0035, 0.0028, under)) * exp(-max(0.0, deep - 0.009) / 0.0085);
            float3 c = facerLight(base, N, V, facerView(keyDir, vt), facerView(fillDir, vt), facerView(rimDir, vt), facerView(upDir, vt),
                                  float3(0.5, 0.42, 0.38), \(gloss) * shade, \(power));
            _output.color.rgb = facerTone(c * shade);
            _output.color.a = 1.0;
            """]
        m.setValue(Float(0), forKey: "clay")
        m.setValue(Float(1), forKey: "openness")
        return m
    }

    static func eye(_ texture: CGImage) -> SCNMaterial {
        let m = SCNMaterial()
        m.lightingModel = .constant
        m.diffuse.contents = texture
        m.diffuse.mipFilter = .linear
        m.isDoubleSided = true
        m.shaderModifiers = [.fragment: """
            #pragma arguments
            \(arguments)
            float3 lidAt;
            float3 headUp;
            float unit;
            #pragma declaration
            \(functions)
            #pragma body
            float4x4 vt = scn_frame.viewTransform;
            float3 base = mix(float3(_surface.diffuse.rgb), float3(0.45), clay);
            float3 N = normalize(_surface.normal), V = normalize(_surface.view);
            float below = dot((vt * float4(lidAt, 1.0)).xyz - _surface.position, facerView(headUp, vt)) / unit;
            float shade = mix(0.38, 1.0, smoothstep(-0.8, 3.6, below)) * mix(0.55, 1.0, smoothstep(0.45, 0.92, dot(N, V)));
            float3 key = facerView(keyDir, vt);
            float3 c = facerLight(base, N, V, key, facerView(fillDir, vt), facerView(rimDir, vt) * 0.0, facerView(upDir, vt),
                                  float3(0.45, 0.36, 0.33), 0.0, 10.0) * shade * 0.92;
            // A window-shaped catchlight and a dim one opposite.
            float3 R = reflect(-V, N);
            float3 side = normalize(cross(facerView(upDir, vt), key)), top = cross(key, side);
            float2 q = float2(dot(R, side), dot(R, top));
            float win = (1.0 - smoothstep(0.055, 0.085, abs(q.x))) * (1.0 - smoothstep(0.065, 0.095, abs(q.y))) * step(0.0, dot(R, key));
            c += win * 0.85 * smoothstep(0.2, 1.6, below);
            c += 0.10 * pow(saturate(dot(R, facerView(fillDir, vt))), 60.0);
            _output.color.rgb = facerTone(c);
            _output.color.a = 1.0;
            """]
        m.setValue(Float(0), forKey: "clay")
        return m
    }
}
