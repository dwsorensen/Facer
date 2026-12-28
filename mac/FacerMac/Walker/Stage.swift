import SceneKit
import simd

/// The whole walking character on its ground: the scan's head on the generated body.
final class Stage {
    let bust: Bust
    let body: Body
    var gait = Gait()
    let puppet: Puppet
    private let model: ModelScene
    private let root = SCNNode()                // the ground's frame: y up from the floor, metres
    private let carrier = SCNNode()             // scan coordinates, moved with the chest
    private let sun = SCNNode(), shade = SCNNode()
    private let floor: SCNMaterial
    private var lights = [SCNNode]()            // the viewer's own, off while walking
    private let camera: SCNNode
    private let range: (Double, Double)
    // Third-person camera.
    var yaw: Float = 0.45, pitch: Float = 0.10, distance: Float = 3.4
    private var focus = V3.zero

    init?(portrait: Portrait, puppet: Puppet, bust: Bust, garments: Garments) {
        guard let model = portrait.model, let device = MTLCreateSystemDefaultDevice(), let body = Body(garments, device: device) else { return nil }
        self.bust = bust
        self.body = body
        self.puppet = puppet
        self.model = model
        camera = portrait.camera
        range = (camera.camera!.zNear, camera.camera!.zFar)
        let axes = puppet.field.rig.axes
        floor = Self.ground()
        let r = simd_float3x3(columns: (simd_make_float3(bust.toBody.columns.0), simd_make_float3(bust.toBody.columns.1), simd_make_float3(bust.toBody.columns.2)))
        // The key light's side, but higher, so the shadow stays short.
        let high = simd_normalize(axes * V3(-0.55, 1.0, 0.60))
        toSun = simd_normalize(r * high)
        for m in [body.material, floor] { m.setValue(NSValue(scnVector3: SCNVector3(high)), forKey: "sunDir") }
        for m in [body.material, floor] {
            for (k, v) in Puppet.lights { m.setValue(NSValue(scnVector3: SCNVector3(simd_normalize(axes * v))), forKey: k) }
            m.setValue(Float(0), forKey: "clay")
        }
        root.simdTransform = bust.toBody.inverse
        portrait.scene.rootNode.enumerateHierarchy { n, _ in if n.light != nil, !n.isHidden { lights.append(n) } }
        lights.forEach { $0.isHidden = true }
        portrait.scene.rootNode.addChildNode(root)
        root.addChildNode(body.node)
        root.addChildNode(carrier)
        let plane = SCNPlane(width: 80, height: 80)
        plane.materials = [floor]
        let ground = SCNNode(geometry: plane)
        ground.simdOrientation = turn(axisX, -.pi / 2)
        ground.castsShadow = false
        ground.renderingOrder = -5
        root.addChildNode(ground)

        let l = SCNLight()
        l.type = .directional
        l.intensity = 1000
        l.color = CGColor(gray: 1, alpha: 1)
        l.castsShadow = true
        l.shadowColor = CGColor(gray: 0, alpha: 1)
        l.shadowMapSize = CGSize(width: 2048, height: 2048)
        l.shadowRadius = 5
        l.shadowSampleCount = 24
        l.orthographicScale = 1.9
        l.zNear = 0.5; l.zFar = 8
        l.shadowBias = 1.5
        l.automaticallyAdjustsShadowProjection = false
        l.maximumShadowDistance = 60
        sun.light = l
        root.addChildNode(sun)

        // The scan's million triangles stay out of the shadow map; a plain head and hood stand in.
        for (c, s) in [(V3(0, 1.72, 0.045), V3(0.085, 0.125, 0.105)), (V3(0, 1.56, 0.0), V3(0.13, 0.05, 0.13))] {
            let g = SCNSphere(radius: 1)
            g.segmentCount = 24
            let m = SCNMaterial()
            m.colorBufferWriteMask = []
            m.writesToDepthBuffer = false
            g.materials = [m]
            let n = SCNNode(geometry: g)
            n.simdPosition = c; n.simdScale = s
            shade.addChildNode(n)
        }
        root.addChildNode(shade)
        model.node.castsShadow = false
        puppet.ride(carrier, faces: bust.faces)
        camera.camera?.zNear = 0.05
        camera.camera?.zFar = 80
        focus = gait.position
        update(0)
    }
    private let toSun: V3

    /// Put the scan back where it was.
    func leave() {
        puppet.ride(nil, faces: nil)
        model.node.castsShadow = true
        root.removeFromParentNode()
        lights.forEach { $0.isHidden = false }
        camera.camera?.zNear = range.0
        camera.camera?.zFar = range.1
        camera.camera?.fieldOfView = 35
    }

    func step(_ dt: Float, wish: V3, fast: Bool) {
        gait.step(dt, wish: wish, fast: fast)
        update(dt)
    }

    /// Where a push on the stick (x right, y away from the camera) points on the ground.
    func direction(_ stick: SIMD2<Float>) -> V3 {
        let away = V3(-sinf(yaw), 0, -cosf(yaw)), right = V3(cosf(yaw), 0, -sinf(yaw))
        return away * stick.y + right * stick.x
    }

    private func update(_ dt: Float) {
        let pose = gait.pose
        body.apply(pose)
        let chest = pose.matrix(.chest)
        SCNTransaction.begin()
        SCNTransaction.disableActions = true
        carrier.simdTransform = chest * bust.toBody
        shade.simdTransform = chest
        puppet.place = root.simdTransform * carrier.simdTransform
        puppet.lookMore = gait.look
        puppet.apply(puppet.state)
        let middle = gait.position + V3(0, 0.75, 0)
        sun.simdPosition = middle + toSun * 4
        sun.simdOrientation = simd_quatf(from: V3(0, 0, -1), to: -toSun)
        for (i, j) in [Joint.footL, .footR].enumerated() {
            let m = pose.matrix(j), t = pose.matrix(i == 0 ? .toeL : .toeR), x = (i == 0 ? 1 : -1) * Frame.foot.x
            let heel = m * SIMD4(x, 0, Frame.foot.z - 0.05, 1), ball = t * SIMD4(x, 0, Frame.foot.z + 0.15, 1)
            floor.setValue(NSValue(scnVector4: SCNVector4(heel.x, heel.y, heel.z, 0)), forKey: i == 0 ? "heelL" : "heelR")
            floor.setValue(NSValue(scnVector4: SCNVector4(ball.x, ball.y, ball.z, 0)), forKey: i == 0 ? "ballL" : "ballR")
        }
        floor.setValue(NSValue(scnVector3: SCNVector3(gait.position)), forKey: "who")
        focus += (gait.position - focus) * (dt > 0 ? 1 - expf(-dt * 10) : 1)
        aim()
        SCNTransaction.commit()
    }

    func orbit(_ dx: Float, _ dy: Float) {
        yaw -= dx * 0.007
        pitch = min(1.35, max(-0.25, pitch + dy * 0.007))
    }

    /// Look at the character from its front (0), left (-90), right or back.
    func face(_ degrees: Float) {
        yaw = gait.heading + degrees * .pi / 180
        pitch = 0.10
        distance = 3.4
    }

    /// Camera behind a point at chest height, orbiting the character.
    func aim(height: Float = 1.08, fov: CGFloat = 36) {
        let at = focus + V3(0, height, 0)
        let back = V3(sinf(yaw) * cosf(pitch), sinf(pitch), cosf(yaw) * cosf(pitch))
        var eye = at + back * distance
        eye.y = max(eye.y, 0.12)
        let z = simd_normalize(eye - at), x = simd_normalize(simd_cross(axisY, z))
        var m = simd_float4x4(simd_quatf(simd_float3x3(columns: (x, simd_cross(z, x), z))))
        m[3] = SIMD4(eye, 1)
        camera.simdTransform = root.simdTransform * m
        camera.camera?.fieldOfView = fov
    }

    /// Polished concrete in one-metre slabs that fades into the backdrop.
    private static func ground() -> SCNMaterial {
        let m = SCNMaterial()
        m.lightingModel = .lambert
        m.diffuse.contents = CGColor(gray: 1, alpha: 1)
        m.blendMode = .alpha
        m.writesToDepthBuffer = true
        m.shaderModifiers = [
            .geometry: """
            #pragma varyings
            float2 spot;
            #pragma body
            out.spot = float2(_geometry.position.x, -_geometry.position.y);
            """,
            .fragment: """
            #pragma transparent
            #pragma arguments
            \(Shading.arguments)
            float4 heelL;
            float4 ballL;
            float4 heelR;
            float4 ballR;
            float3 who;
            float3 sunDir;
            #pragma declaration
            \(Body.noiseSource)
            float wkFoot(float2 q, float4 a, float4 b) {
                float2 ab = b.xz - a.xz;
                float t = saturate(dot(q - a.xz, ab) / max(dot(ab, ab), 1e-5));
                float d = length(q - a.xz - ab * t), h = max(0.0, mix(a.y, b.y, t));
                float r = 0.045 + h * 0.8;
                return 1.0 - 0.62 * exp(-h * 14.0) * (1.0 - smoothstep(r * 0.6, r * 2.1, d));
            }
            #pragma body
            float2 q = in.spot;
            float dist = length(_surface.position);
            // SceneKit's own diffuse term holds the shadow; divide its angle back out.
            float lit = saturate(_lightingContribution.diffuse.r / max(0.05, dot(normalize(_surface.normal), normalize((scn_frame.viewTransform * float4(sunDir, 0.0)).xyz))));
            float2 cell = abs(fract(q) - 0.5), width = fwidth(q);
            float2 gap = smoothstep(0.5 - 0.004 - width * 1.2, 0.5 - 0.004 + width * 0.2, cell) * saturate(0.012 / max(width, 1e-5));
            float joint = max(gap.x, gap.y);
            float2 id = floor(q);
            float tone = 0.155 * (1.0 + 0.10 * (wkHash(float3(id, 3.0)) - 0.5));
            float near = 1.0 - smoothstep(2.0, 9.0, dist);
            tone *= 1.0 + 0.16 * wkNoise(float3(q * 1.7, 0.0)) + 0.12 * wkNoise(float3(q * 7.0, 2.0)) + near * 0.14 * wkNoise(float3(q * 60.0, 5.0)) ;
            float3 base = tone * float3(0.94, 0.98, 1.04);
            base *= 1.0 - 0.62 * joint;
            float away = length(q - who.xz);
            float body = 1.0 - 0.30 * exp(-away * away / 0.10);
            float feet = wkFoot(q, heelL, ballL) * wkFoot(q, heelR, ballR);
            float3 c = base * (float3(0.50, 0.53, 0.58) * body + float3(1.0, 0.93, 0.85) * lit) * feet;
            // A pool of light where the character is.
            c *= mix(0.55, 1.0, exp(-away * away / 14.0));
            float fade = 1.0 - smoothstep(3.5, 13.0, away);
            _output.color = float4(c * fade, fade);
            """]
        return m
    }
}
