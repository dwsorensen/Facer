import SceneKit
import simd

/// One model (or, on the Mac, one depth frame) as a scene, and which surface it shows.
enum Surface: String, CaseIterable {
    case clay = "Clay", color = "Color", character = "Character", coverage = "Coverage"
    /// Needs the photo.
    var painted: Bool { self == .color || self == .character }
}

final class Portrait {
    let scene: SCNScene
    let camera: SCNNode
    let center, up, front: SIMD3<Float>
    /// What the camera looks at to begin with, about eye level.
    var target: SIMD3<Float> { model?.target ?? center }
    let distance: Float
    let fieldOfView: Float
    let model: ModelScene?
    private(set) var mesh: FusedMesh?
    let frame: SelfieMesh?
    var photo: PhotoPaint.Surface?
    private var frameNode: SCNNode?
    private var shape, rgb: SCNGeometry?
    private(set) var surface: Surface?
    /// The face rig, once something has moved the face. Draws the model from then on.
    var puppet: Puppet? {
        // the inside of the resting head would show through an open mouth
        didSet { model?.node.childNode(withName: "inside", recursively: false)?.isHidden = puppet != nil }
    }

    init(mesh: FusedMesh) {
        let m = ModelScene(mesh: mesh)
        self.mesh = mesh
        frame = nil
        model = m
        scene = m.scene
        camera = m.cameraNode
        up = m.up
        let axis = SIMD3<Float>(0, 0, -1)
        front = simd_normalize(axis - up * simd_dot(axis, up))
        distance = simd_distance(camera.simdPosition, m.target)
        // Frame the projected bust rather than aiming at eye level. Sample the
        // surface so a few outlying low-confidence points don't set the zoom.
        let fit = Self.fit(mesh, target: m.target, up: up, front: front, distance: distance)
        center = fit.center
        fieldOfView = fit.angle
    }

    private static func fit(_ mesh: FusedMesh, target: SIMD3<Float>, up: SIMD3<Float>,
                            front: SIMD3<Float>, distance: Float) -> (center: SIMD3<Float>, angle: Float) {
        let right = simd_cross(up, front)
        var focus = target
        var angle: Float = 35
        for _ in 0..<2 {
            var xs = [Float](), ys = [Float]()
            for i in stride(from: 0, to: mesh.vertices.count, by: max(1, mesh.vertices.count / 12000)) {
                let v = mesh.vertices[i] - focus
                let depth = distance - simd_dot(v, front)
                guard depth > 0.05, mesh.confidence[i] >= 0.3 else { continue }
                xs.append(simd_dot(v, right) / depth)
                ys.append(simd_dot(v, up) / depth)
            }
            guard xs.count > 20 else { break }
            xs.sort()
            ys.sort()
            let i = xs.count / 500, j = xs.count - 1 - i
            let span = max(ys[j] - ys[i], (xs[j] - xs[i]) * 0.82)
            angle = min(65, max(15, 360 / Float.pi * atan(span / 1.52)))
            let x = (xs[i] + xs[j]) / 2
            let y = (ys[i] + ys[j]) / 2 - 0.045 * span
            focus += (x * right + y * up) * distance * 0.82
        }
        return (focus, angle)
    }

    init(frame: SelfieMesh) {
        self.frame = frame
        model = nil
        mesh = nil
        scene = SCNScene()
        camera = SCNNode()
        camera.camera = SCNCamera()
        camera.camera?.fieldOfView = 40
        camera.camera?.zNear = 0.005
        camera.camera?.zFar = 5
        scene.rootNode.addChildNode(camera)
        center = frame.center
        up = [0,1,0]
        front = [0,0,1]
        distance = 0.6
        fieldOfView = 40
        let g = frame.geometry()
        let clay = SCNGeometry(sources: g.sources.filter { $0.semantic != .color }, elements: g.elements)
        for geometry in [g, clay] {
            let material = SCNMaterial()
            material.isDoubleSided = true
            material.lightingModel = geometry === g ? .constant : .blinn
            material.diffuse.contents = CGColor(gray: geometry === g ? 1 : 0.75, alpha: 1)
            geometry.materials = [material]
        }
        rgb = g
        shape = clay
        let node = SCNNode(geometry: g)
        frameNode = node
        scene.rootNode.addChildNode(node)
        for type in [SCNLight.LightType.directional, .ambient] {
            let light = SCNNode()
            light.light = SCNLight()
            light.light?.type = type
            light.light?.intensity = type == .ambient ? 260 : 900
            light.eulerAngles = SCNVector3(-0.5, 0.6, 0)
            camera.addChildNode(light)
        }
    }

    /// Show another mesh in the same scene, camera unmoved. The photo and the rig belonged to the old one.
    func replace(mesh new: FusedMesh) {
        puppet?.remove()
        puppet = nil
        photo = nil
        mesh = new
        model?.update(mesh: new)
        redisplay()
    }

    /// Re-apply the surface after the model's geometry was replaced.
    func redisplay() {
        let mode = surface ?? .clay
        surface = nil
        display(mode)
    }

    func display(_ mode: Surface) {
        let actual = mode.painted && model != nil && photo == nil ? Surface.clay : mode
        guard surface != actual else { return }
        surface = actual
        model?.coverage = actual == .coverage
        model?.showPhoto(actual.painted ? photo : nil)
        puppet?.rebind(actual == .character ? .lit : actual == .color ? .photo : .clay)
        frameNode?.geometry = actual.painted ? rgb : shape
    }
}
