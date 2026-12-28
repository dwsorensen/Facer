import SceneKit

// The expression rig's control points drawn over the model: a bright dot where each handle is
// now, a small grey dot where it started and a line between them.
final class HandleOverlay {
    let root = SCNNode()
    private let dots: [SCNNode]
    private let rests: [SCNNode]
    private let lines = SCNNode()
    private(set) var positions: [SIMD3<Float>] = []
    /// Outward face direction, for deciding which handles face the camera.
    let front: SIMD3<Float>
    var highlighted: Int? { didSet { if highlighted != oldValue { recolor() } } }

    private static func material(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat, glow: CGFloat) -> SCNMaterial {
        let m = SCNMaterial()
        m.lightingModel = .lambert
        m.diffuse.contents = CGColor(red: r, green: g, blue: b, alpha: 1)
        m.emission.contents = CGColor(red: r * glow, green: g * glow, blue: b * glow, alpha: 1)
        return m
    }
    private static let normal = material(0.36, 0.89, 0.78, glow: 0.45)
    private static let hot = material(1, 0.62, 0.2, glow: 0.6)

    init(radii: [CGFloat], front: SIMD3<Float>) {
        self.front = front
        let rest = SCNMaterial()
        rest.lightingModel = .constant
        rest.diffuse.contents = CGColor(gray: 0.85, alpha: 0.7)
        dots = radii.map { radius in
            let s = SCNSphere(radius: radius)
            s.segmentCount = 16
            s.materials = [Self.normal]
            let n = SCNNode(geometry: s)
            n.name = "handle"
            n.renderingOrder = 10
            return n
        }
        rests = radii.map { radius in
            let s = SCNSphere(radius: radius * 0.4)
            s.segmentCount = 8
            s.materials = [rest]
            let n = SCNNode(geometry: s)
            n.renderingOrder = 10
            return n
        }
        for n in dots + rests + [lines] { root.addChildNode(n) }
        root.isHidden = true
    }

    func update(rest: [SIMD3<Float>], moved: [SIMD3<Float>]) {
        positions = moved
        var segments = [SIMD3<Float>]()
        var indices = [UInt16]()
        for k in dots.indices {
            dots[k].simdPosition = moved[k]
            rests[k].simdPosition = rest[k]
            let still = simd_distance(rest[k], moved[k]) < 0.0004
            rests[k].isHidden = still
            if !still {
                indices += [UInt16(segments.count), UInt16(segments.count + 1)]
                segments += [rest[k], moved[k]]
            }
        }
        guard !indices.isEmpty else { lines.geometry = nil; return }
        let source = SCNGeometrySource(vertices: segments.map { SCNVector3($0) })
        let element = SCNGeometryElement(indices: indices, primitiveType: .line)
        let g = SCNGeometry(sources: [source], elements: [element])
        let m = SCNMaterial()
        m.lightingModel = .constant
        m.diffuse.contents = CGColor(gray: 1, alpha: 0.75)
        g.materials = [m]
        lines.geometry = g
        lines.renderingOrder = 10
    }

    private func recolor() {
        for (k, n) in dots.enumerated() {
            n.geometry?.materials = [k == highlighted ? Self.hot : Self.normal]
            n.scale = k == highlighted ? SCNVector3(1.3, 1.3, 1.3) : SCNVector3(1, 1, 1)
        }
    }
}

/// What the pointer or a finger does to a handle.
enum HandleEvent { case hover(Int?), begin(Int), drag(Int, SIMD3<Float>), end(Int), reset(Int) }

extension SCNView {
    /// The visible handle within `reach` points of a cursor or finger. `occlusion` ray-casts the scene,
    /// which is too slow for every mouse move on large meshes.
    func pick(_ handles: HandleOverlay?, _ at: CGPoint, reach: CGFloat, occlusion: Bool) -> Int? {
        guard let h = handles, !h.root.isHidden, let cam = pointOfView else { return nil }
        let eye = cam.simdWorldPosition
        var best: (Int, CGFloat)?
        for (k, p) in h.positions.enumerated() {
            let s = projectPoint(SCNVector3(p))
            let d = hypot(CGFloat(s.x) - at.x, CGFloat(s.y) - at.y)
            guard s.z > 0, s.z < 1, d < reach, d < (best?.1 ?? .infinity) else { continue }
            guard simd_dot(h.front, simd_normalize(eye - p)) > 0.1 else { continue }
            if occlusion {
                let hits = hitTest(CGPoint(x: CGFloat(s.x), y: CGFloat(s.y)),
                                   options: [.searchMode: SCNHitTestSearchMode.closest.rawValue, .ignoreHiddenNodes: true])
                if let hit = hits.first, hit.node.name != "handle",
                   simd_distance(eye, SIMD3<Float>(hit.worldCoordinates)) < simd_distance(eye, p) - 0.006 { continue }
            }
            best = (k, d)
        }
        return best?.0
    }

    func ray(_ at: CGPoint) -> (SIMD3<Float>, SIMD3<Float>) {
        let a = SIMD3<Float>(unprojectPoint(SCNVector3(at.x, at.y, 0)))
        let b = SIMD3<Float>(unprojectPoint(SCNVector3(at.x, at.y, 1)))
        return (a, simd_normalize(b - a))
    }

    func intersect(_ at: CGPoint, _ plane: SIMD3<Float>, _ normal: SIMD3<Float>) -> SIMD3<Float>? {
        let (o, d) = ray(at)
        let denom = simd_dot(d, normal)
        guard abs(denom) > 1e-4 else { return nil }
        return o + d * (simd_dot(plane - o, normal) / denom)
    }
}
