// A model as a sculpture on a plinth: the picture on the shelf, and the stand and materials of the
// model page. Also which directions of the head were never seen (HeadCoverage).
//
// Scans end in ragged shoulders. The shelf's picture turns them into a bust: below the chin the
// surface is cut along a cone that stands on the plinth. Only the picture is cut, never the model.

import CoreGraphics
import Foundation
import ImageIO
import SceneKit
import UniformTypeIdentifiers
import simd

/// Which directions around the head have a surface. Sector 0 is centred on the face; they run
/// towards the subject's left.
struct HeadCoverage: Codable, Equatable {
    static let sectors = 72
    var open: [Bool]
    var crownOpen: Bool
    var openFraction: Double { Double(open.filter { $0 }.count) / Double(max(open.count, 1)) }
    var isWhole: Bool { !crownOpen && openFraction < 0.03 }

    init(open: [Bool], crownOpen: Bool) { self.open = open; self.crownOpen = crownOpen }

    init(_ mesh: FusedMesh) {
        let n = Self.sectors, bands = 8
        let up = SIMD3<Float>(simd_normalize(mesh.up))
        let axis = SIMD3<Float>(0, 0, -1), front = simd_normalize(axis - up * simd_dot(axis, up)), left = simd_cross(up, front)
        let frame = BustFrame(mesh)
        // confident surface per direction and height, from 3 to 19 cm below the crown
        var hits = [Bool](repeating: false, count: n * bands), crown = [Bool](repeating: false, count: 12)
        for (p, c) in zip(mesh.vertices, mesh.confidence) where c >= 0.5 {
            let d = p - frame.axis, h = frame.crown - simd_dot(p, up)
            let x = simd_dot(d, left), y = simd_dot(d, front), r = (x * x + y * y).squareRoot()
            let turn = atan2(x, y) / (2 * .pi)
            if h > 0.03, h < 0.19, r > 0.03, r < 0.16 {
                let s = (Int((turn * Float(n)).rounded()) + n) % n
                hits[s * bands + min(bands - 1, Int((h - 0.03) / 0.16 * Float(bands)))] = true
            }
            if h < 0.05, r < 0.07 { crown[(Int((turn * 12).rounded(.down)) + 12) % 12] = true }
        }
        open = (0..<n).map { s in (0..<bands).filter { hits[s * bands + $0] }.count < bands / 2 }
        crownOpen = crown.filter { $0 }.count < 8
    }

    /// Where the biggest opening is, as degrees from the face (nil: no opening worth naming).
    var gap: (centre: Double, width: Double)? {
        let n = open.count
        guard n > 0, open.contains(true) else { return nil }
        if !open.contains(false) { return (180, 360) }
        var best = (start: 0, length: 0), run = 0
        for i in 0..<(2 * n) {
            run = open[i % n] ? min(run + 1, n) : 0
            if run > best.length { best = (i - run + 1, run) }
        }
        let step = 360 / Double(n)
        guard Double(best.length) * step >= 15 else { return nil }
        let c = (Double(best.start) + Double(best.length - 1) / 2) * step
        return (c.truncatingRemainder(dividingBy: 360), Double(best.length) * step)
    }

    /// One short line for the shelf and the model page.
    var note: String {
        if let gap {
            if gap.width > 200 { return "Only the front is done" }
            switch gap.centre {
            case 130...230: return "The back is open"
            case 30..<130: return "The left side is open"
            case 230..<330: return "The right side is open"
            default: return "The face is open"
            }
        }
        return crownOpen ? "The crown is open" : "Whole head"
    }
}

/// Crown height, vertical axis through the head and base height of a model, robust to strays.
struct BustFrame {
    let up: SIMD3<Float>
    let crown, base, bottom: Float
    /// A point on the vertical axis through the head.
    let axis: SIMD3<Float>
    /// Half the width of what stands on the plinth, near the base.
    let reach: Float
    static let depth: Float = 0.315          // crown to plinth, metres

    init(_ mesh: FusedMesh) {
        let up = SIMD3<Float>(simd_normalize(mesh.up))
        let step = max(1, mesh.vertices.count / 40_000)
        var heights = [Float]()
        for i in Swift.stride(from: 0, to: mesh.vertices.count, by: step) where mesh.confidence[i] >= 0.3 {
            heights.append(simd_dot(mesh.vertices[i], up))
        }
        heights.sort()
        let top = heights.isEmpty ? 0 : heights[min(heights.count - 1, heights.count * 998 / 1000)]
        let low = heights.isEmpty ? 0 : heights[heights.count / 25]
        // the head only: between 4 and 18 cm below the crown
        var sides = [Float]()
        let axis = SIMD3<Float>(0, 0, -1), front = simd_normalize(axis - up * simd_dot(axis, up)), left = simd_cross(up, front)
        var xs = [Float](), ys = [Float]()
        for i in Swift.stride(from: 0, to: mesh.vertices.count, by: step) where mesh.confidence[i] >= 0.3 {
            let p = mesh.vertices[i], h = top - simd_dot(p, up)
            if h > 0.04, h < 0.18 { xs.append(simd_dot(p, left)); ys.append(simd_dot(p, front)) }
            if h > min(Self.depth, top - low) - 0.03 { sides.append(abs(simd_dot(p, left))) }
        }
        xs.sort(); ys.sort()
        func at(_ a: [Float], _ q: Float) -> Float { a.isEmpty ? 0 : a[min(a.count - 1, Int(Float(a.count) * q))] }
        // front of the face to the axis: half a head (9.5 cm), whether or not the back was seen
        let x = (at(xs, 0.02) + at(xs, 0.98)) / 2, y = at(ys, 0.985) - 0.125
        self.up = up
        crown = top
        // a finished model has a flat base: stand it on that, not on where most of it ends
        bottom = mesh.isPreview ? low : (mesh.vertices.lazy.map { simd_dot($0, up) }.min() ?? low)
        base = max(top - Self.depth, low)
        self.axis = left * x + front * y
        sides.sort()
        reach = at(sides, 0.95)
    }
}

enum Bust {
    static let size = CGSize(width: 720, height: 916)

    // In Caches, not in the scan: a backed-up scan must stay identical to its archive.
    private static let folder: URL = {
        let f = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("Busts-v1")
        try? FileManager.default.createDirectory(at: f, withIntermediateDirectories: true)
        return f
    }()
    static func url(_ scan: URL) -> URL { folder.appendingPathComponent(scan.lastPathComponent + ".png") }
    static func coverageURL(_ scan: URL) -> URL { folder.appendingPathComponent(scan.lastPathComponent + ".json") }

    /// Forget pictures of scans that are gone.
    static func prune(keeping names: Set<String>) {
        for f in (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        where !names.contains(f.deletingPathExtension().lastPathComponent) { try? FileManager.default.removeItem(at: f) }
    }

    static func coverage(_ scan: URL) -> HeadCoverage? {
        (try? Data(contentsOf: coverageURL(scan))).flatMap { try? JSONDecoder().decode(HeadCoverage.self, from: $0) }
    }

    /// Make the shelf's picture and the coverage if the model has none yet, or a newer model.
    @discardableResult
    static func ensure(_ scan: URL, mesh: FusedMesh? = nil) -> Bool {
        func date(_ u: URL) -> Date? { (try? FileManager.default.attributesOfItem(atPath: u.path))?[.modificationDate] as? Date }
        guard let made = date(ModelStore.folder(scan).appendingPathComponent("head.ply")) else { return false }
        if let have = date(url(scan)), have >= made, coverage(scan) != nil { return false }
        guard let mesh = mesh ?? ModelStore.load(scan)?.0, !mesh.isEmpty else { return false }
        try? JSONEncoder().encode(HeadCoverage(mesh)).write(to: coverageURL(scan), options: .atomic)
        guard let image = render(mesh),
              let out = CGImageDestinationCreateWithURL(url(scan) as CFURL, UTType.png.identifier as CFString, 1, nil) else { return false }
        CGImageDestinationAddImage(out, image, nil)
        return CGImageDestinationFinalize(out)
    }

    static func render(_ mesh: FusedMesh, azimuth: Float = 24, device: MTLDevice? = nil) -> CGImage? {
        let model = ModelScene(mesh: mesh), f = BustFrame(mesh)
        model.scene.background.contents = CGColor(gray: 0, alpha: 0)
        PlinthStand.dress(model, frame: f, cut: true)
        // the stand's foot at the bottom of the picture, the crown near the top
        let foot = f.axis + f.up * f.base, camera = model.cameraNode.camera!
        camera.fieldOfView = 20
        camera.projectionDirection = .vertical
        model.setView(azimuth: azimuth, elevation: 5, target: foot + f.up * 0.129, distance: 1.36)
        return model.snapshot(width: Int(size.width), height: Int(size.height), device: device)
    }
}

/// The stand, and the clay the model is made of on it.
enum PlinthStand {
    static let height: Float = 0.052
    static let clay = SIMD3<Float>(0.90, 0.89, 0.865)

    /// Replaces the model's materials with clay in daylight and puts it on a plinth. `cut`: turn
    /// the shoulders into a bust.
    static func dress(_ model: ModelScene, frame f: BustFrame, cut: Bool) {
        let old = model.scene.rootNode.childNode(withName: "plinth", recursively: false)
        old?.removeFromParentNode()
        let stand = SCNNode()
        stand.name = "plinth"
        let radius: Float = cut ? 0.084 : max(0.10, min(f.reach * 0.62, 0.15))
        let base = cut ? f.base : f.bottom + 0.004
        let cylinder = SCNCylinder(radius: CGFloat(radius), height: CGFloat(height))
        cylinder.radialSegmentCount = 96
        cylinder.materials = [stone()]
        let node = SCNNode(geometry: cylinder)
        node.simdPosition = SIMD3(0, -height / 2, 0)
        stand.addChildNode(node)
        if cut {
            // solid neck inside the cut, for scans that never saw the back
            let core = SCNCone(topRadius: 0.036, bottomRadius: CGFloat(BustCut.foot - 0.006), height: 0.075)
            core.radialSegmentCount = 72
            core.materials = [surface(nil)]
            let c = SCNNode(geometry: core)
            c.simdPosition = SIMD3(0, 0.0375, 0)
            stand.addChildNode(c)
        }
        stand.simdOrientation = simd_quatf(from: [0, 1, 0], to: f.up)
        stand.simdPosition = f.axis + f.up * base
        model.scene.rootNode.addChildNode(stand)
        guard let g = model.clay else { return }
        g.materials = [surface(cut ? f : nil)]
        let inside = SCNNode(geometry: g.copy() as? SCNGeometry)
        inside.name = "inside"
        model.node.childNodes.forEach { if $0.name == "inside" { $0.removeFromParentNode() } }
        inside.geometry?.materials = [cut ? cutFace(f) : interior(f)]
        model.node.addChildNode(inside)
    }

    enum BustCut {
        static let foot: Float = 0.072, slope: Float = 1.05, from: Float = 0.085
    }

    private static let light = """
        float3 N = normalize(float3(_surface.normal));
        float3 V = normalize(float3(_surface.view));
        float key = saturate(dot(N, normalize(float3(-0.52, 0.62, 0.60))));
        float sky = 0.5 + 0.5 * N.y;
        float rim = pow(1.0 - saturate(dot(N, V)), 3.0) * saturate(N.x * 0.7 + 0.3);
        float lit = 0.20 + 0.60 * key + 0.17 * sky + 0.10 * rim;
        """
    private static func material(_ body: String, cull: SCNCullMode, _ values: [String: Any] = [:]) -> SCNMaterial {
        let m = SCNMaterial()
        m.lightingModel = .constant
        m.diffuse.contents = CGColor(gray: 1, alpha: 1)
        m.cullMode = cull
        let arguments = values.keys.sorted().map { "\(values[$0] is NSNumber ? "float" : "float3") \($0);" }.joined(separator: "\n")
        m.shaderModifiers = [.fragment: "#pragma arguments\n\(arguments)\n#pragma body\n\(body)"]
        for (k, v) in values { m.setValue(v, forKey: k) }
        return m
    }
    private static func vector(_ v: SIMD3<Float>) -> NSValue { NSValue(scnVector3: SCNVector3(v)) }

    /// Outside of the model.
    static func surface(_ f: BustFrame?) -> SCNMaterial {
        // no custom values without a cut: the face rig copies this material
        return material((f == nil ? "" : cutTest) + light + """
            float3 clay = float3(\(clay.x), \(clay.y), \(clay.z));
            float3 thin = float3(0.60, 0.72, 0.84);          // seen only a few times (as in the live view)
            float3 tone = mix(thin, clay, \(f == nil ? "smoothstep(0.0, 0.45, float(_surface.diffuse.r))" : "1.0"));
            float3 c = tone * mix(float3(0.86, 0.93, 1.0), float3(1.0), saturate(lit * 1.25)) * lit * 1.12;
            _output.color = float4(pow(max(c, 0.0), float3(1.45)), 1.0);
            """, cull: .back, f.map(cutValues) ?? [:])
    }
    private static func cutValues(_ f: BustFrame) -> [String: Any] {
        ["axisPoint": vector(f.axis), "upward": vector(f.up), "baseHeight": NSNumber(value: f.base),
         "foot": NSNumber(value: BustCut.foot), "slope": NSNumber(value: BustCut.slope), "cutFrom": NSNumber(value: BustCut.from)]
    }
    private static let cutTest = """
        float3 W = (scn_frame.inverseViewTransform * float4(_surface.position, 1.0)).xyz;
        float H = dot(W, upward) - baseHeight;
        float3 Q = W - axisPoint; Q -= upward * dot(Q, upward);
        if (H < 0.0 || length(Q) > (H < cutFrom ? foot + slope * H : 0.17)) discard_fragment();

        """
    /// Inside of a surface that was cut: drawn as if the bust were solid.
    private static func cutFace(_ f: BustFrame) -> SCNMaterial {
        var values = cutValues(f)
        values["clay"] = vector(clay)
        return material(cutTest + """
            _output.color = float4(pow(clay * 0.62, float3(1.45)), 1.0);
            """, cull: .front, values)
    }
    /// Inside seen through an opening: what still has to be scanned.
    static func interior(_ f: BustFrame) -> SCNMaterial {
        material("""
            float3 W = (scn_frame.inverseViewTransform * float4(_surface.position, 1.0)).xyz;
            float body = smoothstep(0.225, 0.235, crownHeight - dot(W, upward));   // clothes don't count
            float2 S = _surface.position.xy / -_surface.position.z;
            float band = fract((S.x + S.y) * 46.0);
            float edge = fwidth((S.x + S.y) * 46.0);
            float on = smoothstep(0.0, edge, band) * (1.0 - smoothstep(0.5, 0.5 + edge, band));
            _output.color = float4(mix(mix(float3(0.50, 0.075, 0.018), float3(0.72, 0.13, 0.03), on), float3(0.20, 0.23, 0.26), body), 1.0);
            """, cull: .front, ["upward": vector(f.up), "crownHeight": NSNumber(value: f.crown)])
    }
    private static func stone() -> SCNMaterial {
        material(light + "_output.color = float4(pow(float3(0.93, 0.945, 0.95) * lit * 1.1, float3(1.45)), 1.0);", cull: .back)
    }
}
