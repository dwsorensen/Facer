// The 3D model's SceneKit scene, shared by the app's viewer, its thumbnails and facerfuse's
// offscreen check renders (so what is verified on the Mac is what the phone shows).
import CoreGraphics
import Foundation
import SceneKit
import simd

final class ModelScene {
    let scene = SCNScene()
    let node = SCNNode()
    let cameraNode = SCNNode()
    private(set) var target = SIMD3<Float>(0, 0, 0)
    private(set) var up = SIMD3<Float>(0, 1, 0)
    private(set) var radius: Float = 0.15
    private(set) var clay: SCNGeometry?
    /// Runs after each new mesh: the app's own materials and stand (Bust.swift).
    var dress: ((ModelScene, FusedMesh) -> Void)?
    private var tinted: SCNGeometry?

    private var painted: SCNGeometry?
    var coverage = false { didSet { refresh() } }
    private var photoVisible = false
    private func refresh() { node.geometry = coverage ? tinted : (photoVisible ? painted : clay) }

    func showPhoto(_ surface: PhotoPaint.Surface?) {
        if painted == nil, let surface, let clay,
           let positions = clay.sources(for: .vertex).first, positions.vectorCount == surface.colors.count {
            let colors = surface.colors
            let linear: [Float] = (0...255).map {
                let c = Float($0)/255
                return c <= 0.04045 ? c/12.92 : pow((c+0.055)/1.055, 2.4)
            }
            let rgba = colors.map { SIMD4<Float>(linear[Int($0.x)],linear[Int($0.y)],linear[Int($0.z)],1) }
            let source = SCNGeometrySource(data: rgba.withUnsafeBytes { Data($0) }, semantic: .color,
                                           vectorCount: colors.count, usesFloatComponents: true,
                                           componentsPerVector: 4, bytesPerComponent: 4, dataOffset: 0, dataStride: 16)
            var sources = [positions,source] + clay.sources(for: .normal)
            let material = SCNMaterial()
            material.lightingModel = .constant
            material.diffuse.contents = CGColor(gray: 1, alpha: 1)
            if let photo = surface.texture, surface.uv.count == colors.count {
                sources.append(SCNGeometrySource(data: surface.uv.withUnsafeBytes { Data($0) }, semantic: .texcoord,
                                                 vectorCount: colors.count, usesFloatComponents: true,
                                                 componentsPerVector: 2, bytesPerComponent: 4, dataOffset: 0, dataStride: 8))
                // A separate two-texel ramp carries blend weights. Vertex alpha
                // would premultiply the multiview base and black out side views.
                let blend = colors.map { SIMD2<Float>(0.25 + 0.5*Float($0.w)/255, 0.5) }
                sources.append(SCNGeometrySource(data: blend.withUnsafeBytes { Data($0) }, semantic: .texcoord,
                                                 vectorCount: colors.count, usesFloatComponents: true,
                                                 componentsPerVector: 2, bytesPerComponent: 4, dataOffset: 0, dataStride: 8))
                let ramp = Data([UInt8(0),0,0,255,255,255,255,255])
                material.multiply.contents = CGImage(width: 2, height: 1, bitsPerComponent: 8, bitsPerPixel: 32,
                    bytesPerRow: 8, space: CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                    provider: CGDataProvider(data: ramp as CFData)!, decode: nil,
                    shouldInterpolate: true, intent: .defaultIntent)
                material.multiply.mappingChannel = 1
                material.multiply.minificationFilter = .linear
                material.multiply.magnificationFilter = .linear
                material.emission.contents = photo
                material.emission.mipFilter = .linear
                material.blendMode = .replace
                material.shaderModifiers = [.fragment: """
                    #pragma body
                    _output.color.rgb = mix(float3(_surface.diffuse.rgb), float3(_surface.emission.rgb), float(_surface.multiply.r));
                    _output.color.a = 1.0;
                    """]
            }
            let g = SCNGeometry(sources: sources, elements: clay.elements)
            g.materials = [material]
            painted = g
        }
        photoVisible = surface != nil && painted != nil
        refresh()
    }

    init(mesh: FusedMesh) {
        scene.background.contents = CGColor(gray: 0, alpha: 1)
        scene.rootNode.addChildNode(node)

        let cam = SCNCamera()
        cam.zNear = 0.01
        cam.zFar = 10
        cam.fieldOfView = 35
        cameraNode.camera = cam
        scene.rootNode.addChildNode(cameraNode)
        update(mesh: mesh, resetCamera: true)
    }

    /// Swap in a new mesh (after an edit). The camera stays where the user left it.
    func update(mesh: FusedMesh, resetCamera: Bool = false) {
        let (c, t) = ModelScene.geometries(mesh)
        painted = nil
        photoVisible = false
        clay = c
        tinted = t
        node.geometry = coverage ? t : c
        dress?(self, mesh)
        guard resetCamera else { return }
        var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
        // Sparse points at the edges of the capture volume should not frame the portrait.
        for (p, weight) in zip(mesh.vertices, mesh.confidence) where weight >= 0.5 {
            lo = simd_min(lo, p); hi = simd_max(hi, p)
        }
        if !lo.x.isFinite {
            for p in mesh.vertices { lo = simd_min(lo, p); hi = simd_max(hi, p) }
        }
        up = SIMD3<Float>(simd_normalize(mesh.up))
        let c0 = (lo + hi) / 2
        radius = simd_length(hi - lo) / 2
        // look at about eye level: 12 cm below the crown, or the middle for a short model
        target = c0 + up * max(simd_dot(hi - c0, up) - 0.12, 0)
        setView(azimuth: 0, elevation: 5)
    }

    /// Camera on a sphere round the target. azimuth 0 = the side the scan started from (the
    /// face), positive to the subject's left as seen from the front; degrees.
    func setView(azimuth: Float, elevation: Float, target: SIMD3<Float>? = nil, distance: Float? = nil) {
        let target = target ?? self.target
        // world: y up (gravity), frame 0 looked along +z, so the face points to -z
        let fwd0 = simd_normalize(SIMD3<Float>(0, 0, -1) - up * simd_dot(SIMD3<Float>(0, 0, -1), up))
        let side = simd_normalize(simd_cross(up, fwd0))
        let a = azimuth * .pi / 180, e = elevation * .pi / 180
        let dir = cos(e) * (cos(a) * fwd0 + sin(a) * side) + sin(e) * up
        let d = distance ?? min(0.76, max(0.58, radius * 2.3))
        let eye = target + dir * d
        cameraNode.simdPosition = eye
        // explicit basis: SCNNode.look(at:) does nothing for an exact half turn
        let back = simd_normalize(eye - target)
        var right = simd_cross(up, back)
        if simd_length(right) < 1e-4 { right = side }
        right = simd_normalize(right)
        cameraNode.simdOrientation = simd_quatf(simd_float3x3(columns: (right, simd_cross(back, right), back)))
    }

    /// Offscreen render with the same lights (thumbnails, facerfuse --views).
    func snapshot(width: Int, height: Int, device: MTLDevice? = nil) -> CGImage? {
        let r = SCNRenderer(device: device ?? MTLCreateSystemDefaultDevice(), options: nil)
        r.scene = scene
        r.pointOfView = cameraNode
        let img = r.snapshot(atTime: 0, with: CGSize(width: width, height: height), antialiasingMode: .multisampling4X)
        #if os(iOS)
        return img.cgImage
        #else
        return img.cgImage(forProposedRect: nil, context: nil, hints: nil)
        #endif
    }

    // MARK: geometry

    static func geometries(_ mesh: FusedMesh) -> (clay: SCNGeometry, tinted: SCNGeometry) {
        let normals = mesh.shadingNormals()
        func source<T>(_ a: [T], _ semantic: SCNGeometrySource.Semantic, components: Int) -> SCNGeometrySource {
            let data = a.withUnsafeBufferPointer { Data(buffer: $0) }
            return SCNGeometrySource(data: data, semantic: semantic, vectorCount: a.count, usesFloatComponents: true,
                                     componentsPerVector: components, bytesPerComponent: 4, dataOffset: 0,
                                     dataStride: MemoryLayout<T>.stride)
        }
        // SIMD3<UInt32> has a 16-byte stride: repack to 3 indices per triangle
        var packed = [UInt32]()
        packed.reserveCapacity(mesh.faces.count * 3)
        for f in mesh.faces { packed.append(f.x); packed.append(f.y); packed.append(f.z) }
        let element = SCNGeometryElement(data: packed.withUnsafeBufferPointer { Data(buffer: $0) }, primitiveType: .triangles,
                                         primitiveCount: mesh.faces.count, bytesPerIndex: 4)
        let pos = source(mesh.vertices, .vertex, components: 3)
        let nrm = source(normals, .normal, components: 3)
        // linear RGB (SceneKit doesn't gamma-decode vertex colours): seen -> clay, filled in -> amber
        let seen = SIMD4<Float>(0.55, 0.52, 0.48, 1), filled = SIMD4<Float>(0.85, 0.30, 0.04, 1)
        let tint = mesh.confidence.map { c -> SIMD4<Float> in
            let t = min(max((c - 0.25) / 0.5, 0), 1)
            return filled + (seen - filled) * t
        }
        var sources = [pos, nrm]
        if mesh.isPreview {
            let weights = mesh.confidence.map { SIMD4<Float>($0, $0, $0, 1) }
            sources.append(source(weights, .color, components: 4))
        }
        let clay = SCNGeometry(sources: sources, elements: [element])
        clay.materials = [material(coverage: false)]
        let tinted = SCNGeometry(sources: [pos, nrm, source(tint, .color, components: 4)], elements: [element])
        tinted.materials = [material(coverage: true)]
        return (clay, tinted)
    }

    private static func material(coverage: Bool) -> SCNMaterial {
        let m = SCNMaterial()
        m.lightingModel = .constant
        m.diffuse.contents = CGColor(gray: 1, alpha: 1)
        let shade = coverage ? """
            float3 liveColor = float3(_surface.diffuse.rgb) * (0.10 + 0.90 * lam);
            """ : FusionShaders.liveShading
        m.shaderModifiers = [.fragment: """
            #pragma body
            float lam = saturate(dot(normalize(float3(_surface.normal)), normalize(float3(_surface.view))));
            float seen = float(_surface.diffuse.r);
            \(shade)
            _output.color.rgb = liveColor;
            """]
        return m
    }
}
