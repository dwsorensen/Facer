// The 3D model's SceneKit scene, shared by the app's viewer, its thumbnails and facerfuse's
// offscreen check renders (so what is verified on the Mac is what the phone shows).
//
// Lighting, aimed at reading the shape from any side:
//  * image-based light from a procedural "studio" (bright dome overhead, soft boxes all round
//    the horizon, dark floor), so there is no unlit side however the model is turned;
//  * a soft key light riding with the camera (upper left), with soft shadows for the nose,
//    ears and chin;
//  * screen-space ambient occlusion, which darkens creases (eyes, nostrils, ear folds).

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
    private var clay: SCNGeometry?
    private var tinted: SCNGeometry?

    var coverage = false { didSet { node.geometry = coverage ? tinted : clay } }

    init(mesh: FusedMesh) {
        scene.lightingEnvironment.contents = ModelScene.studio
        scene.lightingEnvironment.intensity = 1.6
        scene.background.contents = ModelScene.backdrop
        scene.rootNode.addChildNode(node)

        let cam = SCNCamera()
        cam.zNear = 0.01
        cam.zFar = 10
        cam.fieldOfView = 35
        cam.wantsHDR = true
        cam.wantsExposureAdaptation = false
        cam.exposureOffset = -0.2
        cam.whitePoint = 1.6
        cam.minimumExposure = -2
        cam.maximumExposure = 2
        cam.screenSpaceAmbientOcclusionIntensity = 1.4
        cam.screenSpaceAmbientOcclusionRadius = 0.025      // metres
        cam.screenSpaceAmbientOcclusionNormalThreshold = 0.3
        cam.screenSpaceAmbientOcclusionDepthThreshold = 0.05
        cam.screenSpaceAmbientOcclusionBias = 0.002
        cameraNode.camera = cam
        scene.rootNode.addChildNode(cameraNode)

        // soft key from the upper left of the view, moving with the camera
        let key = SCNNode()
        let kl = SCNLight()
        kl.type = .directional
        kl.intensity = 900
        kl.color = CGColor(red: 1, green: 0.97, blue: 0.92, alpha: 1)
        kl.castsShadow = true
        kl.shadowMode = .deferred
        kl.shadowMapSize = CGSize(width: 2048, height: 2048)
        kl.shadowSampleCount = 16
        kl.shadowRadius = 6
        kl.shadowColor = CGColor(gray: 0, alpha: 0.45)
        kl.automaticallyAdjustsShadowProjection = true
        key.light = kl
        key.simdOrientation = simd_quatf(angle: 0.55, axis: SIMD3(0, 1, 0)) * simd_quatf(angle: -0.6, axis: SIMD3(1, 0, 0))
        cameraNode.addChildNode(key)

        // cool rim from behind-right, also with the camera, to separate the silhouette from the backdrop
        let rim = SCNNode()
        let rl = SCNLight()
        rl.type = .directional
        rl.intensity = 350
        rl.color = CGColor(red: 0.85, green: 0.92, blue: 1, alpha: 1)
        rim.light = rl
        rim.simdOrientation = simd_quatf(angle: .pi * 0.8, axis: SIMD3(0, 1, 0)) * simd_quatf(angle: -0.3, axis: SIMD3(1, 0, 0))
        cameraNode.addChildNode(rim)

        update(mesh: mesh, resetCamera: true)
    }

    /// Swap in a new mesh (after an edit). The camera stays where the user left it.
    func update(mesh: FusedMesh, resetCamera: Bool = false) {
        let (c, t) = ModelScene.geometries(mesh)
        clay = c
        tinted = t
        node.geometry = coverage ? t : c
        guard resetCamera else { return }
        var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
        for p in mesh.vertices { lo = simd_min(lo, p); hi = simd_max(hi, p) }
        up = SIMD3<Float>(simd_normalize(mesh.up))
        let c0 = (lo + hi) / 2
        radius = simd_length(hi - lo) / 2
        // look at about eye level: 12 cm below the crown, or the middle for a short model
        target = c0 + up * max(simd_dot(hi - c0, up) - 0.12, 0)
        setView(azimuth: 0, elevation: 5)
    }

    /// Camera on a sphere round the target. azimuth 0 = the side the scan started from (the
    /// face), positive to the subject's left as seen from the front; degrees.
    func setView(azimuth: Float, elevation: Float, distance: Float? = nil) {
        // world: y up (gravity), frame 0 looked along +z, so the face points to -z
        let fwd0 = simd_normalize(SIMD3<Float>(0, 0, -1) - up * simd_dot(SIMD3<Float>(0, 0, -1), up))
        let side = simd_normalize(simd_cross(up, fwd0))
        let a = azimuth * .pi / 180, e = elevation * .pi / 180
        let dir = cos(e) * (cos(a) * fwd0 + sin(a) * side) + sin(e) * up
        let d = distance ?? max(0.75, radius * 3.2)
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
        let clay = SCNGeometry(sources: [pos, nrm], elements: [element])
        clay.materials = [material(CGColor(red: 0.80, green: 0.77, blue: 0.73, alpha: 1))]
        let tinted = SCNGeometry(sources: [pos, nrm, source(tint, .color, components: 4)], elements: [element])
        tinted.materials = [material(CGColor(red: 1, green: 1, blue: 1, alpha: 1))]
        return (clay, tinted)
    }

    private static func material(_ c: CGColor) -> SCNMaterial {
        let m = SCNMaterial()
        m.lightingModel = .physicallyBased
        m.diffuse.contents = c
        m.roughness.contents = 0.62
        m.metalness.contents = 0.0
        return m
    }

    // MARK: procedural images

    /// Equirectangular studio: bright soft dome, four soft boxes round the horizon at 45 degrees
    /// up, a warm one more to the front, dark floor. Width 2:1, sRGB.
    static let studio: CGImage = {
        let w = 512, h = 256
        var px = [UInt8](repeating: 255, count: w * h * 4)
        func box(_ az: Double, _ el: Double, _ a: Double, _ e: Double, size: Double) -> Double {
            let v1 = SIMD3(cos(el) * cos(az), sin(el), cos(el) * sin(az))
            let v2 = SIMD3(cos(e) * cos(a), sin(e), cos(e) * sin(a))
            let ang = acos(max(-1, min(1, simd_dot(v1, v2))))
            return exp(-pow(ang / size, 2))
        }
        for y in 0..<h {
            let el = (0.5 - (Double(y) + 0.5) / Double(h)) * .pi            // +pi/2 top
            for x in 0..<w {
                let az = (Double(x) + 0.5) / Double(w) * 2 * .pi
                // dome: dark floor, mid horizon, bright top
                let t = (sin(el) + 1) / 2
                var r = 0.05 + 0.45 * pow(t, 1.6), g = r, b = r * 1.04
                if el < 0 { r = 0.05 + 0.08 * (1 + sin(el)); g = r * 0.97; b = r * 0.94 }
                for k in 0..<4 {
                    let s = box(az, el, Double(k) * .pi / 2 + .pi / 4, 0.75, size: 0.45) * 1.2
                    r += s; g += s; b += s
                }
                let warm = box(az, el, 1.5 * .pi, 0.5, size: 0.5) * 0.6
                r += warm; g += warm * 0.9; b += warm * 0.75
                let top = box(az, el, 0, .pi / 2, size: 0.6) * 0.8
                r += top; g += top; b += top
                let i = (y * w + x) * 4
                px[i] = UInt8(min(255, r * 255)); px[i + 1] = UInt8(min(255, g * 255)); px[i + 2] = UInt8(min(255, b * 255))
            }
        }
        return image(px, w, h)
    }()

    /// Backdrop: dark graphite, a little lighter in the middle (a soft vignette).
    static let backdrop: CGImage = {
        let w = 256, h = 256
        var px = [UInt8](repeating: 255, count: w * h * 4)
        for y in 0..<h {
            for x in 0..<w {
                let u = (Double(x) / Double(w) - 0.5) * 2, v = (Double(y) / Double(h) - 0.45) * 2
                let l = 0.055 + 0.07 * max(0, 1 - (u * u + v * v) / 1.6)
                let i = (y * w + x) * 4
                px[i] = UInt8(l * 255); px[i + 1] = UInt8(l * 255); px[i + 2] = UInt8(min(255, l * 1.08 * 255))
            }
        }
        return image(px, w, h)
    }()

    private static func image(_ px: [UInt8], _ w: Int, _ h: Int) -> CGImage {
        let data = Data(px) as CFData
        return CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                       space: CGColorSpace(name: CGColorSpace.sRGB)!,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: CGDataProvider(data: data)!, decode: nil, shouldInterpolate: true, intent: .defaultIntent)!
    }
}
