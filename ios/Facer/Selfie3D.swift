// "3D selfie": one TrueDepth frame turned into a coloured surface you can spin with a finger.
// It is also a quick on-device check of the depth data and the intrinsics: if fx or fy were
// wrong the face would look stretched or flattened when seen from the side.

import AVFoundation
import SceneKit
import ImageIO
import SwiftUI
import simd
#if os(iOS)
import UIKit
#else
struct DepthDisplay {
    var angle: Int
    var mirrored: Bool
}
#endif

/// One depth frame plus its colour and intrinsics, copied out of the capture buffers.
struct DepthSnapshot {
    var width: Int
    var height: Int
    var depth: [Float]          // metres along the optical axis, 0 = no data, row-major
    var bgra: [UInt8]?          // same grid as depth, 4 bytes per pixel
    var fx, fy, cx, cy: Float
    var intrinsicsAreGuessed: Bool
    var display: DepthDisplay

    #if os(iOS)
    static func make(depth: AVDepthData, color: CVPixelBuffer?, display: DepthDisplay) -> DepthSnapshot? {
        let map = depth.depthDataMap
        CVPixelBufferLockBaseAddress(map, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
        let w = CVPixelBufferGetWidth(map), h = CVPixelBufferGetHeight(map)
        let stride = CVPixelBufferGetBytesPerRow(map) / MemoryLayout<Float32>.size
        guard let base = CVPixelBufferGetBaseAddress(map)?.assumingMemoryBound(to: Float32.self) else { return nil }
        var d = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                let v = base[y * stride + x]
                d[y * w + x] = v.isFinite && v > 0 ? v : 0
            }
        }

        var fx = Float(w) * 0.85, fy = Float(w) * 0.85, cx = Float(w) / 2, cy = Float(h) / 2, guessed = true
        if let cal = depth.cameraCalibrationData {
            let K = cal.intrinsicMatrix
            let ref = cal.intrinsicMatrixReferenceDimensions
            let sx = Float(w) / Float(ref.width), sy = Float(h) / Float(ref.height)
            fx = K.columns.0.x * sx; fy = K.columns.1.y * sy
            cx = K.columns.2.x * sx; cy = K.columns.2.y * sy
            guessed = false
        }

        var bgra: [UInt8]?
        if let c = color, CVPixelBufferGetPixelFormatType(c) == kCVPixelFormatType_32BGRA {
            CVPixelBufferLockBaseAddress(c, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(c, .readOnly) }
            let cw = CVPixelBufferGetWidth(c), ch = CVPixelBufferGetHeight(c)
            let cstride = CVPixelBufferGetBytesPerRow(c)
            if let cbase = CVPixelBufferGetBaseAddress(c)?.assumingMemoryBound(to: UInt8.self) {
                var out = [UInt8](repeating: 0, count: w * h * 4)
                for y in 0..<h {
                    let sy = y * ch / h
                    for x in 0..<w {
                        let sx = x * cw / w
                        let src = cbase + sy * cstride + sx * 4
                        let o = (y * w + x) * 4
                        out[o] = src[0]; out[o + 1] = src[1]; out[o + 2] = src[2]; out[o + 3] = 255
                    }
                }
                bgra = out
            }
        }
        return DepthSnapshot(width: w, height: h, depth: d, bgra: bgra, fx: fx, fy: fy, cx: cx, cy: cy,
                             intrinsicsAreGuessed: guessed, display: display)
    }
    #endif
}

extension DepthSnapshot {
    /// Frame `index` (default: the middle one) of a saved scan session folder.
    static func load(session url: URL, frame index: Int? = nil) -> DepthSnapshot? {
        guard let data = try? Data(contentsOf: url.appendingPathComponent("session.json")),
              let meta = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let frames = meta["frames"] as? [[String: Any]], !frames.isEmpty,
              let intr = meta["intrinsics"] as? [String: Any],
              let depthInfo = meta["depth"] as? [String: Any] else { return nil }
        func num(_ d: [String: Any], _ k: String) -> Double? { (d[k] as? NSNumber)?.doubleValue }
        guard let w = (depthInfo["width"] as? NSNumber)?.intValue, let h = (depthInfo["height"] as? NSNumber)?.intValue,
              (2...4096).contains(w), (2...4096).contains(h),
              let fx = num(intr, "fx"), let fy = num(intr, "fy"), fx > 0, fy > 0, let cx = num(intr, "cx"), let cy = num(intr, "cy")
        else { return nil }
        let scale = Float(num(depthInfo, "scale_m") ?? 1e-4)
        let fr = frames[min(max(index ?? frames.count / 2, 0), frames.count - 1)]
        guard let depthName = fr["depth"] as? String,
              let raw = try? Data(contentsOf: url.appendingPathComponent(depthName)), raw.count >= w * h * 2 else { return nil }
        var depth = [Float](repeating: 0, count: w * h)
        raw.withUnsafeBytes { buf in
            let u = buf.bindMemory(to: UInt16.self)
            for i in 0..<(w * h) { depth[i] = Float(UInt16(littleEndian: u[i])) * scale }
        }
        var bgra: [UInt8]?
        if let colorName = fr["color"] as? String,
           let source = CGImageSourceCreateWithURL(url.appendingPathComponent(colorName) as CFURL, nil),
           let img = CGImageSourceCreateImageAtIndex(source, 0, nil) {
            var out = [UInt8](repeating: 0, count: w * h * 4)
            let ok: Bool = out.withUnsafeMutableBytes { buf in
                guard let ctx = CGContext(data: buf.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                          space: CGColorSpaceCreateDeviceRGB(),
                                          bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
                else { return false }
                ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
                return true
            }
            if ok { bgra = out }
        }
        let hint = meta["orientation_hint"] as? [String: Any]
        let angle = (hint?["preview_rotation_deg"] as? NSNumber)?.intValue ?? 90
        return DepthSnapshot(width: w, height: h, depth: depth, bgra: bgra, fx: Float(fx), fy: Float(fy),
                             cx: Float(cx), cy: Float(cy), intrinsicsAreGuessed: false,
                             display: DepthDisplay(angle: angle, mirrored: false))
    }
}

/// Triangulated surface from a depth grid, in SceneKit coordinates (metres, x right, y up,
/// looking down -z), already turned so the head is upright on screen.
struct SelfieMesh {
    var positions: [SIMD3<Float>] = []
    var normals: [SIMD3<Float>] = []
    var colors: [SIMD3<Float>] = []
    var indices: [UInt32] = []
    var center = SIMD3<Float>(0, 0, -0.35)

    init(_ s: DepthSnapshot, minDepth: Float = 0.15, maxDepth: Float = 0.8) {
        let w = s.width, h = s.height
        // Keep only the nearest object: from the closest decent cluster to 25 cm behind it.
        var valid = s.depth.filter { $0 >= minDepth && $0 <= maxDepth }
        guard valid.count > 500 else { return }
        valid.sort()
        let zNear = valid[valid.count / 50]   // 2nd percentile, robust to specks
        let zFar = min(maxDepth, zNear + 0.25)

        // Upright on screen: the preview rotates the raw image clockwise by display.angle.
        // In SceneKit (y up) a clockwise turn on screen is a rotation about +z by -angle.
        let a = -Float(s.display.angle) * .pi / 180
        let ca = cos(a), sa = sin(a)
        func toScene(_ p: SIMD3<Float>) -> SIMD3<Float> {
            // camera frame (x right, y down, z forward) -> SceneKit (x right, y up, z backward)
            let q = SIMD3<Float>(p.x, -p.y, -p.z)
            return SIMD3<Float>(ca * q.x - sa * q.y, sa * q.x + ca * q.y, q.z)
        }

        var index = [Int32](repeating: -1, count: w * h)
        var sum = SIMD3<Float>(repeating: 0)
        for y in 0..<h {
            for x in 0..<w {
                let z = s.depth[y * w + x]
                guard z >= zNear * 0.98, z <= zFar else { continue }
                let p = SIMD3<Float>((Float(x) - s.cx) / s.fx * z, (Float(y) - s.cy) / s.fy * z, z)
                index[y * w + x] = Int32(positions.count)
                let sp = toScene(p)
                positions.append(sp)
                sum += sp
                if let c = s.bgra {
                    let o = (y * w + x) * 4
                    colors.append(SIMD3<Float>(Float(c[o + 2]), Float(c[o + 1]), Float(c[o])) / 255)
                } else {
                    colors.append(SIMD3<Float>(repeating: 0.8))
                }
            }
        }
        guard !positions.isEmpty else { return }
        center = sum / Float(positions.count)

        // Two triangles per grid square, skipped across depth jumps (silhouettes).
        normals = [SIMD3<Float>](repeating: .zero, count: positions.count)
        func ok(_ i: Int32, _ j: Int32, _ k: Int32) -> Bool {
            guard i >= 0, j >= 0, k >= 0 else { return false }
            let zi = positions[Int(i)].z, zj = positions[Int(j)].z, zk = positions[Int(k)].z
            let lim = 0.02 * max(-zi, 0.2)   // ~8 mm at 40 cm
            return abs(zi - zj) < lim && abs(zi - zk) < lim && abs(zj - zk) < lim
        }
        func add(_ i: Int32, _ j: Int32, _ k: Int32) {
            let pi = positions[Int(i)], pj = positions[Int(j)], pk = positions[Int(k)]
            var n = simd_cross(pj - pi, pk - pi)
            // face the viewer (camera at the origin): flip winding if the normal points away
            if simd_dot(n, -pi) < 0 {
                indices += [UInt32(i), UInt32(k), UInt32(j)]
                n = -n
            } else {
                indices += [UInt32(i), UInt32(j), UInt32(k)]
            }
            normals[Int(i)] += n; normals[Int(j)] += n; normals[Int(k)] += n
        }
        for y in 0..<(h - 1) {
            for x in 0..<(w - 1) {
                let a = index[y * w + x], b = index[y * w + x + 1]
                let c = index[(y + 1) * w + x], d = index[(y + 1) * w + x + 1]
                if ok(a, b, c) { add(a, b, c) }
                if ok(b, d, c) { add(b, d, c) }
            }
        }
        normals = normals.map { simd_length($0) > 0 ? simd_normalize($0) : SIMD3<Float>(0, 0, 1) }
    }

    var triangleCount: Int { indices.count / 3 }

    func geometry() -> SCNGeometry {
        let src = [SCNGeometrySource(vertices: positions.map { SCNVector3($0.x, $0.y, $0.z) }),
                   SCNGeometrySource(normals: normals.map { SCNVector3($0.x, $0.y, $0.z) }),
                   SelfieMesh.colorSource(colors)]
        let el = SCNGeometryElement(indices: indices, primitiveType: .triangles)
        return SCNGeometry(sources: src, elements: [el])
    }

    private static func colorSource(_ c: [SIMD3<Float>]) -> SCNGeometrySource {
        // RGBA floats: SceneKit's Metal renderer does not draw 3-component vertex colours reliably.
        // SceneKit treats vertex colours as linear; camera pixels are sRGB, so decode them first
        // (without this the colours look washed out).
        func lin(_ v: Float) -> Float { v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4) }
        let rgba = c.map { SIMD4<Float>(lin($0.x), lin($0.y), lin($0.z), 1) }
        let data = rgba.withUnsafeBufferPointer { Data(buffer: $0) }
        return SCNGeometrySource(data: data, semantic: .color, vectorCount: rgba.count, usesFloatComponents: true,
                                 componentsPerVector: 4, bytesPerComponent: 4, dataOffset: 0,
                                 dataStride: MemoryLayout<SIMD4<Float>>.stride)
    }

    /// Binary little-endian PLY with colours, in millimetres, for MeshLab / Blender / Preview.
    func plyData() -> Data {
        var d = Data()
        let header = """
        ply
        format binary_little_endian 1.0
        comment Facer 3D selfie, millimetres
        element vertex \(positions.count)
        property float x
        property float y
        property float z
        property uchar red
        property uchar green
        property uchar blue
        element face \(triangleCount)
        property list uchar int vertex_indices
        end_header

        """
        d.append(header.data(using: .ascii)!)
        d.reserveCapacity(d.count + positions.count * 15 + triangleCount * 13)
        func put<T>(_ v: T) { withUnsafeBytes(of: v) { d.append(contentsOf: $0) } }
        for (p, c) in zip(positions, colors) {
            let q = (p - center) * 1000
            put(q.x.bitPattern.littleEndian); put(q.y.bitPattern.littleEndian); put(q.z.bitPattern.littleEndian)
            put(UInt8(max(0, min(255, c.x * 255)))); put(UInt8(max(0, min(255, c.y * 255)))); put(UInt8(max(0, min(255, c.z * 255))))
        }
        for t in 0..<triangleCount {
            put(UInt8(3))
            for k in 0..<3 { put(Int32(indices[3 * t + k]).littleEndian) }
        }
        return d
    }
}

#if os(iOS)
// MARK: - viewer

struct SelfieView: View {
    let snapshot: DepthSnapshot
    var title = "3D selfie"
    @Environment(\.dismiss) private var dismiss
    @State private var mesh: SelfieMesh?
    @State private var showColor = true
    @State private var exportURL: URL?

    var body: some View {
        NavigationStack {
            ZStack {
                Color.black.ignoresSafeArea()
                if let mesh, mesh.triangleCount > 0 {
                    SelfieSceneView(mesh: mesh, showColor: showColor)
                        .ignoresSafeArea(edges: .bottom)
                } else if mesh != nil {
                    Text("No face in range (15–80 cm).\nTry again a bit closer.")
                        .multilineTextAlignment(.center)
                        .foregroundStyle(.secondary)
                } else {
                    ProgressView("Building mesh…")
                }
            }
            .navigationTitle(title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) { Button("Done") { dismiss() } }
                ToolbarItem(placement: .principal) {
                    Picker("Look", selection: $showColor) {
                        Text("Colour").tag(true)
                        Text("Shape").tag(false)
                    }
                    .pickerStyle(.segmented)
                    .frame(width: 180)
                }
                ToolbarItem(placement: .topBarTrailing) {
                    if let exportURL { ShareLink(item: exportURL) { Image(systemName: "square.and.arrow.up") } }
                }
            }
            .safeAreaInset(edge: .bottom) {
                if let mesh, mesh.triangleCount > 0 {
                    Text(caption(mesh))
                        .font(.footnote.monospacedDigit())
                        .foregroundStyle(.secondary)
                        .padding(8)
                        .frame(maxWidth: .infinity)
                        .background(.ultraThinMaterial)
                }
            }
        }
        .task {
            let snap = snapshot
            let m = await Task.detached(priority: .userInitiated) { SelfieMesh(snap) }.value
            mesh = m
            if m.triangleCount > 0 {
                let url = FileManager.default.temporaryDirectory
                    .appendingPathComponent("selfie-\(Int(Date().timeIntervalSince1970)).ply")
                let data = await Task.detached { m.plyData() }.value
                if (try? data.write(to: url)) != nil { exportURL = url }
            }
        }
    }

    private func caption(_ m: SelfieMesh) -> String {
        var s = String(format: "%d points, %d triangles, fx %.0f px", m.positions.count, m.triangleCount, snapshot.fx)
        if snapshot.intrinsicsAreGuessed { s += " (guessed: no calibration data)" }
        return s + "\nDrag to turn, pinch to zoom."
    }
}

struct SelfieSceneView: UIViewRepresentable {
    let mesh: SelfieMesh
    let showColor: Bool

    final class Coordinator {
        var node: SCNNode?
        var colorGeometry: SCNGeometry?
        var clayGeometry: SCNGeometry?
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView()
        view.backgroundColor = .black
        view.antialiasingMode = .multisampling4X
        view.allowsCameraControl = true
        let scene = SCNScene()

        // Two geometries sharing the same data: with vertex colours and unlit, or without
        // colours and lit like grey clay (which shows the shape, and any noise, much better).
        let colorGeo = mesh.geometry()
        let cm = SCNMaterial()
        cm.lightingModel = .constant
        cm.diffuse.contents = UIColor.white
        cm.isDoubleSided = true
        colorGeo.materials = [cm]
        let clayGeo = SCNGeometry(sources: colorGeo.sources.filter { $0.semantic != .color }, elements: colorGeo.elements)
        let km = SCNMaterial()
        km.lightingModel = .physicallyBased
        km.diffuse.contents = UIColor(white: 0.75, alpha: 1)
        km.roughness.contents = 0.55
        km.metalness.contents = 0.0
        km.isDoubleSided = true
        clayGeo.materials = [km]
        context.coordinator.colorGeometry = colorGeo
        context.coordinator.clayGeometry = clayGeo

        let node = SCNNode(geometry: showColor ? colorGeo : clayGeo)
        scene.rootNode.addChildNode(node)
        context.coordinator.node = node

        let cam = SCNNode()
        cam.camera = SCNCamera()
        cam.camera?.zNear = 0.01
        cam.camera?.zFar = 5
        cam.camera?.fieldOfView = 40
        // start further back than the phone was, looking at the middle of the face
        cam.position = SCNVector3(mesh.center.x, mesh.center.y, mesh.center.z + 0.6)
        cam.look(at: SCNVector3(mesh.center.x, mesh.center.y, mesh.center.z))
        scene.rootNode.addChildNode(cam)

        let key = SCNNode()
        key.light = SCNLight()
        key.light?.type = .directional
        key.light?.intensity = 900
        key.eulerAngles = SCNVector3(-0.5, 0.6, 0)
        cam.addChildNode(key)   // light follows the viewer, so the side you look at is lit
        let fill = SCNNode()
        fill.light = SCNLight()
        fill.light?.type = .ambient
        fill.light?.intensity = 250
        scene.rootNode.addChildNode(fill)

        view.scene = scene
        view.pointOfView = cam
        view.defaultCameraController.interactionMode = .orbitTurntable
        view.defaultCameraController.target = SCNVector3(mesh.center.x, mesh.center.y, mesh.center.z)
        view.defaultCameraController.inertiaEnabled = true
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {
        let c = context.coordinator
        c.node?.geometry = showColor ? c.colorGeometry : c.clayGeometry
    }
}
#endif
