// "3D model": fuses every frame of a saved scan on the phone's GPU (ios/Fusion, the Metal port
// of the Python pipeline), shows the closed mesh, and shares it as an STL ready for a slicer.
// The result is kept in the scan folder (model/), so it opens instantly next time.

import SceneKit
import SwiftUI

struct ModelInfo: Codable {
    var triangles: Int
    var sizeMM: [Double]              // x, y, z in the print frame (z up)
    var holeFilledPercent: Double
    var seconds: Double
    var frames: Int
    var lostFrames: Int
    var medianFitMM: Double           // median ICP residual over tracked frames
    var up: [Double]
    var cutHeight: Double
}

enum ModelStore {
    static func folder(_ scan: URL) -> URL { scan.appendingPathComponent("model") }
    static func stl(_ scan: URL) -> URL { folder(scan).appendingPathComponent("head.stl") }
    static func exists(_ scan: URL) -> Bool { FileManager.default.fileExists(atPath: stl(scan).path) }

    static func load(_ scan: URL) -> (FusedMesh, ModelInfo)? {
        let dir = folder(scan)
        guard let j = try? Data(contentsOf: dir.appendingPathComponent("info.json")),
              let info = try? JSONDecoder().decode(ModelInfo.self, from: j), info.up.count == 3,
              let ply = try? Data(contentsOf: dir.appendingPathComponent("head.ply")),
              let mesh = FusedMesh(ply: ply, cutHeight: info.cutHeight, up: SIMD3(info.up[0], info.up[1], info.up[2]))
        else { return nil }
        return (mesh, info)
    }

    static func save(_ mesh: FusedMesh, _ info: ModelInfo, scan: URL) throws {
        let dir = folder(scan)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try mesh.stlData().write(to: dir.appendingPathComponent("head.stl"))
        try mesh.plyData().write(to: dir.appendingPathComponent("head.ply"))
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(info).write(to: dir.appendingPathComponent("info.json"))
    }

    /// A copy named after the scan, for the share sheet.
    static func shareableSTL(_ scan: URL) -> URL? {
        let dest = FileManager.default.temporaryDirectory.appendingPathComponent("Facer-\(scan.lastPathComponent).stl")
        try? FileManager.default.removeItem(at: dest)
        return (try? FileManager.default.copyItem(at: stl(scan), to: dest)) != nil ? dest : nil
    }
}

@MainActor
final class FusionJob: ObservableObject {
    enum Phase: Equatable { case idle, loading, fusing, meshing, done, failed(String) }
    @Published var phase = Phase.idle
    @Published var done = 0
    @Published var total = 0
    @Published var lost = 0
    @Published var fitMM = 0.0
    @Published var mesh: FusedMesh?
    @Published var info: ModelInfo?
    @Published var shareURL: URL?
    private var task: Task<Void, Never>?

    var fraction: Double { total > 0 ? Double(done) / Double(total) : 0 }

    func open(_ scan: URL) {
        phase = .loading
        task = Task {
            if let (m, i) = await Task.detached(priority: .userInitiated, operation: { ModelStore.load(scan) }).value {
                mesh = m; info = i; phase = .done
                shareURL = await Task.detached { ModelStore.shareableSTL(scan) }.value
            } else {
                build(scan)
            }
        }
    }

    func build(_ scan: URL) {
        task?.cancel()
        mesh = nil; info = nil; shareURL = nil
        done = 0; lost = 0; fitMM = 0
        phase = .fusing
        task = Task { [weak self] in
            let result = await Task.detached(priority: .userInitiated) { () -> Result<(FusedMesh, ModelInfo), Error> in
                Result { try FusionJob.run(scan) { d, t, l, fit in
                    Task { @MainActor in
                        guard let self else { return }
                        self.done = d; self.total = t; self.lost = l; self.fitMM = fit
                        if d == t { self.phase = .meshing }
                    }
                } }
            }.value
            guard let self, !Task.isCancelled else { return }
            switch result {
            case .success(let (m, i)):
                self.mesh = m; self.info = i; self.phase = .done
                self.shareURL = await Task.detached { ModelStore.shareableSTL(scan) }.value
            case .failure(let e):
                self.phase = .failed("\(e)")
            }
        }
    }

    func cancel() { task?.cancel() }

    struct Cancelled: Error, CustomStringConvertible { var description: String { "Cancelled." } }

    /// Runs off the main thread.
    nonisolated static func run(_ scan: URL, progress: @escaping (Int, Int, Int, Double) -> Void) throws -> (FusedMesh, ModelInfo) {
        let t0 = Date()
        let s = try FusionSession(root: scan)
        let eng = try FusionEngine(intrinsics: s.intrinsics, remap: s.remap)
        let n = s.frames.count
        var lost = 0
        for i in 0..<n {
            if Task.isCancelled { throw Cancelled() }
            let d = try s.readDepth(i)
            if i == 0 {
                try eng.begin(depth: d, gravityCamera: s.gravityCamera(0))
            } else if !eng.add(depth: d).ok {
                lost += 1
            }
            if i % 3 == 0 || i == n - 1 { progress(i + 1, n, lost, (eng.infos.last?.rmsMetres ?? 0) * 1e3) }
        }
        guard let mesh = eng.extractMesh() else { throw FusionError.message("No surface found: was a head 15–80 cm away?") }
        let pv = mesh.printFrameVertices()
        var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
        for p in pv { lo = simd_min(lo, p); hi = simd_max(hi, p) }
        let fits = eng.infos.dropFirst().filter(\.ok).map { $0.rmsMetres * 1e3 }.sorted()
        let info = ModelInfo(triangles: mesh.faces.count, sizeMM: [Double(hi.x - lo.x), Double(hi.y - lo.y), Double(hi.z - lo.z)],
                             holeFilledPercent: Double(mesh.confidence.filter { $0 < 0.5 }.count) / Double(max(mesh.confidence.count, 1)) * 100,
                             seconds: Date().timeIntervalSince(t0), frames: n, lostFrames: lost,
                             medianFitMM: fits.isEmpty ? 0 : fits[fits.count / 2],
                             up: [mesh.up.x, mesh.up.y, mesh.up.z], cutHeight: mesh.cutHeight)
        try ModelStore.save(mesh, info, scan: scan)
        return (mesh, info)
    }
}

struct ModelItem: Identifiable {
    let id = UUID()
    let scan: URL
}

struct ModelView: View {
    let scan: URL
    @Environment(\.dismiss) private var dismiss
    @StateObject private var job = FusionJob()
    @State private var showCoverage = false

    var body: some View {
        NavigationStack {
            ZStack {
                Color.black.ignoresSafeArea()
                switch job.phase {
                case .done:
                    if let mesh = job.mesh {
                        ModelSceneView(mesh: mesh, coverage: showCoverage).ignoresSafeArea(edges: .bottom)
                    }
                case .failed(let msg):
                    VStack(spacing: 16) {
                        Image(systemName: "exclamationmark.triangle").font(.largeTitle).foregroundStyle(.orange)
                        Text(msg).multilineTextAlignment(.center).foregroundStyle(.secondary)
                        Button("Try again") { job.build(scan) }.buttonStyle(.bordered)
                    }
                    .padding()
                default:
                    progress
                }
            }
            .navigationTitle(ScanInfo.title(scan.lastPathComponent))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button(job.phase == .done ? "Done" : "Cancel") { job.cancel(); dismiss() }
                }
                if job.phase == .done {
                    ToolbarItem(placement: .principal) {
                        Picker("Look", selection: $showCoverage) {
                            Text("Clay").tag(false)
                            Text("Coverage").tag(true)
                        }
                        .pickerStyle(.segmented)
                        .frame(width: 180)
                    }
                    ToolbarItem(placement: .topBarTrailing) {
                        Menu {
                            if let url = job.shareURL {
                                ShareLink(item: url) { Label("Share STL for printing", systemImage: "square.and.arrow.up") }
                            }
                            Button { job.build(scan) } label: { Label("Rebuild", systemImage: "arrow.clockwise") }
                        } label: { Image(systemName: "ellipsis.circle") }
                    }
                }
            }
            .safeAreaInset(edge: .bottom) {
                if job.phase == .done, let info = job.info { caption(info) }
            }
        }
        .task { job.open(scan) }
    }

    private var progress: some View {
        VStack(spacing: 22) {
            ZStack {
                Circle().stroke(Color.white.opacity(0.15), lineWidth: 12)
                Circle()
                    .trim(from: 0, to: job.phase == .meshing ? 1 : job.fraction)
                    .stroke(Color.cyan, style: StrokeStyle(lineWidth: 12, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                    .animation(.linear(duration: 0.15), value: job.fraction)
                if job.phase == .meshing {
                    ProgressView().controlSize(.large)
                } else {
                    Text("\(Int(job.fraction * 100))%").font(.largeTitle.bold().monospacedDigit())
                }
            }
            .frame(width: 170, height: 170)
            Group {
                switch job.phase {
                case .loading: Text("Opening…")
                case .meshing: Text("Building the surface…")
                default: Text(job.total > 0 ? "Fusing frame \(job.done) of \(job.total)" : "Starting…")
                }
            }
            .font(.headline.monospacedDigit())
            if job.phase == .fusing, job.done > 1 {
                Text(String(format: "fit %.1f mm • %d lost", job.fitMM, job.lost))
                    .font(.subheadline.monospacedDigit())
                    .foregroundStyle(job.lost > 0 ? .orange : .secondary)
            }
        }
    }

    private func caption(_ i: ModelInfo) -> some View {
        VStack(spacing: 4) {
            Text(String(format: "%.0f × %.0f × %.0f mm • %@ triangles • %.0f%% filled in",
                        i.sizeMM[0], i.sizeMM[1], i.sizeMM[2], compact(i.triangles), i.holeFilledPercent))
            Text(String(format: "%d frames, %d lost • fit %.1f mm • built in %.0f s", i.frames, i.lostFrames, i.medianFitMM, i.seconds))
            if showCoverage {
                Text("Grey: seen by the camera. Orange: never seen, filled in.").foregroundStyle(.orange)
            }
        }
        .font(.footnote.monospacedDigit())
        .foregroundStyle(.secondary)
        .padding(8)
        .frame(maxWidth: .infinity)
        .background(.ultraThinMaterial)
    }

    private func compact(_ n: Int) -> String { n >= 1000 ? "\(n / 1000)k" : "\(n)" }
}

struct ModelSceneView: UIViewRepresentable {
    let mesh: FusedMesh
    let coverage: Bool

    final class Coordinator {
        var node: SCNNode?
        var clay: SCNGeometry?
        var tinted: SCNGeometry?
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView()
        view.backgroundColor = .black
        view.antialiasingMode = .multisampling4X
        view.allowsCameraControl = true
        let scene = SCNScene()

        let normals = mesh.vertexNormals()
        func source<T>(_ a: [T], _ semantic: SCNGeometrySource.Semantic, components: Int) -> SCNGeometrySource {
            let data = a.withUnsafeBufferPointer { Data(buffer: $0) }
            return SCNGeometrySource(data: data, semantic: semantic, vectorCount: a.count, usesFloatComponents: true,
                                     componentsPerVector: components, bytesPerComponent: 4, dataOffset: 0,
                                     dataStride: MemoryLayout<T>.stride)
        }
        var idx = [UInt32]()
        idx.reserveCapacity(mesh.faces.count * 3)
        for f in mesh.faces { idx += [f.x, f.y, f.z] }
        let element = SCNGeometryElement(data: idx.withUnsafeBufferPointer { Data(buffer: $0) }, primitiveType: .triangles,
                                         primitiveCount: mesh.faces.count, bytesPerIndex: 4)
        let pos = source(mesh.vertices, .vertex, components: 3)
        let nrm = source(normals, .normal, components: 3)
        // observed -> light grey, filled in -> orange (linear RGB: SceneKit doesn't gamma-decode vertex colours)
        let seen = SIMD4<Float>(0.55, 0.55, 0.55, 1), filled = SIMD4<Float>(0.9, 0.25, 0.02, 1)
        let tint = mesh.confidence.map { c -> SIMD4<Float> in
            let t = min(max((c - 0.25) / 0.5, 0), 1)
            return filled + (seen - filled) * t
        }
        func material() -> SCNMaterial {
            let m = SCNMaterial()
            m.lightingModel = .physicallyBased
            m.diffuse.contents = UIColor(white: 0.75, alpha: 1)
            m.roughness.contents = 0.6
            m.metalness.contents = 0.0
            return m
        }
        let clay = SCNGeometry(sources: [pos, nrm], elements: [element])
        clay.materials = [material()]
        let tinted = SCNGeometry(sources: [pos, nrm, source(tint, .color, components: 4)], elements: [element])
        let tm = material()
        tm.diffuse.contents = UIColor.white
        tinted.materials = [tm]
        context.coordinator.clay = clay
        context.coordinator.tinted = tinted

        let node = SCNNode(geometry: coverage ? tinted : clay)
        scene.rootNode.addChildNode(node)
        context.coordinator.node = node

        // World frame: y up (gravity), z = the first frame's viewing direction. Start in front of
        // the face, i.e. on the side the first frame was taken from, looking at the head.
        var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
        for p in mesh.vertices { lo = simd_min(lo, p); hi = simd_max(hi, p) }
        let up = SIMD3<Float>(mesh.up)
        var target = (lo + hi) / 2
        target += up * (simd_dot(hi - target, up) - 0.12)       // about eye level: 12 cm below the crown
        let cam = SCNNode()
        cam.camera = SCNCamera()
        cam.camera?.zNear = 0.01
        cam.camera?.zFar = 10
        cam.camera?.fieldOfView = 40
        let eye = target - SIMD3<Float>(0, 0, 0.75)
        cam.simdPosition = eye
        // explicit basis: SCNNode.look(at:) does nothing for an exact half turn, which this is
        let back = simd_normalize(eye - target)
        let right = simd_normalize(simd_cross(up, back))
        cam.simdOrientation = simd_quatf(simd_float3x3(columns: (right, simd_cross(back, right), back)))
        scene.rootNode.addChildNode(cam)

        let key = SCNNode()
        key.light = SCNLight()
        key.light?.type = .directional
        key.light?.intensity = 1000
        key.eulerAngles = SCNVector3(-0.4, 0.5, 0)
        cam.addChildNode(key)
        let fill = SCNNode()
        fill.light = SCNLight()
        fill.light?.type = .ambient
        fill.light?.intensity = 300
        scene.rootNode.addChildNode(fill)

        view.scene = scene
        view.pointOfView = cam
        view.defaultCameraController.interactionMode = .orbitTurntable
        view.defaultCameraController.worldUp = SCNVector3(up.x, up.y, up.z)
        view.defaultCameraController.target = SCNVector3(target.x, target.y, target.z)
        view.defaultCameraController.inertiaEnabled = true
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {
        let c = context.coordinator
        c.node?.geometry = coverage ? c.tinted : c.clay
    }
}
