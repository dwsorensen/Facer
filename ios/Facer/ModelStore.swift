// Where a scan's 3D model lives (<scan>/model/, docs/FORMAT.md) and how it gets there:
// straight from the live fusion when a recording stops, re-meshed from the stored volume when
// the user edits it, or rebuilt from the saved frames.

import Foundation
import ImageIO
import SceneKit
import UniformTypeIdentifiers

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
    var settings: MeshSettings?       // nil: built before settings existed (= the defaults then)
    var live: Bool?                   // fused while recording (some frames may have been skipped)
}

/// App-wide settings shared by the capture, fusion and editor.
enum AppSettings {
    static let maxDepthKey = "maxDepthCM"
    static let meshKey = "meshSettings"

    /// "Exclude beyond", metres.
    static var maxDepth: Double {
        let cm = UserDefaults.standard.object(forKey: maxDepthKey) as? Double ?? 80
        return min(max(cm, 25), 100) / 100
    }

    /// The mesh settings new scans start with: whatever was last chosen in the editor.
    static var mesh: MeshSettings {
        get {
            guard let d = UserDefaults.standard.data(forKey: meshKey),
                  let s = try? JSONDecoder().decode(MeshSettings.self, from: d) else { return MeshSettings() }
            return s
        }
        set { UserDefaults.standard.set(try? JSONEncoder().encode(newValue), forKey: meshKey) }
    }
}

enum ModelStore {
    static func folder(_ scan: URL) -> URL { scan.appendingPathComponent("model") }
    static func stl(_ scan: URL) -> URL { folder(scan).appendingPathComponent("head.stl") }
    static func thumb(_ scan: URL) -> URL { folder(scan).appendingPathComponent("thumb.jpg") }
    static func volume(_ scan: URL) -> URL { folder(scan).appendingPathComponent("volume.bin") }
    static func exists(_ scan: URL) -> Bool { FileManager.default.fileExists(atPath: stl(scan).path) }

    static func loadInfo(_ scan: URL) -> ModelInfo? {
        guard let j = try? Data(contentsOf: folder(scan).appendingPathComponent("info.json")) else { return nil }
        return try? JSONDecoder().decode(ModelInfo.self, from: j)
    }

    static func load(_ scan: URL) -> (FusedMesh, ModelInfo)? {
        guard let info = loadInfo(scan), info.up.count == 3,
              let ply = try? Data(contentsOf: folder(scan).appendingPathComponent("head.ply")),
              let mesh = FusedMesh(ply: ply, cutHeight: info.cutHeight, up: SIMD3(info.up[0], info.up[1], info.up[2]))
        else { return nil }
        return (mesh, info)
    }

    static func save(_ mesh: FusedMesh, _ info: ModelInfo, scan: URL) throws {
        let dir = folder(scan)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try mesh.stlData().write(to: dir.appendingPathComponent("head.stl"), options: .atomic)
        try mesh.plyData().write(to: dir.appendingPathComponent("head.ply"), options: .atomic)
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(info).write(to: dir.appendingPathComponent("info.json"), options: .atomic)
        writeThumbnail(mesh, to: thumb(scan))
    }

    static func saveVolume(_ v: FusedVolume, scan: URL) throws {
        try FileManager.default.createDirectory(at: folder(scan), withIntermediateDirectories: true)
        try StoredVolume.encode(v).write(to: volume(scan), options: .atomic)
    }

    /// A front view with the viewer's lighting, 3:4.
    static func writeThumbnail(_ mesh: FusedMesh, to url: URL) {
        let scene = ModelScene(mesh: mesh)
        guard let img = scene.snapshot(width: 360, height: 480),
              let dst = CGImageDestinationCreateWithURL(url as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else { return }
        CGImageDestinationAddImage(dst, img, [kCGImageDestinationLossyCompressionQuality: 0.8] as CFDictionary)
        CGImageDestinationFinalize(dst)
    }

    /// Models made before thumbnails existed get one the first time they're listed.
    @discardableResult
    static func ensureThumbnail(_ scan: URL) -> Bool {
        let fm = FileManager.default
        guard exists(scan), !fm.fileExists(atPath: thumb(scan).path), let (mesh, _) = load(scan) else { return false }
        writeThumbnail(mesh, to: thumb(scan))
        return true
    }

    /// A copy named after the scan, for the share sheet.
    static func shareableSTL(_ scan: URL) -> URL? {
        let dest = FileManager.default.temporaryDirectory.appendingPathComponent("Facer-\(scan.lastPathComponent).stl")
        try? FileManager.default.removeItem(at: dest)
        return (try? FileManager.default.copyItem(at: stl(scan), to: dest)) != nil ? dest : nil
    }
}

/// Models being finished in the background (after a live scan stops), so the viewer can wait
/// for them instead of starting a rebuild.
final class PendingModels {
    static let shared = PendingModels()
    private let lock = NSLock()
    private var pending = Set<URL>()
    private var waiters: [URL: [CheckedContinuation<Void, Never>]] = [:]

    func begin(_ scan: URL) { lock.withLock { _ = pending.insert(scan.standardizedFileURL) } }

    func end(_ scan: URL) {
        let k = scan.standardizedFileURL
        let w = lock.withLock { () -> [CheckedContinuation<Void, Never>] in
            pending.remove(k)
            return waiters.removeValue(forKey: k) ?? []
        }
        w.forEach { $0.resume() }
    }

    func isPending(_ scan: URL) -> Bool { lock.withLock { pending.contains(scan.standardizedFileURL) } }

    func wait(_ scan: URL) async {
        let k = scan.standardizedFileURL
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            let now = lock.withLock { () -> Bool in
                guard pending.contains(k) else { return true }
                waiters[k, default: []].append(c)
                return false
            }
            if now { c.resume() }
        }
    }
}

enum ModelBuilder {
    struct Stats { var frames: Int; var lost: Int; var fitMM: Double; var seconds: Double; var live: Bool }

    static func stats(_ eng: FusionEngine, seconds: Double, live: Bool) -> Stats {
        let fits = eng.infos.dropFirst().filter(\.ok).map { $0.rmsMetres * 1e3 }.sorted()
        return Stats(frames: eng.infos.count, lost: eng.infos.filter { !$0.ok }.count,
                     fitMM: fits.isEmpty ? 0 : fits[fits.count / 2], seconds: seconds, live: live)
    }

    static func info(_ mesh: FusedMesh, _ s: Stats, _ settings: MeshSettings) -> ModelInfo {
        let pv = mesh.printFrameVertices()
        var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
        for p in pv { lo = simd_min(lo, p); hi = simd_max(hi, p) }
        return ModelInfo(triangles: mesh.faces.count, sizeMM: [Double(hi.x - lo.x), Double(hi.y - lo.y), Double(hi.z - lo.z)],
                         holeFilledPercent: Double(mesh.confidence.filter { $0 < 0.5 }.count) / Double(max(mesh.confidence.count, 1)) * 100,
                         seconds: s.seconds, frames: s.frames, lostFrames: s.lost, medianFitMM: s.fitMM,
                         up: [mesh.up.x, mesh.up.y, mesh.up.z], cutHeight: mesh.cutHeight, settings: settings, live: s.live)
    }

    /// Mesh a finished volume and save everything (volume too, for later edits).
    static func finish(_ vol: FusedVolume, stats: Stats, settings: MeshSettings, scan: URL) throws -> (FusedMesh, ModelInfo) {
        guard let mesh = vol.extractMesh(settings) else { throw FusionError.message("No surface found: was a head in view?") }
        let info = info(mesh, stats, settings)
        try ModelStore.saveVolume(vol, scan: scan)
        try ModelStore.save(mesh, info, scan: scan)
        return (mesh, info)
    }

    /// Re-mesh with new settings from the stored volume; frame statistics are kept.
    static func remesh(_ vol: FusedVolume, settings: MeshSettings, scan: URL, previous: ModelInfo) throws -> (FusedMesh, ModelInfo) {
        guard let mesh = vol.extractMesh(settings) else { throw FusionError.message("No surface with these settings.") }
        var i = info(mesh, Stats(frames: previous.frames, lost: previous.lostFrames, fitMM: previous.medianFitMM,
                                 seconds: previous.seconds, live: previous.live ?? false), settings)
        i.seconds = previous.seconds
        try ModelStore.save(mesh, i, scan: scan)
        return (mesh, i)
    }

    struct Cancelled: Error, CustomStringConvertible { var description: String { "Cancelled." } }

    /// Fuse every saved frame again (off the main thread). progress(done, total, lost, fit mm).
    static func rebuild(_ scan: URL, settings: MeshSettings, progress: @escaping (Int, Int, Int, Double) -> Void) throws -> (FusedMesh, ModelInfo, FusedVolume) {
        let t0 = Date()
        let s = try FusionSession(root: scan)
        var p = FusionParams()
        p.zMax = AppSettings.maxDepth
        let eng = try FusionEngine(intrinsics: s.intrinsics, remap: s.remap, params: p)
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
        let (m, info) = try finish(eng, stats: stats(eng, seconds: Date().timeIntervalSince(t0), live: false), settings: settings, scan: scan)
        return (m, info, eng)
    }
}
