// Where a scan's 3D model lives (<scan>/model/, docs/FORMAT.md) and how it gets there:
// straight from the live fusion when a recording stops, re-meshed from the stored volume when
// the user edits it, or rebuilt from the saved frames.

import Foundation
import os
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
    var detailVoxelMM: Double?        // grid of the detail pass (DetailPass); nil: the live 1.5 mm volume
}

/// App-wide settings shared by the capture, fusion and editor.
enum AppSettings {
    static let maxDepthKey = "maxDepthCM"
    static let meshKey = "meshSettings"
    static let detailKey = "detailVoxelMM"

    /// Grid of the detail pass after a scan, mm (0 = off: keep the live 1.5 mm model).
    static var detailVoxelMM: Double {
        let v = UserDefaults.standard.object(forKey: detailKey) as? Double ?? 0.75
        return v <= 0 || v >= 1.5 ? 0 : max(v, 0.5)
    }

    /// "Exclude beyond", metres.
    static var maxDepth: Double {
        let cm = UserDefaults.standard.object(forKey: maxDepthKey) as? Double ?? 80
        return min(max(cm, 25), 100) / 100
    }

    /// The mesh settings new scans start with: whatever was last chosen in the editor.
    static var mesh: MeshSettings {
        get {
            // knobs added since they were saved start at today's defaults, not off (so settings
            // saved before `preview` existed now start with the live view's surface)
            guard let d = UserDefaults.standard.data(forKey: meshKey),
                  let s = MeshSettings.upgrading(d, defaults: .livePreview) else { return .livePreview }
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
    /// Scans whose live model is saved and whose detail pass is still running.
    static let refining = PendingModels()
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
    static func finish(_ vol: FusedVolume, stats: Stats, settings: MeshSettings, scan: URL,
                       detailVoxelMM: Double? = nil) throws -> (FusedMesh, ModelInfo) {
        guard let mesh = vol.extractMesh(settings) else { throw FusionError.message("No surface found: was a head in view?") }
        var info = info(mesh, stats, settings)
        info.detailVoxelMM = detailVoxelMM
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
        i.detailVoxelMM = previous.detailVoxelMM
        try ModelStore.save(mesh, i, scan: scan)
        return (mesh, i)
    }

    struct Cancelled: Error, CustomStringConvertible { var description: String { "Cancelled." } }

    /// Memory the detail pass may use: about half of what the app could still allocate.
    static var memoryBudget: Int? {
        #if os(iOS)
        let a = os_proc_available_memory()
        return a > 0 ? Int(Double(a) * 0.5) : nil
        #else
        return nil
        #endif
    }

    /// The detail pass (DetailPass) on a finished coarse volume, then mesh and save. `frameIds`:
    /// the session frame of each of the engine's poses. Session frames the engine never saw
    /// (skipped while the GPU was behind) start from the nearest tracked one. Returns nil when
    /// the detail pass is off or the model mirrors the live view (settings.preview); throws if it
    /// fails (the coarse model then stands).
    static func refine(_ eng: FusionEngine, frameIds: [Int], scan: URL, settings: MeshSettings, stats: Stats,
                       cancelled: @escaping () -> Bool = { false },
                       progress: @escaping (Int, Int) -> Void = { _, _ in }) throws -> (FusedMesh, ModelInfo, FusedVolume)? {
        let mm = AppSettings.detailVoxelMM
        guard mm > 0, !settings.preview, eng.poses.count == frameIds.count, !frameIds.isEmpty else { return nil }
        // the session is complete once session.json is written (SessionWriter.finish)
        let meta = scan.appendingPathComponent("session.json")
        for _ in 0..<600 where !FileManager.default.fileExists(atPath: meta.path) {
            if cancelled() { throw Cancelled() }
            Thread.sleep(forTimeInterval: 0.2)
        }
        let s = try FusionSession(root: scan)
        guard let (poses, ok) = DetailPass.sessionPoses(count: s.frames.count, frameIds: frameIds, poses: eng.poses,
                                                        tracked: eng.infos.map(\.ok)) else { return nil }
        let t0 = Date()
        let (fine, st) = try DetailPass.run(session: s, coarse: eng, frames: Array(0..<s.frames.count), poses: poses, ok: ok,
                                            voxel: mm / 1000, depthBelowCrown: max(settings.neckCutCM / 100 + 0.04, 0.30),
                                            memoryBudget: memoryBudget, maxDepth: eng.params.zMax,
                                            cancelled: cancelled, progress: progress)
        NSLog("detail pass: %d x %d x %d at %.2f mm, fit %.2f mm, %d/%d frames, %.1f s", st.dims.x, st.dims.y, st.dims.z,
              st.voxel * 1000, st.medianFitMM, st.used, st.frames, st.seconds)
        var info2 = stats
        info2.fitMM = st.medianFitMM
        info2.seconds = stats.seconds + Date().timeIntervalSince(t0)
        info2.frames = s.frames.count
        info2.lost = st.frames - st.used
        let (m, info) = try finish(fine, stats: info2, settings: settings, scan: scan, detailVoxelMM: st.voxel * 1000)
        return (m, info, fine)
    }

    /// Fuse every saved frame again (off the main thread). progress(done, total, lost, fit mm).
    /// progress(done, total, lost, fit mm) while fusing; refining(done, total) during the detail pass.
    static func rebuild(_ scan: URL, settings: MeshSettings, progress: @escaping (Int, Int, Int, Double) -> Void,
                        refining: @escaping (Int, Int) -> Void = { _, _ in }) throws -> (FusedMesh, ModelInfo, FusedVolume) {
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
                try eng.begin(depth: d, gravityCamera: s.gravityCamera(0), gyro: s.gyro(0))
            } else if !eng.add(depth: d, gyro: s.gyro(i)).ok {
                lost += 1
            }
            if i % 3 == 0 || i == n - 1 { progress(i + 1, n, lost, (eng.infos.last?.rmsMetres ?? 0) * 1e3) }
        }
        let st = stats(eng, seconds: Date().timeIntervalSince(t0), live: false)
        do {
            if let r = try refine(eng, frameIds: Array(0..<n), scan: scan, settings: settings, stats: st,
                                  cancelled: { Task.isCancelled }, progress: refining) {
                return r
            }
        } catch is Cancelled {
            throw Cancelled()
        } catch is ModelCancelled {
            throw Cancelled()
        } catch {
            NSLog("detail pass failed, keeping the 1.5 mm model: %@", "\(error)")
        }
        let (m, info) = try finish(eng, stats: st, settings: settings, scan: scan)
        return (m, info, eng)
    }
}
