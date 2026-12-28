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
    var trackingMode: String?         // survives compaction and model edits
    var medianFitMM: Double           // median ICP residual over tracked frames
    var up: [Double]
    var cutHeight: Double
    var settings: MeshSettings?       // nil: built before settings existed (= the defaults then)
    var live: Bool?                   // fused while recording (some frames may have been skipped)
    var detailVoxelMM: Double?        // grid of the detail pass (DetailPass); nil: the live 1.5 mm volume
}

/// App-wide settings shared by the capture, fusion and editor.
enum AppSettings {
    static let keepRawKey = "keepRawScan"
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

    /// Retain the user's finish controls, but applying a statue finish to one scan
    /// must never replace another scan's live surface.
    static var mesh: MeshSettings {
        get {
            // knobs added since they were saved start at today's defaults, not off (so settings
            // saved before `preview` existed now start with the live view's surface)
            guard let d = UserDefaults.standard.data(forKey: meshKey),
                  var s = MeshSettings.upgrading(d, defaults: .livePreview) else { return .livePreview }
            s.preview = true
            return s
        }
        set { UserDefaults.standard.set(try? JSONEncoder().encode(newValue), forKey: meshKey) }
    }
}

enum ModelStore {
    static func folder(_ scan: URL) -> URL { scan.appendingPathComponent("model") }
    static func isCompact(_ scan: URL) -> Bool { FileManager.default.fileExists(atPath: scan.appendingPathComponent("compact.json").path) }
    static func paintedThumb(_ scan: URL) -> URL { folder(scan).appendingPathComponent("painted.jpg") }
    static func thumb(_ scan: URL) -> URL { folder(scan).appendingPathComponent("thumb.jpg") }
    static func volume(_ scan: URL) -> URL { folder(scan).appendingPathComponent("volume.bin") }
    static func exists(_ scan: URL) -> Bool { FileManager.default.fileExists(atPath: folder(scan).appendingPathComponent("head.ply").path) }

    static func loadInfo(_ scan: URL) -> ModelInfo? {
        guard let j = try? Data(contentsOf: folder(scan).appendingPathComponent("info.json")) else { return nil }
        return try? JSONDecoder().decode(ModelInfo.self, from: j)
    }

    static func load(_ scan: URL) -> (FusedMesh, ModelInfo)? {
        guard let info = loadInfo(scan), info.up.count == 3, info.sizeMM.count == 3,
              let ply = try? Data(contentsOf: folder(scan).appendingPathComponent("head.ply")),
              var mesh = FusedMesh(ply: ply, cutHeight: info.cutHeight, up: SIMD3(info.up[0], info.up[1], info.up[2])),
              mesh.faces.allSatisfy({ $0.max() < mesh.vertices.count }),
              mesh.vertices.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite && simd_abs($0).max() < 100 })
        else { return nil }
        mesh.isPreview = info.settings?.preview == true
        return (mesh, info)
    }

    static func save(_ mesh: FusedMesh, _ info: ModelInfo, scan: URL) throws {
        let dir = folder(scan)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try mesh.plyData().write(to: dir.appendingPathComponent("head.ply"), options: .atomic)
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(info).write(to: dir.appendingPathComponent("info.json"), options: .atomic)
        try? FileManager.default.removeItem(at: dir.appendingPathComponent("head.stl"))
        try? FileManager.default.removeItem(at: paintedThumb(scan))
        writeThumbnail(mesh, to: thumb(scan))
    }

    /// Keep the old model intact until all replacement files are ready on the same volume.
    static func publish(_ mesh: FusedMesh, _ info: ModelInfo, volume: FusedVolume, scan: URL, cameras: [PhotoCamera] = []) throws {
        let fm = FileManager.default
        let staging = try fm.url(for: .itemReplacementDirectory, in: .userDomainMask,
                                 appropriateFor: scan, create: true)
        defer { try? fm.removeItem(at: staging) }
        try saveVolume(volume, scan: staging)
        try save(mesh, info, scan: staging)
        if !cameras.isEmpty { try PhotoCamera.save(cameras, in: folder(staging)) }
        if Task.isCancelled { throw ModelBuilder.Cancelled() }
        if fm.fileExists(atPath: folder(scan).path) {
            _ = try fm.replaceItemAt(folder(scan), withItemAt: folder(staging))
        } else {
            try fm.moveItem(at: folder(staging), to: folder(scan))
        }
    }

    static func saveVolume(_ v: FusedVolume, scan: URL) throws {
        try FileManager.default.createDirectory(at: folder(scan), withIntermediateDirectories: true)
        try StoredVolume.encode(v).write(to: volume(scan), options: .atomic)
    }

    /// A front view with the viewer's lighting, 3:4.
    static func writeThumbnail(_ mesh: FusedMesh, to url: URL, colors: PhotoPaint.Surface? = nil) {
        let scene = ModelScene(mesh: mesh)
        scene.showPhoto(colors)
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

    /// Materialize STL only for the lifetime of the share sheet.
    static func shareableSTL(_ scan: URL) throws -> URL {
        guard let (mesh, _) = load(scan) else { throw CocoaError(.fileReadCorruptFile) }
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let dest = dir.appendingPathComponent("Facer-\(scan.lastPathComponent).stl")
        do { try mesh.stlData().write(to: dest, options: .atomic) }
        catch { try? fm.removeItem(at: dir); throw error }
        return dest
    }
}

/// Models being finished in the background (after a live scan stops), so the viewer can wait
/// for them instead of starting a rebuild.
final class PendingModels {
    static let shared = PendingModels()
    private let lock = NSLock()
    private var pending = Set<String>()
    private var messages = [String: String]()
    private var warnings = [String: String]()
    func update(_ scan: URL, _ message: String) { lock.withLock { messages[scan.standardizedFileURL.path] = message } }
    func message(_ scan: URL) -> String? { lock.withLock { messages[scan.standardizedFileURL.path] } }
    func warn(_ scan: URL, _ text: String) { lock.withLock { warnings[scan.standardizedFileURL.path] = text } }
    func takeWarning(_ scan: URL) -> String? { lock.withLock { warnings.removeValue(forKey: scan.standardizedFileURL.path) } }
    private var fractions = [String: Double]()

    func refining(_ scan: URL, done: Int, total: Int) {
        lock.withLock { fractions[scan.standardizedFileURL.path] = Double(done) / Double(max(1,total)) }
    }

    func fraction(_ scan: URL) -> Double? {
        lock.withLock { fractions[scan.standardizedFileURL.path] }
    }
    private var waiters: [String: [CheckedContinuation<Void, Never>]] = [:]

    @discardableResult
    func begin(_ scan: URL) -> Bool { lock.withLock { pending.insert(scan.standardizedFileURL.path).inserted } }

    func end(_ scan: URL) {
        let k = scan.standardizedFileURL.path
        let w = lock.withLock { () -> [CheckedContinuation<Void, Never>] in
            pending.remove(k)
            fractions[k] = nil
            messages[k] = nil
            return waiters.removeValue(forKey: k) ?? []
        }
        w.forEach { $0.resume() }
    }

    func isPending(_ scan: URL) -> Bool { lock.withLock { pending.contains(scan.standardizedFileURL.path) } }

    func wait(_ scan: URL) async {
        let k = scan.standardizedFileURL.path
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
    struct Stats { var frames: Int; var lost: Int; var fitMM: Double; var seconds: Double; var live: Bool; var trackingMode: String? }

    static func stats(_ eng: FusionEngine, seconds: Double, live: Bool) -> Stats {
        let fits = eng.infos.dropFirst().filter(\.ok).map { $0.rmsMetres * 1e3 }.sorted()
        return Stats(frames: eng.infos.count, lost: eng.infos.filter { !$0.ok }.count,
                     fitMM: fits.isEmpty ? 0 : fits[fits.count / 2], seconds: seconds, live: live, trackingMode: eng.params.trackingMode.rawValue)
    }

    static func info(_ mesh: FusedMesh, _ s: Stats, _ settings: MeshSettings) -> ModelInfo {
        let pv = mesh.printFrameVertices()
        var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
        for p in pv { lo = simd_min(lo, p); hi = simd_max(hi, p) }
        return ModelInfo(triangles: mesh.faces.count, sizeMM: [Double(hi.x - lo.x), Double(hi.y - lo.y), Double(hi.z - lo.z)],
                         holeFilledPercent: settings.preview ? 0 : Double(mesh.confidence.filter { $0 < 0.5 }.count) / Double(max(mesh.confidence.count, 1)) * 100,
                         seconds: s.seconds, frames: s.frames, lostFrames: s.lost, trackingMode: s.trackingMode, medianFitMM: s.fitMM,
                         up: [mesh.up.x, mesh.up.y, mesh.up.z], cutHeight: mesh.cutHeight, settings: settings, live: s.live)
    }

    /// Mesh a finished volume and save everything (volume too, for later edits).
    static func finish(_ vol: FusedVolume, stats: Stats, settings: MeshSettings, scan: URL,
                       detailVoxelMM: Double? = nil, cameras: [PhotoCamera] = []) throws -> (FusedMesh, ModelInfo) {
        guard let mesh = vol.extractMesh(settings) else { throw FusionError.message("No surface found: was a head in view?") }
        var info = info(mesh, stats, settings)
        info.detailVoxelMM = detailVoxelMM
        try ModelStore.publish(mesh, info, volume: vol, scan: scan, cameras: cameras)
        return (mesh, info)
    }

    /// Re-mesh with new settings from the stored volume; frame statistics are kept.
    static func remesh(_ vol: FusedVolume, settings: MeshSettings, scan: URL, previous: ModelInfo) throws -> (FusedMesh, ModelInfo) {
        guard let mesh = vol.extractMesh(settings) else { throw FusionError.message("No surface with these settings.") }
        var i = info(mesh, Stats(frames: previous.frames, lost: previous.lostFrames, fitMM: previous.medianFitMM,
                                 seconds: previous.seconds, live: previous.live ?? false), settings)
        i.trackingMode = previous.trackingMode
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
        return a > 0 ? Int(Double(a) * 0.5) : 512 << 20
        #else
        return nil
        #endif
    }

    /// The detail pass (DetailPass) on a finished coarse volume, then mesh and save. `frameIds`:
    /// the session frame of each pose. HD scans refine the open surface automatically.
    /// Explicit adjusted rebuilds use the user-selected grid instead.
    static func refine(_ eng: FusionEngine, frameIds: [Int], scan: URL, settings: MeshSettings, stats: Stats,
                       targetMM: Double? = nil, cancelled: @escaping () -> Bool = { false },
                       progress: @escaping (Int, Int) -> Void = { _, _ in }) throws -> (FusedMesh, ModelInfo, FusedVolume)? {
        let mm = settings.preview ? (targetMM ?? 0) : AppSettings.detailVoxelMM
        guard mm >= 0.375, mm < 1.5, eng.poses.count == frameIds.count, !frameIds.isEmpty else { return nil }
        // the session is complete once session.json is written (SessionWriter.finish)
        let meta = scan.appendingPathComponent("session.json")
        for _ in 0..<600 where !FileManager.default.fileExists(atPath: meta.path) {
            if cancelled() { throw Cancelled() }
            Thread.sleep(forTimeInterval: 0.2)
        }
        let s = try FusionSession(root: scan)
        guard let (poses, ok) = DetailPass.sessionPoses(count: s.frames.count, frameIds: frameIds, poses: eng.poses,
                                                        tracked: eng.infos.map(\.ok), interpolate: eng.params.trackingMode == .gpt) else { return nil }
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
        let (m, info) = try finish(fine, stats: info2, settings: settings, scan: scan, detailVoxelMM: st.voxel * 1000,
                                  cameras: PhotoCamera.valid(Array(s.frames.indices), st.poses, st.fused))
        return (m, info, fine)
    }

    /// Fuse every saved frame again (off the main thread). progress(done, total, lost, fit mm).
    /// progress(done, total, lost, fit mm) while fusing; refining(done, total) during the detail pass.
    static func rebuild(_ scan: URL, settings: MeshSettings, progress: @escaping (Int, Int, Int, Double) -> Void,
                        refining: @escaping (Int, Int) -> Void = { _, _ in }) throws -> (FusedMesh, ModelInfo, FusedVolume) {
        let t0 = Date()
        let s = try FusionSession(root: scan)
        var p = FusionParams()
        p.trackingMode = s.trackingMode
        p.zMax = s.maxDepth ?? AppSettings.maxDepth
        let eng = try FusionEngine(intrinsics: s.intrinsics, remap: s.remap, params: p)
        let n = s.frames.count
        var lost = 0, first = 0
        for i in 0..<n {
            if Task.isCancelled { throw Cancelled() }
            let d = try s.readDepth(i)
            if eng.poses.isEmpty {
                do {
                    try eng.begin(depth: d, gravityCamera: s.gravityCamera(i), gyro: s.gyro(i), time: s.frames[i].t)
                    first = i
                } catch FusionError.emptyFirstFrame {
                    continue
                }
            } else if !eng.add(depth: d, gyro: s.gyro(i), time: s.frames[i].t).ok {
                lost += 1
            }
            if i % 3 == 0 || i == n - 1 { progress(i + 1, n, lost, (eng.infos.last?.rmsMetres ?? 0) * 1e3) }
        }
        guard eng.poses.count > 1 else { throw FusionError.message("Not enough depth frames in range.") }
        if Task.isCancelled { throw Cancelled() }
        let st = stats(eng, seconds: Date().timeIntervalSince(t0), live: false)
        do {
            if let r = try refine(eng, frameIds: Array(first..<n), scan: scan, settings: settings, stats: st,
                                  targetMM: s.targetGridMM, cancelled: { Task.isCancelled }, progress: refining) {
                return r
            }
        } catch is Cancelled {
            throw Cancelled()
        } catch is ModelCancelled {
            throw Cancelled()
        } catch {
            NSLog("detail pass failed, keeping the 1.5 mm model: %@", "\(error)")
        }
        let (m, info) = try finish(eng, stats: st, settings: settings, scan: scan,
                                   cameras: PhotoCamera.tracked(eng, Array(first..<n)))
        return (m, info, eng)
    }
}
