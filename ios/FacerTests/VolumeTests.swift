import Metal
import XCTest
import simd
@testable import Facer

/// A head-and-shoulders made of spheres and a cylinder, fully observed: what the live engine
/// would hand the mesher, without needing frames.
final class FakeVolume: FusedVolume {
    let device: MTLDevice
    let tsdf: MTLBuffer
    let weight: MTLBuffer
    let dims: SIMD3<Int32>
    let origin = SIMD3<Double>(-0.24, -0.45, -0.24)
    let voxel = 0.004
    let trunc = 0.012
    let up = SIMD3<Double>(0, 1, 0)

    /// frontOnly: as seen by a camera far away on -z with nothing beyond z = 0.1 m observed.
    /// Each column is empty up to the first surface, observed within `trunc` behind it, and never
    /// seen after that (the scan that put the head in a box).
    init(frontOnly: Bool = false) throws {
        device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let n = SIMD3<Int32>(120, 125, 120)
        dims = n
        let nv = Int(n.x * n.y * n.z)
        tsdf = device.makeBuffer(length: nv * 4, options: .storageModeShared)!
        weight = device.makeBuffer(length: nv * 4, options: .storageModeShared)!
        let T = tsdf.contents().bindMemory(to: Float.self, capacity: nv)
        let W = weight.contents().bindMemory(to: Float.self, capacity: nv)
        for i in 0..<Int(n.x) { for j in 0..<Int(n.y) { for k in 0..<Int(n.z) {
            let p = origin + (SIMD3<Double>(Double(i), Double(j), Double(k)) + 0.5) * voxel
            let head = simd_length(p - SIMD3(0, -0.10, 0)) - 0.09                       // crown at y = -0.01
            let neck = max(simd_length(SIMD2(p.x, p.z)) - 0.05, p.y + 0.10)              // below the head
            let shoulders = simd_length((p - SIMD3(0, -0.36, 0)) / SIMD3(2.2, 1, 1)) * 1 - 0.09
            let d = min(head, neck, shoulders)
            let idx = (i * Int(n.y) + j) * Int(n.z) + k
            T[idx] = Float(max(-1, min(1, d / trunc)))
            W[idx] = 10
        } } }
        guard frontOnly else { return }
        for i in 0..<Int(n.x) { for j in 0..<Int(n.y) {
            var behind = false
            for k in 0..<Int(n.z) {
                let idx = (i * Int(n.y) + j) * Int(n.z) + k
                let z = origin.z + (Double(k) + 0.5) * voxel
                if T[idx] <= -1 { behind = true }
                if behind || z > 0.1 { W[idx] = 0; T[idx] = 1 }
            }
        } }
    }
}

final class VolumeTests: XCTestCase {
    func testNeckCutSetsHeightAndStoredVolumeMeshesTheSame() throws {
        let v = try FakeVolume()
        for cut in [20.0, 38.0] {
            var s = MeshSettings()
            s.neckCutCM = cut
            let m = try XCTUnwrap(v.extractMesh(s))
            let ys = m.vertices.map(\.y)
            let height = Double(ys.max()! - ys.min()!) * 100
            XCTAssertEqual(height, cut, accuracy: 1.0, "model height should be the neck cut (cm)")
        }
        let s = MeshSettings()
        let live = try XCTUnwrap(v.extractMesh(s))
        let back = try StoredVolume(data: StoredVolume.encode(v), device: v.device)
        let stored = try XCTUnwrap(back.extractMesh(s))
        XCTAssertEqual(Double(stored.faces.count), Double(live.faces.count), accuracy: Double(live.faces.count) * 0.01)
    }

    func testUnseenSpaceOutsideTheHeadStaysEmpty() throws {
        // Before the enclosure test every never-seen voxel was solid: this gave a 480 mm box.
        let v = try FakeVolume(frontOnly: true)
        let m = try XCTUnwrap(v.extractMesh(MeshSettings()))
        var lo = SIMD3<Float>(repeating: .infinity), hi = -lo
        for p in m.vertices { lo = simd_min(lo, p); hi = simd_max(hi, p) }
        let size = (hi - lo) * 1000
        XCTAssertLessThan(size.x, 420, "wider than the shoulders (mm): \(size)")
        XCTAssertLessThan(size.z, 300, "deeper than the body (mm): \(size)")
    }

    func testFieldNormalsPointOutwardAndSurviveThePLY() throws {
        let v = try FakeVolume()
        let m = try XCTUnwrap(v.extractMesh(MeshSettings()))
        let n = try XCTUnwrap(m.normals)
        // on the head sphere (centre (0, -0.10, 0)) the normal is the radial direction
        var worst: Float = 1
        for (p, q) in zip(m.vertices, n) where p.y > -0.06 {
            worst = min(worst, simd_dot(q, simd_normalize(p - SIMD3(0, -0.10, 0))))
        }
        XCTAssertGreaterThan(worst, 0.95, "normal vs radius: min cosine")
        let back = try XCTUnwrap(FusedMesh(ply: m.plyData(), cutHeight: m.cutHeight, up: m.up))
        XCTAssertEqual(back.normals?.count, n.count)
        XCTAssertEqual(back.normals?[100], n[100])
        XCTAssertEqual(back.vertices[100], m.vertices[100])
    }

    func testLiveViewMeshIsTheRawObservedSurface() throws {
        // front-only scan: the live-view mesh is the seen front of the head, open behind, with no
        // back of the truncation band and nothing filled in
        let v = try FakeVolume(frontOnly: true)
        let m = try XCTUnwrap(v.extractMesh(.livePreview))
        let zs = m.vertices.map(\.z)
        XCTAssertLessThan(zs.max()!, 0.1 - 0.02, "nothing beyond the observed depth (m)")
        // on the head sphere's seen side the vertices sit on the true surface
        var worst: Float = 0
        for p in m.vertices where p.y > -0.06 { worst = max(worst, abs(simd_length(p - SIMD3(0, -0.10, 0)) - 0.09)) }
        XCTAssertLessThan(worst * 1000, 1.0, "distance from the true head surface, mm")
        // open: some edges belong to one triangle only
        var count: [UInt64: Int] = [:]
        for f in m.faces {
            for (a, b) in [(f.x, f.y), (f.y, f.z), (f.z, f.x)] { count[UInt64(min(a, b)) << 32 | UInt64(max(a, b)), default: 0] += 1 }
        }
        XCTAssertGreaterThan(count.values.filter { $0 == 1 }.count, 0)
        // fully observed: a closed surface wherever the volume saw it (the head and shoulders)
        let full = try XCTUnwrap(try FakeVolume().extractMesh(.livePreview))
        XCTAssertNotNil(full.normals)
        XCTAssertGreaterThan(full.faces.count, 1000)
    }

    func testLiveModelReplacementPreservesDetailAndRawData() throws {
        let fm = FileManager.default
        let scan = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: scan, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: scan) }
        let raw = scan.appendingPathComponent("session.json")
        try Data("original".utf8).write(to: raw)
        let v = try FakeVolume(frontOnly: true)
        let stats = ModelBuilder.Stats(frames: 80, lost: 0, fitMM: 1, seconds: 3, live: false)
        let (mesh, info) = try ModelBuilder.finish(v, stats: stats, settings: .livePreview, scan: scan)
        XCTAssertEqual(info.holeFilledPercent, 0)
        XCTAssertEqual(mesh.confidence[0], 0.9, accuracy: 0.001)
        var invalid = info
        invalid.seconds = .nan
        XCTAssertThrowsError(try ModelStore.publish(mesh, invalid, volume: v, scan: scan))
        XCTAssertEqual(ModelStore.loadInfo(scan)?.frames, 80)
        var replacement = info
        replacement.frames = 90
        try ModelStore.publish(mesh, replacement, volume: v, scan: scan)
        let (saved, updated) = try XCTUnwrap(ModelStore.load(scan))
        XCTAssertEqual(updated.frames, 90)
        XCTAssertTrue(saved.isPreview)
        XCTAssertEqual(saved.vertices, mesh.vertices)
        XCTAssertEqual(saved.normals, mesh.normals)
        XCTAssertEqual(saved.confidence, mesh.confidence)
        XCTAssertEqual(saved.faces, mesh.faces)
        XCTAssertTrue(fm.fileExists(atPath: ModelStore.thumb(scan).path))
        XCTAssertEqual(try Data(contentsOf: raw), Data("original".utf8))
    }

    func testStatueEditDoesNotChangeCaptureOrRegenerationMode() {
        let defaults = UserDefaults.standard
        let old = defaults.data(forKey: AppSettings.meshKey)
        defer { defaults.set(old, forKey: AppSettings.meshKey) }
        AppSettings.mesh = MeshSettings().with(.natural)
        XCTAssertTrue(AppSettings.mesh.preview)
    }

    func testNewScansStartWithTheLiveViewSurface() throws {
        XCTAssertTrue(MeshSettings.livePreview.preview)
        XCTAssertFalse(MeshSettings().preview)
        // settings saved before `preview` existed: as the default for new scans they mirror the
        // live view; a stored model's own settings decode as built (statue finish)
        let saved = try JSONEncoder().encode(MeshSettings())
        var obj = try XCTUnwrap(JSONSerialization.jsonObject(with: saved) as? [String: Any])
        obj["preview"] = nil
        let old = try JSONSerialization.data(withJSONObject: obj)
        XCTAssertEqual(MeshSettings.upgrading(old, defaults: .livePreview)?.preview, true)
        XCTAssertEqual(try JSONDecoder().decode(MeshSettings.self, from: old).preview, false)
        // picking a preset turns the finish back on
        XCTAssertFalse(MeshSettings.livePreview.with(.natural).preview)
        XCTAssertNil(MeshSettings.livePreview.preset)
    }

    func testPresetsAreDistinctAndRecognised() {
        let base = MeshSettings()
        XCTAssertEqual(base.preset, .smooth)     // new scans: sculpted
        XCTAssertEqual(base.thinMM, 2.25)
        XCTAssertEqual(base.drapeMM, 4)
        let all = MeshSettings.Preset.allCases.map { base.with($0) }
        for i in 0..<all.count { for j in (i + 1)..<all.count { XCTAssertNotEqual(all[i], all[j]) } }
        // each step smooths at least as much as the one before
        for (a, b) in zip(all, all.dropFirst()) {
            XCTAssertLessThanOrEqual(a.radiusMM, b.radiusMM)
            XCTAssertLessThanOrEqual(a.polish, b.polish)
            XCTAssertLessThan(a.sculpt, b.sculpt)
            XCTAssertLessThan(a.fillSmooth, b.fillSmooth)
            XCTAssertLessThan(a.drapeMM, b.drapeMM)
        }
        for p in MeshSettings.Preset.allCases { XCTAssertEqual(base.with(p).preset, p) }
        var custom = base
        custom.polish = 7
        XCTAssertNil(custom.preset)
        // settings saved before sculpt/thin/drape existed load as they were built: all off
        let old = Data(#"{"neckCutCM":28,"radiusMM":2.25,"strength":0,"polish":0,"fillSmooth":10}"#.utf8)
        let dec = try? JSONDecoder().decode(MeshSettings.self, from: old)
        XCTAssertEqual(dec?.sculpt, 0)
        XCTAssertEqual(dec?.thinMM, 0)
        XCTAssertEqual(dec?.drapeMM, 0)
        XCTAssertEqual(dec?.preset, .crisp)
        // ...but as the settings new scans start with, the knobs they never had take today's
        // defaults, and the ones they had are kept
        let up = MeshSettings.upgrading(old)
        XCTAssertEqual(up?.sculpt, MeshSettings().sculpt)
        XCTAssertEqual(up?.thinMM, MeshSettings().thinMM)
        XCTAssertEqual(up?.drapeMM, MeshSettings().drapeMM)
        XCTAssertEqual(up?.fillSmooth, 10)
        var off = MeshSettings()
        off.sculpt = 0
        XCTAssertEqual(MeshSettings.upgrading(try JSONEncoder().encode(off))?.sculpt, 0)   // chosen off stays off
    }

    func testSmoothingReducesRoughness() throws {
        // a bumpy sphere: polish and strength should flatten the bumps
        let v = try FakeVolume()
        let T = v.tsdf.contents().bindMemory(to: Float.self, capacity: 120 * 125 * 120)
        for i in Swift.stride(from: 0, to: 120 * 125 * 120, by: 7) { T[i] = max(-1, min(1, T[i] + 0.3)) }
        func roughness(_ m: FusedMesh) -> Double {
            // mean distance of vertices from their neighbours' mean, mm
            var sum = SIMD3<Float>.zero
            var acc = 0.0
            let adj = MeshOps.Adjacency((vertices: m.vertices, faces: m.faces))
            for i in 0..<m.vertices.count where adj.start[i + 1] > adj.start[i] {
                sum = .zero
                for q in adj.start[i]..<adj.start[i + 1] { sum += m.vertices[Int(adj.nbr[q])] }
                acc += Double(simd_length(sum / Float(adj.start[i + 1] - adj.start[i]) - m.vertices[i]))
            }
            return acc / Double(m.vertices.count) * 1000
        }
        let crisp = try XCTUnwrap(v.extractMesh(MeshSettings().with(.crisp)))
        let soft = try XCTUnwrap(v.extractMesh(MeshSettings().with(.soft)))
        XCTAssertLessThan(roughness(soft), roughness(crisp) * 0.8)
    }
}

final class ThemeTests: XCTestCase {
    func testEveryStyleRendersAndExclusionBlanksTheBackground() throws {
        let w = 64, h = 64
        var d = DepthColormap.sampleDepth(w: w, h: h)
        d[0] = 0.9                                   // a far pixel, beyond 0.8
        for s in DepthStyle.allCases {
            let img = try XCTUnwrap(DepthColormap.image(d, w: w, h: h, style: s, maxDepth: 0.8))
            XCTAssertEqual(img.width, w)
            let px = try XCTUnwrap(img.dataProvider?.data as Data?)
            let corner = px.withUnsafeBytes { $0.load(as: UInt32.self) }
            XCTAssertEqual(corner, s.palette.background, "\(s): beyond the exclusion distance is background")
            let centre = px.withUnsafeBytes { $0.load(fromByteOffset: ((h / 2) * w + w / 2) * 4, as: UInt32.self) }
            XCTAssertNotEqual(centre, s.palette.background, "\(s): the face is drawn")
            XCTAssertEqual(s.isContour, s.palette.minor != nil)
        }
    }
}
