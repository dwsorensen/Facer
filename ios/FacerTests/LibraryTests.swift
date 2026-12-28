import simd
import UIKit
import XCTest
import ZIPFoundation
@testable import Facer

final class LibraryTests: XCTestCase {
    private let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)

    override func tearDownWithError() throws {
        if FileManager.default.fileExists(atPath: root.path) { try FileManager.default.removeItem(at: root) }
    }

    private func sample(_ name: String = "20261215-123000") throws -> ScanInfo {
        let url = root.appendingPathComponent(name)
        try FileManager.default.createDirectory(at: url.appendingPathComponent("depth"), withIntermediateDirectories: true)
        try Data(repeating: 42, count: 600_000).write(to: url.appendingPathComponent("depth/000000.u16"))
        try Data(#"{"frames":[{"t":0},{"t":1}]}"#.utf8).write(to: url.appendingPathComponent("session.json"))
        return ScanInfo.load(url)
    }

    func testArchiveRoundTripAndEditedModelProtection() throws {
        let s = try sample()
        let zip = root.appendingPathComponent("archive.zip")
        try ScanArchive.zip([s], to: zip) { _ in }
        let r = Receipt(name: s.name, file: "archive.zip", digest: try ScanArchive.hash(zip),
                        bytes: s.bytes, finished: true, seconds: 1, frames: 2)
        try ScanArchive.compare(zip, local: s.url)
        let dest = root.appendingPathComponent("restored").appendingPathComponent(s.name)
        try ScanArchive.restore(zip, receipt: r, destination: dest) { _ in }
        try ScanArchive.compare(zip, local: dest)
        XCTAssertEqual(ScanInfo.load(dest).frames, 2)
        XCTAssertThrowsError(try ScanArchive.restore(zip, receipt: r, destination: dest) { _ in })
        try Data(repeating: 43, count: 600_000).write(to: dest.appendingPathComponent("depth/000000.u16"))
        XCTAssertThrowsError(try ScanArchive.compare(zip, local: dest))
        try Data("truncated".utf8).write(to: zip)
        let other = root.appendingPathComponent("other")
        XCTAssertThrowsError(try ScanArchive.restore(zip, receipt: r, destination: other) { _ in })
        XCTAssertFalse(FileManager.default.fileExists(atPath: other.path))
    }

    func testBulkExportKeepsScanFoldersSeparate() throws {
        let scans = try [sample(), sample("20261215-130000")]
        let zip = root.appendingPathComponent("bulk.zip")
        try ScanArchive.zip(scans, to: zip) { _ in }
        let archive = try Archive(url: zip, accessMode: .read)
        XCTAssertEqual(archive.map(\.path).sorted(), scans.flatMap { [$0.name + "/depth/000000.u16", $0.name + "/session.json"] })
    }

    func testCoordinatedArchiveAndUnverifiedStorage() throws {
        let s = try sample()
        let zip = root.appendingPathComponent("coordinated.zip")
        try ScanArchive.coordinated(zip, writing: []) { dest in
            try ScanArchive.zip([s], to: dest) { _ in }
        }
        XCTAssertNotEqual(ScanArchive.status(zip), .verified)
        try ScanArchive.coordinated(zip) { file in try ScanArchive.compare(file, local: s.url) }
        try Data("new edit".utf8).write(to: s.url.appendingPathComponent("changed"))
        XCTAssertThrowsError(try ScanArchive.compare(zip, local: s.url))
    }

    func testArchiveRejectsSymlinks() throws {
        let s = try sample()
        try FileManager.default.createSymbolicLink(at: s.url.appendingPathComponent("link"), withDestinationURL: root)
        XCTAssertThrowsError(try ScanArchive.zip([s], to: root.appendingPathComponent("unsafe.zip")) { _ in })
    }

    func testStorageActionsAndWarnings() throws {
        var s = try sample()
        XCTAssertTrue(ScanAction.upload.accepts(s))
        XCTAssertTrue(ScanAction.removeLocal.lastCopy(s))
        let warning = ScanBatch(action: .removeLocal, scans: [s]).warning(stars: [s.name])
        XCTAssertTrue(warning.contains("last copy"))
        XCTAssertTrue(warning.contains("favorite"))
        for state in [CloudState.pending, .unavailable] {
            s.cloud = state
            XCTAssertFalse(ScanAction.removeLocal.accepts(s))
            XCTAssertFalse(ScanAction.removeCloud.accepts(s))
        }
        s.cloud = .verified
        XCTAssertTrue(ScanAction.removeLocal.accepts(s))
        XCTAssertFalse(ScanAction.removeLocal.lastCopy(s))
        let both = s
        s.local = false
        XCTAssertTrue(ScanAction.download.accepts(s))
        XCTAssertFalse(ScanAction.export.accepts(s))
        XCTAssertTrue(ScanAction.removeCloud.lastCopy(s))
        XCTAssertTrue(ScanSort.largest.before(both, s))
        XCTAssertEqual(s.localBytes, 0)
    }
}

extension LibraryTests {
    // One calibrated red image and a flat depth map facing a triangle.
    private func colorScan() throws -> URL {
        let scan = try sample().url
        let fm = FileManager.default
        try fm.createDirectory(at: scan.appendingPathComponent("color"), withIntermediateDirectories: true)
        try fm.createDirectory(at: ModelStore.folder(scan), withIntermediateDirectories: true)
        let meta = """
        {"format":"headscan-session","target_grid_mm":0.75,
         "intrinsics":{"width":32,"height":32,"fx":25,"fy":25,"cx":15.5,"cy":15.5},
         "frames":[{"t":1,"depth":"depth/000000.u16","color":"color/000000.jpg"}]}
        """
        try Data(meta.utf8).write(to: scan.appendingPathComponent("session.json"))
        try Array(repeating: UInt16(5000), count: 32*32).withUnsafeBytes {
            try Data($0).write(to: scan.appendingPathComponent("depth/000000.u16"))
        }
        let image = UIGraphicsImageRenderer(size: CGSize(width: 64, height: 64)).image { ctx in
            UIColor.red.setFill()
            ctx.fill(CGRect(x: 0, y: 0, width: 64, height: 64))
        }
        try XCTUnwrap(image.jpegData(compressionQuality: 1)).write(to: scan.appendingPathComponent("color/000000.jpg"))
        let mesh = FusedMesh(vertices: [[-0.02,-0.02,0.5],[0,0.02,0.5],[0.02,-0.02,0.5]],
                             faces: [[0,1,2]], confidence: [1,1,1], cutHeight: 0, up: [0,1,0])
        let stats = ModelBuilder.Stats(frames: 1, lost: 0, fitMM: 0, seconds: 1, live: true)
        let info = ModelBuilder.info(mesh, stats, .livePreview)
        try mesh.plyData().write(to: ModelStore.folder(scan).appendingPathComponent("head.ply"))
        try mesh.stlData().write(to: ModelStore.folder(scan).appendingPathComponent("head.stl"))
        try JSONEncoder().encode(info).write(to: ModelStore.folder(scan).appendingPathComponent("info.json"))
        try PhotoCamera.save(PhotoCamera.valid([0], [matrix_identity_double4x4], [true]), in: ModelStore.folder(scan))
        try ModelStore.saveVolume(FakeVolume(), scan: scan)
        return scan
    }

    func testCompactColorAndExport() throws {
        let scan = try colorScan()
        let raw = ScanInfo.load(scan)
        XCTAssertTrue(ScanAction.compact.accepts(raw))
        let source = try XCTUnwrap(ModelStore.load(scan)).0
        let paint = try PhotoPaint.surface(source, scan: scan) { _ in }
        XCTAssertNotNil(paint.texture)
        XCTAssertGreaterThan(paint.colors[0].x, 230)
        try CompactScan.convert(scan)
        let result = ScanInfo.load(scan)
        XCTAssertTrue(result.finished && result.hasModel && result.compact)
        XCTAssertEqual(result.frames, 1)
        XCTAssertFalse(ScanAction.compact.accepts(result))
        for path in ["depth", "color", "session.json", "model/head.stl", "model/photo-v1.bin", "model/cameras.json"] {
            XCTAssertFalse(FileManager.default.fileExists(atPath: scan.appendingPathComponent(path).path), path)
        }
        let mesh = try XCTUnwrap(ModelStore.load(scan)).0
        XCTAssertEqual(mesh.vertices, source.vertices)
        let saved = try PhotoPaint.surface(mesh, scan: scan) { _ in }
        XCTAssertEqual(saved.colors, paint.colors)
        XCTAssertEqual(saved.uv, paint.uv)
        XCTAssertEqual(saved.texture?.width, paint.texture?.width)
        let stl = try ModelStore.shareableSTL(scan)
        defer { try? FileManager.default.removeItem(at: stl.deletingLastPathComponent()) }
        XCTAssertEqual(try Data(contentsOf: stl), source.stlData())
        var edit = mesh
        edit.vertices[0].x += 0.0005
        let transferred = try PhotoPaint.surface(edit, scan: scan) { _ in }
        XCTAssertEqual(transferred.colors, saved.colors)
        XCTAssertEqual(transferred.uv, saved.uv)
        let volume = try StoredVolume(data: Data(contentsOf: ModelStore.volume(scan)))
        let previous = try XCTUnwrap(ModelStore.loadInfo(scan))
        let (remeshed, _) = try ModelBuilder.remesh(volume, settings: .livePreview, scan: scan, previous: previous)
        XCTAssertEqual(try PhotoPaint.surface(remeshed, scan: scan) { _ in }.colors.count, remeshed.vertices.count)
        XCTAssertTrue(ScanInfo.load(scan).compact)
        let zip = root.appendingPathComponent("compact.zip")
        try ScanArchive.zip([result], to: zip) { _ in }
        try ScanArchive.compare(zip, local: scan)
        XCTAssertThrowsError(try CompactScan.convert(scan))
    }

    func testKeepRawAndFailedConversion() throws {
        let scan = try colorScan()
        try CompactScan.finish(scan, keepRaw: true) { _ in }
        XCTAssertTrue(FileManager.default.fileExists(atPath: SavedSurface.file(scan).path))
        XCTAssertFalse(ScanInfo.load(scan).compact)
        try Data("broken".utf8).write(to: ModelStore.volume(scan))
        XCTAssertThrowsError(try CompactScan.convert(scan))
        XCTAssertFalse(PendingModels.shared.isPending(scan))
        for path in ["session.json", "depth/000000.u16", "color/000000.jpg", "model/head.ply"] {
            XCTAssertTrue(FileManager.default.fileExists(atPath: scan.appendingPathComponent(path).path))
        }
    }

    func testColorFailurePreservesDepth() throws {
        let scan = try colorScan()
        // A vertex cache alone must not cause us to drop a missing HD texture.
        let mesh = try XCTUnwrap(ModelStore.load(scan)).0
        _ = try PhotoPaint.paint(mesh, scan: scan) { _ in }
        try FileManager.default.removeItem(at: scan.appendingPathComponent("color/000000.jpg"))
        XCTAssertThrowsError(try CompactScan.convert(scan))
        XCTAssertFalse(ScanInfo.load(scan).compact)
        XCTAssertTrue(FileManager.default.fileExists(atPath: scan.appendingPathComponent("depth/000000.u16").path))
    }
}
