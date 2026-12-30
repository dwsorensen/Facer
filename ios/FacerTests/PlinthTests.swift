import Metal
import simd
import XCTest
@testable import Facer

final class ReliefTests: XCTestCase {
    /// The GPU picture must be turned and mirrored exactly like DepthColormap.oriented, which
    /// OrientationTests ties to the camera.
    func testMappingAgreesWithOrientedImage() {
        let buffer = SIMD2<Float>(640, 480)
        for angle in [0, 90, 180, 270] {
            for mirrored in [false, true] {
                let turned = angle == 90 || angle == 270
                let screen = turned ? SIMD2<Float>(480, 640) : buffer      // same shape: no cropping
                let (ux, uy) = ReliefRenderer.mapping(DepthDisplay(angle: angle, mirrored: mirrored), buffer: buffer, screen: screen)
                for b in [SIMD2<Float>(0.2, 0.3), SIMD2(0.9, 0.4), SIMD2(0.5, 0.75)] {
                    var p: SIMD2<Float>
                    switch angle {
                    case 90: p = SIMD2(1 - b.y, b.x)
                    case 180: p = SIMD2(1 - b.x, 1 - b.y)
                    case 270: p = SIMD2(b.y, 1 - b.x)
                    default: p = b
                    }
                    if mirrored { p.x = 1 - p.x }
                    p = 0.5 + (p - 0.5) / ReliefRenderer.overscan
                    let q = SIMD4<Float>(p.x, p.y, 1, 0)
                    XCTAssertEqual(simd_dot(ux, q), b.x, accuracy: 1e-5, "\(angle) \(mirrored)")
                    XCTAssertEqual(simd_dot(uy, q), b.y, accuracy: 1e-5, "\(angle) \(mirrored)")
                }
            }
        }
    }

    private let width = 196, height = 426

    private func draw(_ r: ReliefRenderer, _ scene: ReliefScene) throws -> [UInt8]? {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: width, height: height, mipmapped: false)
        d.usage = [.renderTarget, .shaderRead]
        d.storageMode = .private
        let t = try XCTUnwrap(r.device.makeTexture(descriptor: d))
        let out = try XCTUnwrap(r.device.makeBuffer(length: width * height * 4, options: .storageModeShared))
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = t
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        let cb = try XCTUnwrap(r.queue.makeCommandBuffer())
        guard r.encode(cb, into: pass, scene: scene) else { return nil }
        let blit = try XCTUnwrap(cb.makeBlitCommandEncoder())
        blit.copy(from: t, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(), sourceSize: MTLSize(width: width, height: height, depth: 1),
                  to: out, destinationOffset: 0, destinationBytesPerRow: width * 4, destinationBytesPerImage: width * height * 4)
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        return Array(UnsafeBufferPointer(start: out.contents().assumingMemoryBound(to: UInt8.self), count: width * height * 4))
    }

    /// How bright the lit parts of an area are (95th percentile: pins have dark gaps between them).
    private func light(_ px: [UInt8], _ x: Range<Double>, _ y: Range<Double>) -> Int {
        var v = [UInt8]()
        for j in Int(y.lowerBound * Double(height))..<Int(y.upperBound * Double(height)) {
            for i in Int(x.lowerBound * Double(width))..<Int(x.upperBound * Double(width)) { v.append(px[(j * width + i) * 4 + 1]) }
        }
        v.sort()
        return Int(v[v.count * 95 / 100])
    }

    /// A ball 35 cm away with nothing behind it: every look shows it, bright against the background.
    func testEveryLookShowsTheHead() throws {
        let r = try ReliefRenderer(device: try XCTUnwrap(MTLCreateSystemDefaultDevice()))
        r.setPalette(DepthStyle.tide.palette)
        var scene = ReliefScene()
        XCTAssertNil(try draw(r, scene), "nothing to show before the first frame")
        let w = 320, h = 240
        var depth = [Float](repeating: .nan, count: w * h)
        for y in 0..<h { for x in 0..<w {
            let d = simd_length(SIMD2(Float(x) - 160, Float(y) - 120)) / 70
            if d < 1 { depth[y * w + x] = 0.35 + 0.08 * (1 - (1 - d * d).squareRoot()) }
        } }
        var pictures = [[UInt8]]()
        for look in ReliefLook.allCases {
            scene.from = look; scene.to = look
            var px = [UInt8]()
            for _ in 0..<60 {                     // pins need a second to rise
                depth.withUnsafeBytes { r.push($0.baseAddress!, width: w, height: h, bytesPerRow: w * 4) }
                px = try XCTUnwrap(try draw(r, scene))
            }
            XCTAssertGreaterThan(abs(light(px, 0.35..<0.65, 0.4..<0.55) - light(px, 0.35..<0.65, 0.03..<0.1)), 25, look.name)
            pictures.append(px)
        }
        for i in 1..<pictures.count { XCTAssertNotEqual(pictures[i], pictures[i - 1]) }

        // while scanning, the model covers the relief where it exists
        scene.from = .pins; scene.to = .pins; scene.scanning = 1
        let before = try XCTUnwrap(try draw(r, scene))
        r.push(model: [UInt32](repeating: 0xFFFF_FFFF, count: w * h), width: w, height: h)
        let after = try XCTUnwrap(try draw(r, scene))
        XCTAssertGreaterThan(light(after, 0.3..<0.7, 0.3..<0.6), light(before, 0.3..<0.7, 0.3..<0.6) + 25)
    }
}

final class CoverageTests: XCTestCase {
    /// A ball standing in for a head; `keep` says which directions (degrees from the face,
    /// positive to the subject's left) were seen.
    private func head(_ keep: (Double) -> Bool, crown: Bool = true) -> FusedMesh {
        var m = FusedMesh(vertices: [], faces: [], confidence: [], cutHeight: 0, up: SIMD3(0, 1, 0))
        for i in 0...60 { for j in 0..<180 {
            let t = Double(i) / 60 * .pi, a = Double(j) * 2
            let y = 0.11 * cos(t), r = 0.085 * sin(t)
            guard keep(a), crown || y < 0.075 else { continue }
            // the face looks along -z; up x front = the subject's left = -x
            m.vertices.append(SIMD3(Float(-r * sin(a * .pi / 180)), Float(y), Float(-1.35 * r * cos(a * .pi / 180))))
            m.confidence.append(1)
        } }
        return m
    }

    func testWholeHeadAndOpenBack() throws {
        let whole = HeadCoverage(head { _ in true })
        XCTAssertTrue(whole.isWhole)
        XCTAssertNil(whole.gap)
        XCTAssertEqual(whole.note, "Whole head")
        let back = HeadCoverage(head { abs($0 - 180) > 40 })
        let gap = try XCTUnwrap(back.gap)
        XCTAssertEqual(gap.centre, 180, accuracy: 8)
        XCTAssertEqual(gap.width, 80, accuracy: 15)
        XCTAssertEqual(back.note, "The back is open")
    }

    func testSidesAreTheSubjectsOwn() {
        XCTAssertEqual(HeadCoverage(head { abs($0 - 90) > 35 }).note, "The left side is open")
        XCTAssertEqual(HeadCoverage(head { abs($0 - 270) > 35 }).note, "The right side is open")
    }

    func testGapAcrossTheSeamAndFrontOnly() throws {
        let c = HeadCoverage(open: (0..<72).map { $0 < 4 || $0 > 68 }, crownOpen: false)
        XCTAssertEqual(try XCTUnwrap(c.gap).centre, 0, accuracy: 0.01)
        XCTAssertEqual(try XCTUnwrap(c.gap).width, 35, accuracy: 0.01)
        XCTAssertEqual(HeadCoverage(open: (0..<72).map { $0 > 10 && $0 < 62 }, crownOpen: true).note, "Only the front is done")
        XCTAssertEqual(HeadCoverage(open: Array(repeating: false, count: 72), crownOpen: true).note, "The crown is open")
    }
}

final class ShelfTests: XCTestCase {
    @MainActor func testNamesPersistAndClear() throws {
        let suite = "PlinthTests." + UUID().uuidString
        let store = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { store.removePersistentDomain(forName: suite) }
        let names = ScanNames(store: store), scan = "20261212-221320"
        XCTAssertEqual(names.title(scan), ScanInfo.title(scan))
        names.set("  June ", for: scan)
        XCTAssertEqual(ScanNames(store: store).title(scan), "June")
        names.set("   ", for: scan)
        XCTAssertNil(ScanNames(store: store)[scan])
        names.set("Sam", for: scan)
        names.remove([scan])
        XCTAssertNil(ScanNames(store: store)[scan])
    }

    func testDistanceCueHasSlack() {
        let g = ScanGuide()
        XCTAssertEqual(g.cue(.nan, limit: 0.8, now: .ready), .none)
        XCTAssertEqual(g.cue(0.35, limit: 0.8, now: .closer), .ready)
        XCTAssertEqual(g.cue(0.70, limit: 0.8, now: .ready), .closer)
        XCTAssertEqual(g.cue(0.15, limit: 0.8, now: .ready), .back)
        // just past the limit: stays as it was, whichever side it came from
        XCTAssertEqual(g.cue(0.455, limit: 0.8, now: .ready), .ready)
        XCTAssertEqual(g.cue(0.455, limit: 0.8, now: .closer), .closer)
    }

    func testTurntableAzimuthFollowsTheSubject() {
        let up = SIMD3<Float>(0, 1, 0), front = SIMD3<Float>(0, 0, -1)
        XCTAssertEqual(Turntable.azimuth(front, up: up, front: front), 0, accuracy: 1e-4)
        XCTAssertEqual(Turntable.azimuth(SIMD3(-1, 0, 0), up: up, front: front), 90, accuracy: 1e-4)
        XCTAssertEqual(abs(Turntable.azimuth(-front, up: up, front: front)), 180, accuracy: 1e-4)
    }
}
