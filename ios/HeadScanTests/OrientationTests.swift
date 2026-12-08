import XCTest
import simd
@testable import HeadScan

final class OrientationTests: XCTestCase {
    /// Independent check of the camera_from_device table: with the phone upright in portrait,
    /// world-up is device +y. Map it into camera axes, take its image-plane direction (x right,
    /// y down) and turn it clockwise by the coordinator's angle: it must point straight up.
    func testCameraFromDeviceMakesPortraitUpright() {
        for angle in [0, 90, 180, 270] {
            let hint = OrientationHint(captureAngle: angle, previewAngle: angle, previewMirrored: true)
            let (m, source) = SessionWriter.cameraFromDevice(hint, gravity: SIMD3(0, -1, 0))
            XCTAssertEqual(source, "rotation-coordinator")
            let C = simd_double3x3(rows: m.map { SIMD3($0[0], $0[1], $0[2]) })
            XCTAssertEqual(C.determinant, 1, accuracy: 1e-12, "angle \(angle) not a proper rotation")
            XCTAssertEqual((C * SIMD3(0, 0, 1)).z, 1, "front camera looks out of the screen")
            let up = C * SIMD3(0, 1, 0)
            var v = SIMD2(up.x, up.y)
            for _ in 0..<(angle / 90) { v = SIMD2(-v.y, v.x) }   // 90 degrees clockwise in image coords
            XCTAssertEqual(v, SIMD2(0, -1), "angle \(angle)")
        }
    }

    func testUpsideDownPortraitIsReferredBackToPortrait() {
        let a = SessionWriter.cameraFromDevice(OrientationHint(captureAngle: 270, previewAngle: 270, previewMirrored: true),
                                               gravity: SIMD3(0, 1, 0))
        let b = SessionWriter.cameraFromDevice(OrientationHint(captureAngle: 90, previewAngle: 90, previewMirrored: true),
                                               gravity: SIMD3(0, -1, 0))
        XCTAssertEqual(a.matrix, b.matrix)
    }

    func testOldGuessKeptWhenPhoneNotUpright() {
        let r = SessionWriter.cameraFromDevice(OrientationHint(captureAngle: 0, previewAngle: 90, previewMirrored: true),
                                               gravity: SIMD3(0, 0, -1))   // lying flat
        XCTAssertEqual(r.matrix, SessionWriter.guessedCameraFromDevice)
        XCTAssertTrue(r.source.hasPrefix("default-guess"))
        XCTAssertEqual(SessionWriter.cameraFromDevice(nil, gravity: nil).matrix, SessionWriter.guessedCameraFromDevice)
    }
}

final class DepthViewTests: XCTestCase {
    private func buffer(w: Int, h: Int, valid: (Int, Int)) -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_DepthFloat32, nil, &pb)
        let b = pb!
        CVPixelBufferLockBaseAddress(b, [])
        let stride = CVPixelBufferGetBytesPerRow(b) / 4
        let p = CVPixelBufferGetBaseAddress(b)!.assumingMemoryBound(to: Float32.self)
        for y in 0..<h { for x in 0..<w { p[y * stride + x] = .nan } }
        p[valid.1 * stride + valid.0] = 0.3
        CVPixelBufferUnlockBaseAddress(b, [])
        return b
    }

    /// Position of the one non-black pixel in the rendered image.
    private func lit(_ img: CGImage) -> (Int, Int) {
        let w = img.width, h = img.height
        var px = [UInt8](repeating: 0, count: w * h * 4)
        let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
        for y in 0..<h { for x in 0..<w where px[(y * w + x) * 4] > 0 || px[(y * w + x) * 4 + 2] > 0 { return (x, y) } }
        return (-1, -1)
    }

    func testRotationAndMirrorMatchThePreview() {
        let b = buffer(w: 4, h: 3, valid: (0, 0))   // top-left of a landscape buffer
        func at(_ angle: Int, _ mirrored: Bool) -> (Int, Int) {
            let img = DepthColormap.image(b, display: DepthDisplay(angle: angle, mirrored: mirrored))!
            if angle % 180 == 90 { XCTAssertEqual(img.width, 3); XCTAssertEqual(img.height, 4) }
            return lit(img)
        }
        XCTAssertTrue(at(0, false) == (0, 0))
        XCTAssertTrue(at(90, false) == (2, 0))     // clockwise: top-left goes to top-right
        XCTAssertTrue(at(180, false) == (3, 2))
        XCTAssertTrue(at(270, false) == (0, 3))
        XCTAssertTrue(at(90, true) == (0, 0))      // then flipped left-right
    }
}

final class SelfieMeshTests: XCTestCase {
    func testTiltedPlaneGivesTrianglesFacingTheCamera() {
        let w = 64, h = 48
        var d = [Float](repeating: 0, count: w * h)
        for y in 0..<h { for x in 0..<w { d[y * w + x] = 0.35 + 0.001 * Float(x) } }
        d[10 * w + 10] = 0   // a hole
        let snap = DepthSnapshot(width: w, height: h, depth: d, bgra: nil, fx: 60, fy: 60, cx: 31.5, cy: 23.5,
                                 intrinsicsAreGuessed: false, display: DepthDisplay(angle: 90, mirrored: true))
        let m = SelfieMesh(snap)
        XCTAssertEqual(m.positions.count, w * h - 1)
        XCTAssertEqual(m.triangleCount, 2 * (w - 1) * (h - 1) - 6)   // the hole removes the 6 triangles touching it
        for n in m.normals { XCTAssertGreaterThan(n.z, 0.5) }       // towards the viewer (+z in SceneKit)
        // PLY: header + 15 bytes per vertex + 13 per face
        let ply = m.plyData()
        let header = String(decoding: ply.prefix(400), as: UTF8.self)
        let headerLen = header.range(of: "end_header\n")!.upperBound.utf16Offset(in: header)
        XCTAssertEqual(ply.count, headerLen + 15 * m.positions.count + 13 * m.triangleCount)
    }
}
