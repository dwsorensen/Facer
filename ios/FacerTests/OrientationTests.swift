import XCTest
import simd
@testable import Facer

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

final class ContourTests: XCTestCase {
    /// Noisy sphere 35 cm away in front of a wall: contours render, and smoothing removes
    /// most of the noise-driven line pixels without losing the rings.
    func testContoursWithSmoothing() throws {
        let w = 640, h = 480
        var pb: CVPixelBuffer?
        CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_DepthFloat32, nil, &pb)
        let buf = try XCTUnwrap(pb)
        CVPixelBufferLockBaseAddress(buf, [])
        let p = CVPixelBufferGetBaseAddress(buf)!.assumingMemoryBound(to: Float32.self)
        let stride = CVPixelBufferGetBytesPerRow(buf) / 4
        var rng = SystemRandomNumberGenerator()
        for y in 0..<h { for x in 0..<w {
            let dx = Float(x - 320) / 430, dy = Float(y - 240) / 430      // ray slopes, fx ~ 430
            // sphere radius 9 cm centred 44 cm away, else a wall at 70 cm
            let b = 0.44 / sqrt(1 + dx * dx + dy * dy)
            let c2 = 0.44 * 0.44 - b * b
            var z: Float = 0.7
            if c2 < 0.09 * 0.09 { z = (b - sqrt(0.09 * 0.09 - c2)) / sqrt(1 + dx * dx + dy * dy) }
            z += Float.random(in: -0.0008...0.0008, using: &rng)
            p[y * stride + x] = z
        } }
        CVPixelBufferUnlockBaseAddress(buf, [])
        func linePixels(_ img: CGImage) -> Int {
            let data = img.dataProvider!.data! as Data
            return data.withUnsafeBytes { r in r.bindMemory(to: UInt32.self).filter { $0 == 0xFF_C8_B4_3C || $0 == 0xFF_A0_F0_FF }.count }
        }
        let d = DepthDisplay(angle: 90, mirrored: true)
        let raw = try XCTUnwrap(DepthColormap.image(buf, display: d, style: .contours, contour: ContourSettings(stepMM: 2, smoothPx: 0)))
        let smooth = try XCTUnwrap(DepthColormap.image(buf, display: d, style: .contours, contour: ContourSettings(stepMM: 2, smoothPx: 4)))
        let nRaw = linePixels(raw), nSmooth = linePixels(smooth)
        let dir = FileManager.default.temporaryDirectory
        for (name, img) in [("contours_raw", raw), ("contours_smooth", smooth)] {
            let rep = UIImage(cgImage: img).pngData()!
            try rep.write(to: dir.appendingPathComponent("\(name).png"))
        }
        print("CONTOUR_PNG_DIR \(dir.path) raw \(nRaw) smooth \(nSmooth)")
        XCTAssertGreaterThan(nSmooth, 500)          // the rings are there
        XCTAssertLessThan(nSmooth, nRaw / 2)        // and the noise speckle is mostly gone
    }

    /// The row-wise renderer draws exactly what the plain per-pixel definition says.
    func testRendererMatchesReference() throws {
        let w = 97, h = 61, maxDepth: Float = 0.8, near = DepthColormap.near
        var depth = (0..<(w * h)).map { i -> Float in
            0.4 + 0.05 * sin(Float(i % w) * 0.11) * cos(Float(i / w) * 0.17) + Float.random(in: -0.002...0.002)
        }
        for i in stride(from: 0, to: w * h, by: 13) { depth[i] = [0, .nan, .infinity, 0.9, -1, 0.7][i / 13 % 6] }
        func valid(_ d: Float) -> Bool { d.isFinite && d > 0 && d <= maxDepth }

        for style in [DepthStyle.turbo, .tide, .miami] {
            for radius in [0, 2, 5] {
                // smoothed depth, straight from the definition
                var work = depth.map { valid($0) ? $0 : 0 }
                if radius > 0 {
                    for rows in [true, false] {
                        let src = work
                        for y in 0..<h { for x in 0..<w where src[y * w + x] > 0 {
                            var sum: Float = 0, n: Float = 0
                            for t in -radius...radius {
                                let xx = rows ? x + t : x, yy = rows ? y : y + t
                                guard xx >= 0, xx < w, yy >= 0, yy < h else { continue }
                                let v = src[yy * w + xx]
                                if v > 0, abs(v - src[y * w + x]) < DepthColormap.edgeJump { sum += v; n += 1 }
                            }
                            work[y * w + x] = sum / n
                        } }
                    }
                }
                let pal = style.palette, inv = Float(1000 / 5.0)
                for angle in [0, 90, 180, 270] {
                    for mirrored in [false, true] {
                        let W = angle % 180 == 90 ? h : w, H = angle % 180 == 90 ? w : h
                        var want = [UInt32](repeating: pal.background, count: w * h)
                        for y in 0..<h { for x in 0..<w where valid(depth[y * w + x]) {
                            let k = Int(max(0, min(255, (maxDepth - depth[y * w + x]) * (255 / (maxDepth - near)))))
                            var c = pal.base[k]
                            let ds = work[y * w + x]
                            if let minor = pal.minor, let major = pal.major {
                                for (xx, yy) in [(x + 1, y), (x, y + 1)] where xx < w && yy < h {
                                    let dn = work[yy * w + xx]
                                    guard dn > 0, abs(dn - ds) < DepthColormap.edgeJump, Int(dn * inv) != Int(ds * inv) else { continue }
                                    let m = max(Int(dn * inv), Int(ds * inv))
                                    if let cycle = pal.cycle { c = m % 5 == 0 ? cycle.major[m % 16] : cycle.minor[m % 16] }
                                    else { c = m % 5 == 0 ? major[k] : minor[k] }
                                }
                            }
                            var (X, Y) = (x, y)
                            if angle == 90 { (X, Y) = (h - 1 - y, x) }
                            if angle == 180 { (X, Y) = (w - 1 - x, h - 1 - y) }
                            if angle == 270 { (X, Y) = (y, w - 1 - x) }
                            if mirrored { X = W - 1 - X }
                            want[Y * W + X] = c
                        } }
                        let img = try XCTUnwrap(DepthColormap.image(depth, w: w, h: h, display: DepthDisplay(angle: angle, mirrored: mirrored),
                                                                    style: style, contour: ContourSettings(stepMM: 5, smoothPx: radius),
                                                                    maxDepth: maxDepth))
                        XCTAssertEqual(img.width, W)
                        XCTAssertEqual(img.height, H)
                        let data = try XCTUnwrap(img.dataProvider?.data as Data?)
                        let got = data.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
                        XCTAssertEqual(got, want, "\(style) smoothing \(radius) angle \(angle) mirrored \(mirrored)")
                    }
                }
            }
        }
    }

    /// The live preview has 33 ms per frame at 30 fps, on the phone.
    func testDepthViewSpeed() {
        let w = 640, h = 480
        let depth = (0..<(w * h)).map { i in 0.4 + 0.05 * sin(Float(i % w) * 0.02) * cos(Float(i / w) * 0.03) }
        measure { _ = DepthColormap.image(depth, w: w, h: h, style: .tide) }
    }
}
