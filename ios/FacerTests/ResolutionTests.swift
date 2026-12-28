import XCTest
import simd
@testable import Facer

final class ResolutionTests: XCTestCase {
    func testTargetsAndFallback() throws {
        let modes = ScanResolution.allCases
        XCTAssertEqual(modes.map(\.width), [640,1920,3840])
        XCTAssertEqual(modes.map(\.height), [480,1080,2160])
        XCTAssertEqual(modes.map(\.gridMM), [1.5,0.75,0.375])
        XCTAssertEqual(modes.map(\.jpegQuality), [0.85,0.95,0.95])
        let mode = ScanResolution.hd
        XCTAssertNil(mode.rank(videoWidth: 3840, height: 2160, depthPixels: 230400))
        XCTAssertNil(mode.rank(videoWidth: 1920, height: 1080, depthPixels: 0))
        let exact = try XCTUnwrap(mode.rank(videoWidth: 1920, height: 1080, depthPixels: 230400))
        let small = try XCTUnwrap(mode.rank(videoWidth: 1280, height: 720, depthPixels: 230400))
        XCTAssertGreaterThan(exact,small)
    }

    func testSubpixelHighResolutionSamplingAndOcclusion() throws {
        let camera = PhotoCamera.valid([0], [matrix_identity_double4x4], [true])[0]
        let k = FusionIntrinsics(fx: 10, fy: 10, cx: 7.5, cy: 7.5, width: 16, height: 16)
        for factor in [1,3,6] {
            let n = 16 * factor
            let pixels = (0..<(n*n)).map { SIMD4<UInt8>(UInt8($0%n),UInt8($0/n),128,255) }
            let photo = PhotoPaint.Photo(pixels: pixels, width: n, height: n)
            var sums = [SIMD4<Float>](repeating: .zero, count: 2)
            PhotoPaint.accumulate([SIMD3(0.025,0,1), SIMD3(0,0,2)], [SIMD3(0,0,-1), SIMD3(0,0,-1)],
                                  camera,k,PhotoLens(),Array(repeating: 1, count: 256),photo,1,&sums)
            XCTAssertEqual(sums[0].x/sums[0].w, 8.25*Float(factor)-0.5, accuracy: 0.001)
            XCTAssertEqual(sums[0].y/sums[0].w, 8*Float(factor)-0.5, accuracy: 0.001)
            XCTAssertEqual(sums[1],.zero)
        }
    }
}
