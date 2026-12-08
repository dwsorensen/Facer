import XCTest
import simd
@testable import HeadScan

final class MeshTests: XCTestCase {
    /// Marching cubes on two touching blobs (forces saddle faces): closed, manifold, right volume sign.
    func testMarchingCubesIsWatertight() {
        let n = 40, vs = 0.01
        var F = [Float](repeating: 0, count: n * n * n)
        let c1 = SIMD3<Double>(15, 20, 20), c2 = SIMD3<Double>(26.2, 20.4, 19.7)
        for i in 0..<n { for j in 0..<n { for k in 0..<n {
            let p = SIMD3<Double>(Double(i), Double(j), Double(k))
            let d = min(simd_length(p - c1) - 6, simd_length(p - c2) - 5.3)
            F[(i * n + j) * n + k] = Float(d / 3)
        } } }
        let m = F.withUnsafeBufferPointer { MarchingCubes.extract($0.baseAddress!, nx: n, ny: n, nz: n, origin: .zero, voxel: vs) }
        XCTAssertGreaterThan(m.faces.count, 1000)
        var uses: [UInt64: Int] = [:]
        var directed = Set<UInt64>()
        for f in m.faces {
            for (a, b) in [(f.x, f.y), (f.y, f.z), (f.z, f.x)] {
                uses[UInt64(min(a, b)) << 32 | UInt64(max(a, b)), default: 0] += 1
                XCTAssertTrue(directed.insert(UInt64(a) << 32 | UInt64(b)).inserted, "edge used twice in the same direction")
            }
        }
        XCTAssertTrue(uses.values.allSatisfy { $0 == 2 }, "every edge must border exactly two triangles")
        let vol = MeshOps.signedVolume(m)
        let expected = 4.0 / 3 * .pi * (pow(6 * vs, 3) + pow(5.3 * vs, 3))
        XCTAssertGreaterThan(vol, 0, "normals must point outwards")
        XCTAssertEqual(vol, expected, accuracy: expected * 0.1)   // blobs overlap a little
    }

    func testSTLHeader() {
        let mesh = FusedMesh(vertices: [SIMD3(0, 0, 0), SIMD3(0.01, 0, 0), SIMD3(0, 0.01, 0)], faces: [SIMD3(0, 1, 2)],
                             confidence: [1, 1, 1], cutHeight: 0, up: SIMD3(0, 1, 0))
        let d = mesh.stlData()
        XCTAssertEqual(d.count, 84 + 50)
        XCTAssertEqual(d.subdata(in: 80..<84).withUnsafeBytes { $0.load(as: UInt32.self) }, 1)
    }
}
