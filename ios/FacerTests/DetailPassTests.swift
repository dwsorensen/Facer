import simd
import XCTest
@testable import Facer

final class DetailPassTests: XCTestCase {
    func pose(_ x: Double) -> simd_double4x4 {
        var T = matrix_identity_double4x4
        T[3][0] = x
        return T
    }

    func testSessionFramesTakeTheNearestTrackedPose() throws {
        // the live engine saw frames 0, 2, 5, 6, 20 (5 was lost); the session has 12
        let ids = [0, 2, 5, 6, 20]
        let poses = ids.map { pose(Double($0)) }
        let tracked = [true, true, false, true, true]
        let (P, ok) = try XCTUnwrap(DetailPass.sessionPoses(count: 12, frameIds: ids, poses: poses, tracked: tracked))
        XCTAssertEqual(P.count, 12)
        let x = P.map { $0[3][0] }
        XCTAssertEqual(x, [0, 0, 2, 2, 2, 6, 6, 6, 6, 6, 6, 6])
        // more than 3 frames from any tracked frame: left out
        XCTAssertEqual(ok, [true, true, true, true, true, true, true, true, true, true, false, false])
    }

    func testMemoryGateCoarsensTheGridToFit() {
        let size = SIMD3<Double>(0.30, 0.36, 0.44)
        let need = DetailPass.peakBytes(size: size, voxel: 0.00075)
        XCTAssertEqual(DetailPass.fitVoxel(requested: 0.00075, size: size, budget: nil), 0.00075)
        XCTAssertEqual(DetailPass.fitVoxel(requested: 0.00075, size: size, budget: need), 0.00075)
        let v = DetailPass.fitVoxel(requested: 0.00075, size: size, budget: need / 2)
        XCTAssertGreaterThan(v, 0.00075)
        XCTAssertLessThanOrEqual(DetailPass.peakBytes(size: size, voxel: v), need / 2)
        XCTAssertLessThan(v, 0.00075 * 1.4)   // halving the memory: ~2^(1/3) coarser
    }
}
