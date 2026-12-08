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

    func testGyroGatePassesDriftAndStopsAFalseLock() {
        // a camera orbiting at 30 deg/s, 12 frames/s; the person turns slowly (5 deg/s) relative to
        // the room, so tracking and gyro drift apart; frames 20-27 are a false lock 20 deg off
        func rot(_ deg: Double, _ axis: SIMD3<Double>) -> simd_double3x3 { simd_double3x3(simd_quatd(angle: deg * .pi / 180, axis: axis)) }
        let n = 40
        var poses: [simd_double4x4] = [], gyro: [GyroSample?] = []
        for k in 0..<n {
            let t = Double(k) / 12
            let Rg = rot(30 * t, [0, 1, 0]) * rot(10, [1, 0, 0])                  // reference <- camera
            var R = rot(-5 * t, [0, 1, 0]) * Rg                                       // world (person) <- camera
            if (20..<28).contains(k) { R = rot(20, [0, 0, 1]) * R }
            poses.append(FusionMath.pose(R, .zero))
            gyro.append(k == 5 ? nil : GyroSample(R: Rg, t: t))                       // one frame without a sample
        }
        let ok = (0..<n).map { $0 != 3 }                                              // one frame lost by tracking
        let pass = GyroGate.filter(poses, gyro, ok: ok)
        XCTAssertEqual(pass[3], false)
        XCTAssertEqual(pass[5], true)
        XCTAssertEqual(pass.enumerated().filter { !$0.element }.map(\.offset), [3] + Array(20..<28))
    }
}
