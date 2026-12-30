import simd
import XCTest
@testable import Facer

/// Twin of python/tests/test_core.py test_segments_undo_slow_drift.
final class SegmentAlignTests: XCTestCase {
    private let K = FusionIntrinsics(fx: 300, fy: 300, cx: 159.5, cy: 119.5, width: 320, height: 240)
    private let centre = SIMD3<Double>(0, 0, 0.35)
    private let balls: [(SIMD3<Double>, Double)] = [([0, 0, 0.35], 0.075), ([0.03, -0.02, 0.29], 0.03), ([-0.045, 0.045, 0.31], 0.028)]

    /// Depth of a lumpy "head" (three spheres) seen from T.
    private func depth(_ T: simd_double4x4) -> [Float] {
        let R = FusionMath.rotation(T), o = FusionMath.translation(T)
        var out = [Float](repeating: 0, count: K.width * K.height)
        for v in 0..<K.height { for u in 0..<K.width {
            let d = R * SIMD3((Double(u) - K.cx) / K.fx, (Double(v) - K.cy) / K.fy, 1)
            var z = Double.infinity
            for (c, r) in balls {
                let q = o - c, a = simd_dot(d, d), b = simd_dot(d, q), disc = b * b - a * (simd_dot(q, q) - r * r)
                if disc > 0 { z = min(z, (-b - disc.squareRoot()) / a) }
            }
            if z.isFinite { out[v * K.width + u] = Float(z) }
        } }
        return out
    }

    private func scan() -> (times: [Double], truth: [simd_double4x4], tracked: [simd_double4x4]) {
        let times = (0..<96).map { Double($0) / 8 }
        var truth: [simd_double4x4] = [], tracked: [simd_double4x4] = []
        for t in times {
            let R = FusionMath.expSO3([0.2 * sin(t), 0.5 * sin(0.8 * t), 0])
            let T = FusionMath.pose(R, centre - R * [0, 0, 0.35])
            // drift: up to 4 mm and 2 degrees by the end
            let Rd = FusionMath.expSO3(SIMD3(0, 2, 1) * (.pi / 180 * t / 12))
            truth.append(T)
            tracked.append(FusionMath.pose(Rd, centre - Rd * centre + SIMD3(0.003, -0.002, 0.002) * (t / 12)) * T)
        }
        return (times, truth, tracked)
    }

    func testSegmentsUndoSlowDrift() throws {
        let (times, truth, tracked) = scan()
        let remap = (0..<Int32(K.width * K.height)).map { $0 }
        var p = FusionParams()
        p.zMin = 0.1; p.zMax = 1
        p.voxel = 0.004; p.volumeSize = SIMD3(repeating: 0.08)      // the coarse engine only lends its settings
        let coarse = try FusionEngine(intrinsics: K, remap: remap, params: p)
        let use = times.indices.map { $0 % 7 != 3 }                 // unusable frames get a correction too
        let (out, info) = try SegmentAlign.run(engine: coarse, intrinsics: K, remap: remap, times: times, poses: tracked,
                                               use: use, centre: centre) { self.depth(truth[$0]) }
        XCTAssertEqual(info.segments, 4)
        XCTAssertFalse(info.failed)

        // head points in the first frame's terms, mm
        let marks: [SIMD4<Double>] = [[0.03, -0.02, 0.26, 1], [-0.06, 0.05, 0.3, 1], [0.05, 0.05, 0.31, 1]]
        func error(_ poses: [simd_double4x4]) -> [Double] {
            let off = zip(poses, truth).map { T, T0 in marks.map { T * T0.inverse * $0 } }
            return off.map { o in zip(o, off[0]).map { simd_length($0 - $1) * 1e3 }.max()! }
        }
        let before = error(tracked), after = error(out)
        XCTAssertGreaterThan(before.max()!, 4)
        XCTAssertLessThan(after.max()!, 1.6)
        XCTAssertLessThan(after.reduce(0, +), 0.3 * before.reduce(0, +))

        // too short to split: untouched
        let (same, none) = try SegmentAlign.run(engine: coarse, intrinsics: K, remap: remap, times: Array(times[..<12]),
                                                poses: Array(tracked[..<12]), use: Array(use[..<12]), centre: centre) { self.depth(truth[$0]) }
        XCTAssertEqual(none.segments, 0)
        XCTAssertEqual(same, Array(tracked[..<12]))
    }

    func testCorrectionsAreInterpolatedInTime() {
        let a = SegmentAlign.Correction(), b = SegmentAlign.Correction(R: FusionMath.expSO3([0, 0.02, 0]), d: [0.004, 0, 0])
        XCTAssertEqual(SegmentAlign.interpolate(0, [1, 3], [a, b]).d.x, 0)
        XCTAssertEqual(SegmentAlign.interpolate(9, [1, 3], [a, b]).d.x, 0.004)
        let mid = SegmentAlign.interpolate(2, [1, 3], [a, b])
        XCTAssertEqual(mid.d.x, 0.002, accuracy: 1e-9)
        XCTAssertEqual(SegmentAlign.logSO3(mid.R).y, 0.01, accuracy: 1e-9)
    }

    func testCholeskySolvesAndRejectsSingular() throws {
        let x = try XCTUnwrap(SegmentAlign.cholesky([4, 2, 0, 2, 5, 1, 0, 1, 3], [8, 15, 11]))
        for (a, b) in zip(x, [1.0, 2.0, 3.0]) { XCTAssertEqual(a, b, accuracy: 1e-12) }
        XCTAssertNil(SegmentAlign.cholesky([1, 1, 1, 1], [1, 1]))
    }
}
