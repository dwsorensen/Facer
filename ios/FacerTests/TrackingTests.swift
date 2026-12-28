import simd
import XCTest
@testable import Facer

final class TrackingTests: XCTestCase {
    private let pivot = SIMD3<Double>(0, 0, 0.4)
    private let good = FrameInfo(ok: true, pairs: 2000, rmsMetres: 0.001, fused: true)

    func testGyroTransportAndTimedTranslation() {
        var tracker = OrbitTracker()
        let a = simd_double3x3(simd_quatd(angle: 0.75, axis: [1, 0, 0]))
        let b = simd_double3x3(simd_quatd(angle: 0.40, axis: [0, 1, 0]))
        for i in 0...1 {
            let t = Double(i) * 0.05
            let pose = FusionMath.pose(matrix_identity_double3x3, SIMD3(0.1 * t, 0, 0))
            tracker.accept(.init(pose: pose, gyro: .init(R: a, t: t), time: t, index: i), pivot: pivot, info: good)
        }
        let next = tracker.prediction(gyro: .init(R: a * b, t: 0.15), time: 0.15, index: 2, pivot: pivot, lost: 0)
        XCTAssertTrue(next.inertial)
        XCTAssertLessThan(GyroGate.angleDeg(b.transpose * FusionMath.rotation(next.pose)), 0.00001)
        XCTAssertEqual(OrbitTracker.location(next.pose, pivot).x, -0.015, accuracy: 1e-9)
        XCTAssertNil(tracker.recovery(gyro: nil, pivot: pivot))
        XCTAssertNotNil(tracker.recovery(gyro: .init(R: a, t: 1), pivot: pivot))
    }

    func testObservabilityAndPrior() {
        var h = Array(repeating: 0.0, count: 36)
        h[35] = 1
        XCTAssertEqual(SurfaceInformation(h, weight: 1).translation, 0)
        h[21] = 1
        h[28] = 1
        let sphere = SurfaceInformation(h, weight: 1)
        XCTAssertGreaterThan(sphere.translation, 0)
        XCTAssertEqual(sphere.lever, 0)
        var b = Array(repeating: 0.0, count: 6)
        let target = simd_double3x3(simd_quatd(angle: -0.2, axis: [0, 1, 0]))
        sphere.constrain(&h, &b, weight: 1, rotation: matrix_identity_double3x3, target: target, inertial: true)
        XCTAssertEqual(-b[1] / h[7], -0.2, accuracy: 1e-9)
    }

    func testInterpolationAndLegacySessionMode() throws {
        var end = matrix_identity_double4x4
        end[3].x = 0.02
        let poses = try XCTUnwrap(DetailPass.sessionPoses(count: 3, frameIds: [0, 2],
            poses: [matrix_identity_double4x4, end], tracked: [true, true], interpolate: true))
        XCTAssertEqual(poses.poses[1][3].x, 0.01, accuracy: 1e-8)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: url) }
        var json: [String: Any] = ["format": "headscan-session", "frames": [["depth": "a"]],
            "intrinsics": ["width": 2, "height": 2, "fx": 1, "fy": 1, "cx": 1, "cy": 1]]
        for mode in [nil, "GPT", "Claude"] {
            json["tracking_mode"] = mode
            try JSONSerialization.data(withJSONObject: json).write(to: url.appendingPathComponent("session.json"))
            XCTAssertEqual(try FusionSession(root: url).trackingMode, mode == "GPT" ? .gpt : .claude)
        }
    }

    func testTurningInPlaceDoesNotAdvanceOrbit() {
        var tracker = OrbitTracker()
        for i in 0...36 {
            let r = simd_double3x3(simd_quatd(angle: Double(i) * .pi / 18, axis: [0, 1, 0]))
            tracker.accept(.init(pose: FusionMath.pose(r, .zero), gyro: nil, time: nil, index: i),
                           pivot: pivot, info: good)
        }
        XCTAssertEqual(tracker.progress, 0)
        for i in 0...36 {
            let r = simd_double3x3(simd_quatd(angle: Double(i) * .pi / 18, axis: [0, 1, 0]))
            tracker.accept(.init(pose: OrbitTracker.at(r, pivot, pivot), gyro: nil, time: nil, index: i),
                           pivot: pivot, info: good)
        }
        XCTAssertEqual(tracker.progress, 360, accuracy: 1e-6)
    }
}
