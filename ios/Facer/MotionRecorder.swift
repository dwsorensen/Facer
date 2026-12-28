// Device motion at 100 Hz, kept in a short ring buffer so each depth frame can be paired
// with the nearest IMU sample.
//
// Timestamps: CMDeviceMotion.timestamp counts seconds of host time since boot. CaptureController
// converts capture timestamps from the session's synchronization clock to the host clock before
// pairing. Not yet checked on a device: compare `t` and `imu_t` in session.json (they should
// differ by at most ~5 ms, half the 100 Hz sample spacing).

import CoreMotion
import simd

struct MotionSample {
    var t: Double
    var gravity: SIMD3<Double>          // device axes, units of g, points down
    var quaternion: simd_quatd          // CoreMotion attitude (gravity-aligned reference, arbitrary heading)
    var rotationRate: SIMD3<Double>     // rad/s, device axes
    /// Signed rotation about the vertical since start(), in degrees: the integral of the gyro
    /// rate projected on gravity. Needs no attitude-quaternion convention and no magnetometer.
    var yawDegrees: Double = 0
    /// Rotation rate about the vertical, degrees per second (signed).
    var yawRate: Double = 0
}

final class MotionRecorder {
    private let manager = CMMotionManager()
    private let queue = OperationQueue()
    private let lock = NSLock()
    private var ring: [MotionSample] = []
    private let capacity = 400
    private var yaw = 0.0
    private var lastT: Double?

    func start() {
        guard manager.isDeviceMotionAvailable else { return }
        queue.maxConcurrentOperationCount = 1
        manager.deviceMotionUpdateInterval = 1.0 / 100.0
        manager.startDeviceMotionUpdates(using: .xArbitraryZVertical, to: queue) { [weak self] m, _ in
            guard let self, let m else { return }
            let q = m.attitude.quaternion
            let g = SIMD3(m.gravity.x, m.gravity.y, m.gravity.z)
            let w = SIMD3(m.rotationRate.x, m.rotationRate.y, m.rotationRate.z)
            let gn = simd_length(g)
            let rate = gn > 0.5 ? -simd_dot(w, g / gn) * 180 / .pi : 0   // positive = counter-clockwise seen from above
            self.lock.lock()
            if let lt = self.lastT { self.yaw += rate * min(max(m.timestamp - lt, 0), 0.05) }
            self.lastT = m.timestamp
            let s = MotionSample(t: m.timestamp, gravity: g,
                                 quaternion: simd_quatd(ix: q.x, iy: q.y, iz: q.z, r: q.w),
                                 rotationRate: w, yawDegrees: self.yaw, yawRate: rate)
            self.ring.append(s)
            if self.ring.count > self.capacity { self.ring.removeFirst(self.ring.count - self.capacity) }
            self.lock.unlock()
        }
    }

    func stop() { manager.stopDeviceMotionUpdates() }

    func latest() -> MotionSample? {
        lock.lock()
        defer { lock.unlock() }
        return ring.last
    }

    func nearest(to t: Double, interpolate: Bool = false) -> MotionSample? {
        lock.lock()
        defer { lock.unlock() }
        guard !ring.isEmpty else { return nil }
        var best = ring[ring.count - 1]
        var bestDt = abs(best.t - t)
        for s in ring.reversed() {
            let dt = abs(s.t - t)
            if dt < bestDt { best = s; bestDt = dt }
            if s.t < t - 0.1 { break }
        }
        if interpolate {
            // Don't reuse a stalled motion stream as evidence of zero rotation.
            guard bestDt <= 0.025 else { return nil }
            if let hi = ring.lastIndex(where: { $0.t <= t }), hi + 1 < ring.count {
                let a = ring[hi], b = ring[hi + 1], span = b.t - a.t
                if span > 0 && span <= 0.030 {
                    let u = (t - a.t) / span
                    best.quaternion = simd_slerp(a.quaternion, b.quaternion, u)
                    best.gravity = a.gravity + u * (b.gravity - a.gravity)
                    best.t = t
                }
            }
        }
        return best
    }
}
