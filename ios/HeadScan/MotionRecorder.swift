// Device motion at 100 Hz, kept in a short ring buffer so each depth frame can be paired
// with the nearest IMU sample.
//
// UNTESTED. Timestamps: CMDeviceMotion.timestamp and the capture timestamps
// (CMTimeGetSeconds of AVCaptureSynchronizedDepthData.timestamp) should both count seconds of
// host time since boot. Verify by logging both for a few frames; if they differ by a constant,
// convert with CMSyncConvertTime(_, from: session.synchronizationClock, to: CMClockGetHostTimeClock()).

import CoreMotion
import simd

struct MotionSample {
    var t: Double
    var gravity: SIMD3<Double>          // device axes, units of g, points down
    var quaternion: simd_quatd          // CoreMotion attitude (gravity-aligned reference, arbitrary heading)
    var rotationRate: SIMD3<Double>     // rad/s, device axes
}

final class MotionRecorder {
    private let manager = CMMotionManager()
    private let queue = OperationQueue()
    private let lock = NSLock()
    private var ring: [MotionSample] = []
    private let capacity = 400

    func start() {
        guard manager.isDeviceMotionAvailable else { return }
        queue.maxConcurrentOperationCount = 1
        manager.deviceMotionUpdateInterval = 1.0 / 100.0
        manager.startDeviceMotionUpdates(using: .xArbitraryZVertical, to: queue) { [weak self] m, _ in
            guard let self, let m else { return }
            let q = m.attitude.quaternion
            let s = MotionSample(t: m.timestamp,
                                 gravity: SIMD3(m.gravity.x, m.gravity.y, m.gravity.z),
                                 quaternion: simd_quatd(ix: q.x, iy: q.y, iz: q.z, r: q.w),
                                 rotationRate: SIMD3(m.rotationRate.x, m.rotationRate.y, m.rotationRate.z))
            self.lock.lock()
            self.ring.append(s)
            if self.ring.count > self.capacity { self.ring.removeFirst(self.ring.count - self.capacity) }
            self.lock.unlock()
        }
    }

    func stop() { manager.stopDeviceMotionUpdates() }

    func nearest(to t: Double) -> MotionSample? {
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
        return best
    }
}
