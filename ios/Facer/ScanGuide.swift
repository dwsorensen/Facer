// Scan guidance by touch. With the front camera the screen faces the person being scanned, so
// the operator gets the cues through the phone in their hand (no sound: spoken cues were removed
// on request, Dec 9 2026):
//
//   * distance:  a warning buzz when depth disappears entirely
//   * pace:      a light haptic tick every 10 degrees of progress
//   * progress:  a success buzz at the end of each loop; the ring under the shutter fills
//
// The operator walks around a seated subject, phone in portrait, screen to the subject.
// GPT counts fused camera travel around the head. Claude uses phone yaw.

import UIKit
import simd

final class ScanGuide {
    var nearLimit: Float = 0.25
    var farLimit: Float = 0.45
    var loops = 2

    private var active = false
    private let tick = UIImpactFeedbackGenerator(style: .light)
    private let warn = UINotificationFeedbackGenerator()
    private var lastBuzz: [String: Double] = [:]
    private var yawStart: Double?
    /// Degrees of the scan done so far (read on the capture queue).
    private(set) var progressDegrees = 0.0
    private var lastTickDegrees = 0.0
    private var loopsDone = 0

    func isInRange(_ d: Float) -> Bool { d.isFinite && d >= nearLimit && d <= farLimit }

    enum Cue { case none, closer, back, ready }

    /// What to tell someone at distance `d`, with 1.5 cm of slack so it doesn't flicker at a limit.
    func cue(_ d: Float, limit: Float, now: Cue) -> Cue {
        guard d.isFinite, d > 0 else { return .none }
        let near = nearLimit - (now == .back ? 0 : 0.015), far = min(farLimit, limit) + (now == .closer ? 0 : 0.015)
        return d < near ? .back : d > far ? .closer : .ready
    }

    func begin() {
        active = true
        yawStart = nil
        progressDegrees = 0
        lastTickDegrees = 0
        loopsDone = 0
    }

    func finished() {
        active = false
    }

    /// Called for every depth frame (capture queue). `time` in seconds.
    func update(distance: Float, validFraction: Float, motion: MotionSample?, time: Double, gyroProgress: Bool = true) {
        guard active else { return }
        if !distance.isFinite || validFraction < 0.03 { buzz(key: "lost", every: 1.5, time: time) }

        guard gyroProgress, let m = motion else { return }
        // Progress = net rotation about the vertical since the start, from the gyro projected
        // on gravity (MotionRecorder.yawDegrees). Going once around the head turns the phone
        // 360 degrees. Hand wobble back and forth cancels instead of adding up.
        if yawStart == nil { yawStart = m.yawDegrees }
        updateProgress(abs(m.yawDegrees - (yawStart ?? m.yawDegrees)))
    }

    func updateProgress(_ degrees: Double) {
        guard active else { return }
        progressDegrees = degrees
        if progressDegrees - lastTickDegrees >= 10 {
            lastTickDegrees = progressDegrees
            DispatchQueue.main.async { self.tick.impactOccurred() }
        }
        let loop = Int(progressDegrees / 360)
        if loop > loopsDone {
            loopsDone = loop
            DispatchQueue.main.async { self.warn.notificationOccurred(.success) }
        }
    }

    /// UIKit feedback generators must be driven from the main thread.
    private func buzz(key: String, every: Double, time: Double) {
        if let last = lastBuzz[key], time - last < every { return }
        lastBuzz[key] = time
        DispatchQueue.main.async { self.warn.notificationOccurred(.warning) }
    }
}
