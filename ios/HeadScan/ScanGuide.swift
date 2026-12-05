// Eyes-free scan guidance. With the front camera the screen faces the person being scanned,
// so the operator gets everything by sound and touch:
//
//   * distance:  spoken "closer" / "back" when the face is out of the 25–45 cm band,
//                a warning buzz when depth disappears entirely
//   * pace:      a light haptic tick every 10 degrees of progress (orbit mode) or every
//                second (swivel mode, as a metronome for the person turning)
//   * speed:     "slower" when turning faster than ~35 degrees per second
//   * progress:  "quarter", "halfway", "three quarters", then the instruction for the
//                second, higher loop, then "done"
//
// Orbit mode: the operator walks around a seated subject, phone in portrait, screen to the
// subject. Progress comes from the phone's heading (gyro).
// Swivel mode: phone on a tripod, subject turns slowly on a swivel chair; the phone does not
// move, so progress is timed (one turn per `swivelSecondsPerTurn`).
//
// UNTESTED: thresholds are first guesses; tune them on the device.

import AVFoundation
import UIKit
import simd

final class ScanGuide {
    enum Mode: String, CaseIterable, Identifiable {
        case orbit, swivel
        var id: String { rawValue }
    }

    var nearLimit: Float = 0.25
    var farLimit: Float = 0.45
    var maxDegreesPerSecond = 35.0
    var swivelSecondsPerTurn = 24.0
    var loops = 2

    private var mode: Mode = .orbit
    private var active = false
    private let speech = AVSpeechSynthesizer()
    private let tick = UIImpactFeedbackGenerator(style: .light)
    private let warn = UINotificationFeedbackGenerator()
    private var lastSaid: [String: Double] = [:]
    private var startTime: Double?
    private var lastHeading: Double?
    private var progressDegrees = 0.0
    private var lastTickDegrees = 0.0
    private var lastTickTime = 0.0
    private var announced = Set<Int>()

    init() {
        // play spoken cues even with the ring/silent switch on, mixed with other audio
        try? AVAudioSession.sharedInstance().setCategory(.playback, options: [.mixWithOthers, .duckOthers])
        try? AVAudioSession.sharedInstance().setActive(true)
    }

    func isInRange(_ d: Float) -> Bool { d.isFinite && d >= nearLimit && d <= farLimit }

    func begin(mode: Mode) {
        self.mode = mode
        active = true
        startTime = nil
        lastHeading = nil
        progressDegrees = 0
        lastTickDegrees = 0
        announced = []
        say(mode == .orbit ? "Recording. Walk slowly around, keep the face in the middle."
                           : "Recording. Turn slowly with the ticks.", key: "start", every: 0)
    }

    func finished() {
        active = false
        say("Stopped.", key: "stop", every: 0)
    }

    /// Called for every depth frame (capture queue). `time` in seconds.
    func update(distance: Float, validFraction: Float, motion: MotionSample?, time: Double) {
        guard active else { return }
        if startTime == nil { startTime = time }

        // distance band
        if !distance.isFinite || validFraction < 0.03 {
            buzz(key: "lost", every: 1.5, time: time)
            say("I can't see the head.", key: "lost-say", every: 4, time: time)
        } else if distance < nearLimit {
            say("Back", key: "near", every: 2, time: time)
        } else if distance > farLimit {
            say("Closer", key: "far", every: 2, time: time)
        }

        switch mode {
        case .orbit:
            guard let m = motion else { return }
            // heading of the camera's viewing direction projected onto the horizontal plane.
            // Robust with the phone upright (Euler yaw is not). Either quaternion convention gives
            // the same |change| for a rotation about the vertical.
            let fwd = m.quaternion.act(SIMD3<Double>(0, 0, 1))
            let heading = atan2(fwd.y, fwd.x) * 180 / .pi
            if let last = lastHeading {
                var d = heading - last
                if d > 180 { d -= 360 }
                if d < -180 { d += 360 }
                progressDegrees += abs(d)
            }
            lastHeading = heading
            let rate = simd_length(m.rotationRate) * 180 / .pi
            if rate > maxDegreesPerSecond { say("Slower", key: "fast", every: 2.5, time: time) }
            if progressDegrees - lastTickDegrees >= 10 {
                lastTickDegrees = progressDegrees
                haptic()
            }
            announce(progress: progressDegrees / 360.0, time: time)
        case .swivel:
            let elapsed = time - (startTime ?? time)
            if time - lastTickTime >= 1.0 {
                lastTickTime = time
                haptic()
            }
            announce(progress: elapsed / swivelSecondsPerTurn, time: time)
        }
    }

    /// progress in turns (1.0 = one full loop)
    private func announce(progress: Double, time: Double) {
        let quarter = Int(progress * 4)   // 1, 2, 3 = quarter marks; 4 = loop done
        guard quarter > 0, !announced.contains(quarter) else { return }
        announced.insert(quarter)
        let loop = (quarter - 1) / 4 + 1
        switch quarter % 4 {
        case 1: say("Quarter", key: "q\(quarter)", every: 0, time: time)
        case 2: say("Halfway", key: "q\(quarter)", every: 0, time: time)
        case 3: say("Three quarters", key: "q\(quarter)", every: 0, time: time)
        default:
            DispatchQueue.main.async { self.warn.notificationOccurred(.success) }
            if loop < loops {
                say(mode == .orbit
                    ? "Loop done. Now hold the phone higher, tilt it down at the top of the head, and go around again."
                    : "Loop done. Raise the phone above eye level, tilt it down, and turn once more.",
                    key: "loop\(loop)", every: 0, time: time)
            } else {
                say("All done. You can stop.", key: "done", every: 0, time: time)
            }
        }
    }

    private func say(_ text: String, key: String, every: Double, time: Double = CACurrentMediaTime()) {
        if every > 0, let last = lastSaid[key], time - last < every { return }
        lastSaid[key] = time
        DispatchQueue.main.async {
            if self.speech.isSpeaking, every > 0 { return }   // don't queue up nagging cues
            let u = AVSpeechUtterance(string: text)
            u.rate = 0.55
            self.speech.speak(u)
        }
    }

    /// UIKit feedback generators must be driven from the main thread.
    private func haptic() {
        DispatchQueue.main.async { self.tick.impactOccurred() }
    }

    private func buzz(key: String, every: Double, time: Double) {
        if let last = lastSaid[key], time - last < every { return }
        lastSaid[key] = time
        DispatchQueue.main.async { self.warn.notificationOccurred(.warning) }
    }
}
