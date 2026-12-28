import Foundation
import simd

/// Walking, running, turning and standing. The body moves where it is told; each foot either
/// stays put on the ground or swings to where the body will need it next, and the legs, hips,
/// spine and arms follow from that. Nothing is played back, so feet never slide.
struct Gait {
    struct Foot {
        var planted = true
        var place = V3.zero                      // of the ankle's ground point when flat
        var yaw: Float = 0
        var pitch: Float = 0                     // + heel up
        var ankle = V3.zero
        // While swinging:
        var from = V3.zero, fromYaw: Float = 0, fromPitch: Float = 0, lifted: Float = 0
    }

    var position = V3.zero                       // on the ground under the hips
    var heading: Float = 0
    private(set) var speed: Float = 0
    private(set) var phase: Float = 0            // left heel strikes at 0, right at 0.5
    private(set) var feet = [Foot(), Foot()]
    private(set) var pose = Posed()
    /// How the head must turn against the chest to look ahead: pitch, yaw, roll.
    private(set) var look = V3.zero
    private(set) var running: Float = 0
    /// Steps landed since the last call to `takeSteps`, for footfall sounds and tests.
    private var landings = 0
    private var stepping = false
    private var moving: Float = 0                // 0 standing, 1 walking
    private var turning: Float = 0               // rad/s
    private var lean: Float = 0, bank: Float = 0
    private var drop: Float = 0
    private var tight = [false, false]           // a planted foot about to be out of reach
    private var time: Float = 0

    static let walk: Float = 1.35, run: Float = 3.7
    private static let leg = Frame.thigh + Frame.shin

    init(position: V3 = .zero, heading: Float = 0) {
        self.position = position
        self.heading = heading
        for i in 0..<2 {
            feet[i].place = position + yawed(heading, V3(i == 0 ? 0.105 : -0.105, 0, i == 0 ? 0.02 : -0.02))
            feet[i].yaw = heading + (i == 0 ? 0.14 : -0.14)
            feet[i].ankle = feet[i].place + V3(0, Frame.ankle, 0)
        }
        solve(0)
    }

    private func yawed(_ a: Float, _ v: V3) -> V3 { V3(v.x * cosf(a) + v.z * sinf(a), v.y, v.z * cosf(a) - v.x * sinf(a)) }
    static func wrap(_ a: Float) -> Float { a - 2 * .pi * ((a / (2 * .pi)).rounded()) }

    private func duty(_ r: Float) -> Float { mix(0.62, 0.36, r) }
    private func rate(_ v: Float, _ r: Float) -> Float { mix(max(0.80, 0.82 * powf(max(v, 0.01), 0.5)), 1.12 + 0.075 * v, r) }

    /// Ankle position for a foot planted at `place`, rolling over its heel or ball.
    private func ankle(_ place: V3, _ yaw: Float, _ pitch: Float) -> V3 {
        let pivot = V3(0, 0, pitch > 0 ? Frame.ball : Frame.heel)
        return place + yawed(yaw, pivot + turn(axisX, pitch).act(V3(0, Frame.ankle, 0) - pivot))
    }

    mutating func takeSteps() -> Int { let n = landings; landings = 0; return n }

    /// `wish`: where to go on the ground (length 0...1), `fast` to run.
    mutating func step(_ dt: Float, wish: V3, fast: Bool) {
        time += dt
        let want = min(1, simd_length(wish))
        // Face the way we're going; slow down for sharp turns.
        var target: Float = 0, aim: Float = 0
        if want > 0.05 {
            let error = Self.wrap(atan2f(wish.x, wish.z) - heading)
            aim = max(-1, min(1, error * 2.2)) * mix(3.6, 4.6, running)
            target = want * (fast ? Self.run : Self.walk) * max(0.12, powf(max(0, cosf(min(abs(error), .pi) / 2)), 2.2))
        }
        turning += (aim - turning) * (1 - expf(-dt * 9))
        heading = Self.wrap(heading + turning * dt)
        let before = speed
        speed += max(-4.6 * dt, min(3.4 * dt, target - speed))
        let gain = dt > 0 ? (speed - before) / dt : 0
        running += (ramp(1.9, 2.7, speed) - running) * (1 - expf(-dt * 8))
        let ahead = yawed(heading, axisZ)
        position += ahead * speed * dt

        // Standing still, take steps only while the feet are out of place.
        let away = (0..<2).map { i -> Float in
            let home = position + yawed(heading, V3(i == 0 ? 0.105 : -0.105, 0, 0))
            let turned = abs(Self.wrap(feet[i].yaw - heading - (i == 0 ? 0.14 : -0.14)))
            return simd_distance(home, feet[i].place) / 0.10 + turned / 0.55
        }
        let go = speed > 0.06 || want > 0.05
        if !stepping, go || away.max()! > 1.15 {
            stepping = true
            // Lift the foot that is most out of place first.
            let left = away[0] >= away[1]
            phase = left ? duty(0) - 0.001 : fmodf(duty(0) + 0.499, 1)
        }
        moving += ((stepping ? 1 : 0) - moving) * (1 - expf(-dt * 10))
        let D = duty(running), f = rate(speed, running)
        if stepping {
            phase += f * dt
            if phase >= 1 { phase -= 1 }
            for i in 0..<2 {
                let p = fmodf(phase + (i == 0 ? 0 : 0.5), 1)
                if feet[i].planted {
                    if p >= D || tight[i] && canLift(i, p, D) {
                        // Settle instead of lifting once both feet are home.
                        if !go, speed < 0.05, away.max()! < 0.75, feet[1 - i].planted { stepping = false; break }
                        feet[i].planted = false
                        feet[i].from = feet[i].ankle; feet[i].fromYaw = feet[i].yaw; feet[i].fromPitch = feet[i].pitch; feet[i].lifted = p
                    }
                } else if p < feet[i].lifted - 0.05 {
                    let l = landing(i, 0, D, f)
                    feet[i].planted = true; feet[i].place = l.0; feet[i].yaw = l.1
                    landings += 1
                }
            }
        }
        for i in 0..<2 { place(i, D, f, dt) }

        lean += ((speed * 0.028 + gain * 0.022 + running * 0.05) - lean) * (1 - expf(-dt * 6))
        bank += (max(-0.16, min(0.16, turning * speed * 0.030)) - bank) * (1 - expf(-dt * 6))
        solve(dt)
    }

    /// A foot out of reach may leave the ground early, but walking keeps one foot down.
    private func canLift(_ i: Int, _ p: Float, _ D: Float) -> Bool { p > 0.5 * D && (feet[1 - i].planted || running > 0.25) }

    // Where foot i should come down if it lands `t` seconds from now.
    private func landing(_ i: Int, _ t: Float, _ D: Float, _ f: Float) -> (V3, Float) {
        let later = heading + turning * t * 0.8, mid = heading + turning * t * 0.4
        let hips = position + yawed(mid, axisZ) * speed * t
        let half: Float = mix(0.105, mix(0.062, 0.040, running), ramp(0.1, 0.9, speed))
        let reach = speed * D / f * mix(0.34, 0.33, running)
        let out: Float = mix(0.14, 0.07, ramp(0.1, 0.9, speed))
        return (hips + yawed(later, V3(i == 0 ? half : -half, 0, reach)), later + (i == 0 ? out : -out))
    }

    private static func strike(_ r: Float, _ v: Float) -> Float { mix(-0.34, -0.10, r) * ramp(0.2, 1.1, v) }

    private mutating func place(_ i: Int, _ D: Float, _ f: Float, _ dt: Float) {
        let p = fmodf(phase + (i == 0 ? 0 : 0.5), 1)
        var foot = feet[i]
        let first = Self.strike(running, speed), pace = ramp(0.1, 1.2, speed)
        if foot.planted {
            let s = min(1, p / D)
            let down = first * (1 - ramp(0, mix(0.17, 0.12, running), s))
            let push = mix(0.98, 1.05, running) * mix(0.35, 1, pace) * powf(max(0, (s - mix(0.52, 0.42, running)) / mix(0.48, 0.58, running)), 1.6)
            foot.pitch = stepping ? down + push : foot.pitch * expf(-dt * 12)
            foot.ankle = ankle(foot.place, foot.yaw, foot.pitch)
        } else {
            let u = max(0, min(1, (p - foot.lifted) / max(1e-3, 1 - foot.lifted)))
            let l = landing(i, (1 - u) * (1 - foot.lifted) / f, D, f)
            let end = ankle(l.0, l.1, first), go = mix(u, smoothstep(u), 0.86)
            foot.yaw = foot.fromYaw + Self.wrap(l.1 - foot.fromYaw) * smoothstep(u)
            // The toe trails after push-off, then lifts for the heel strike.
            let walkPitch = u < 0.72 ? mix(foot.fromPitch * (1 + 0.25 * sinf(.pi * min(1, u * 3.2))), -0.08, ramp(0.05, 0.62, u)) : mix(-0.08, first, ramp(0.72, 1, u))
            let runPitch = mix(mix(foot.fromPitch, 1.45, ramp(0, 0.34, u)), first, ramp(0.36, 0.92, u))
            foot.pitch = mix(walkPitch, runPitch, running)
            var a = mix(foot.from, end, go)
            let rise = mix(0.030 + 0.018 * pace, 0.30, running)
            // Early peak: the shank folds up behind before it swings through.
            a.y += rise * powf(sinf(.pi * powf(u, mix(0.72, 0.68, running))), mix(1.4, 1.6, running))
            // Keep the sole off the ground.
            let toe = a.y + turn(axisX, foot.pitch).act(V3(0, -Frame.ankle, 0.19)).y, heel = a.y + turn(axisX, foot.pitch).act(V3(0, -Frame.ankle, -0.075)).y
            let clear = 0.018 * sinf(.pi * u)
            a.y += max(0, clear - min(toe, heel))
            foot.ankle = a
        }
        feet[i] = foot
    }

    /// Two-bone leg: hip to ankle with the knee toward `pole`.
    private func bend(_ h: V3, _ a: V3, _ pole: V3) -> (simd_quatf, simd_quatf, V3, V3) {
        let l1 = Frame.thigh, l2 = Frame.shin
        var d = a - h
        let far = simd_length(d), L = min(far, (l1 + l2) * 0.9995)
        d /= far
        let c = (l1 * l1 + L * L - l2 * l2) / (2 * l1 * L), s = sqrtf(max(0, 1 - c * c))
        let side = simd_normalize(pole - d * simd_dot(pole, d))
        let knee = h + (d * c + side * s) * l1, end = h + d * L
        func basis(_ from: V3, _ to: V3, _ front: V3) -> simd_quatf {
            let y = simd_normalize(from - to), x = simd_normalize(simd_cross(y, front))
            return simd_quatf(simd_float3x3(columns: (x, y, simd_cross(x, y))))
        }
        return (basis(h, knee, side), basis(knee, end, side), knee, end)
    }
    private static let restThigh: simd_quatf = {
        let y = simd_normalize(Frame.hip - Frame.knee), x = simd_normalize(simd_cross(y, axisZ))
        return simd_quatf(simd_float3x3(columns: (x, y, simd_cross(x, y))))
    }()
    private static let restShin: simd_quatf = {
        let y = simd_normalize(Frame.knee - Frame.foot), x = simd_normalize(simd_cross(y, axisZ))
        return simd_quatf(simd_float3x3(columns: (x, y, simd_cross(x, y))))
    }()

    private mutating func solve(_ dt: Float) {
        var P = Posed()
        let w = 2 * Float.pi * phase, pace = min(1, speed / Self.walk) * moving, r = running
        let still = 1 - ramp(0.05, 0.6, speed)
        let sway = still * (0.6 * sinf(time * 0.52) + 0.4 * sinf(time * 0.31 + 1)), breath = sinf(time * 1.55)
        // Hips: forward with the leading leg, down on the free side, over the planted foot.
        let yaw = -mix(0.085, 0.15, r) * pace * cosf(w), list = mix(0.060, 0.050, r) * pace * sinf(w)
        let shift = mix(0.020, 0.012, r) * pace * sinf(w) + 0.014 * sway
        let bob = mix(-0.016 * cosf(2 * (w - 0.30)), -0.034 * cosf(2 * (w - 0.90)), r) * pace
        let base = turn(axisY, heading)
        let hipsQ = base * turn(axisZ, list - bank * 0.4 + 0.012 * sway) * turn(axisY, yaw) * turn(axisX, lean * 0.35)
        // Low enough that neither leg has to stretch.
        let feetMid = still * 0.5 * (simd_dot(feet[0].ankle + feet[1].ankle - 2 * position, yawed(heading, axisZ)))
        var hips = position + yawed(heading, V3(shift, 0, feetMid)) + V3(0, Frame.rest[0].y + 0.003 - 0.014 * pace - 0.035 * r + bob, 0)
        var over: Float = 0, lead: Float = 0, spare = SIMD2<Float>(1, 1)
        for i in 0..<2 {
            // A planted foot behind the body can come up on its toes; the one in front can't.
            let p = fmodf(phase + (i == 0 ? 0 : 0.5), 1), f = feet[i], s = f.planted && stepping ? ramp(0.40, 0.62, p / duty(r)) : 0
            let reach = s > 0 ? ankle(f.place, f.yaw, max(0, f.pitch) + 0.55 * s) : f.ankle
            let h = hips + hipsQ.act(V3(i == 0 ? Frame.hip.x : -Frame.hip.x, Frame.hip.y - Frame.rest[0].y, 0)), a = reach
            let flat = hypotf(h.x - a.x, h.z - a.z), L = Self.leg * 0.996
            let top = a.y + sqrtf(max(0.01, L * L - flat * flat))
            let e = (h.y - top) / 0.005
            // A foot in the air only matters once it is about to land.
            let care = f.planted ? 1 : ramp(0.50, 0.90, (p - f.lifted) / max(1e-3, 1 - f.lifted))
            let more = 0.005 * (e > 20 ? e : log1pf(expf(e))) * care
            over += more
            if s < 0.01 { lead = max(lead, more) } else {
                // Even on tiptoe it only reaches so far; then it has to leave the ground.
                let t = ankle(f.place, f.yaw, 1.15), d = hypotf(h.x - t.x, h.z - t.z) + 1.5 * speed * dt
                spare[i] = t.y + sqrtf(max(0.01, L * L - d * d)) - h.y
                // One that can't leave yet takes the hips down with it.
                if !canLift(i, p, duty(r)) { lead = max(lead, 0.002 - spare[i]) }
            }
        }
        drop += (over - drop) * (dt > 0 ? 1 - expf(-dt * 28) : 1)
        let down = max(drop, lead - 0.001)
        hips.y -= down
        drop = down                              // so letting go is smooth
        for i in 0..<2 { tight[i] = spare[i] + down < 0.002 }
        P[.hips] = (hipsQ, hips)

        // Spine: shoulders turn against the hips, stay level, lean into the pace.
        let twist = -yaw * 1.75, lift = 0.010 * breath * (1 - 0.6 * pace)
        P.attach(.spine, turn(axisX, lean * 0.35 - 0.01) * turn(axisY, twist * 0.5) * turn(axisZ, -list * 0.6 + bank * 0.7 - 0.008 * sway))
        P.attach(.chest, turn(axisX, lean * 0.30 - lift) * turn(axisY, twist * 0.5) * turn(axisZ, -list * 0.55 + bank * 0.7 - 0.012 * sway))

        for (i, s) in [Float(1), -1].enumerated() {
            let clav = i == 0 ? Joint.clavicleL : .clavicleR, arm = i == 0 ? Joint.armL : .armR
            let fore = i == 0 ? Joint.foreL : .foreR, hand = i == 0 ? Joint.handL : .handR, fingers = i == 0 ? Joint.fingersL : .fingersR
            // Each arm swings with the opposite leg, a little late.
            let swing = -s * cosf(w - 0.25), late = -s * cosf(w - 0.65)
            let forward = mix(0.02 + 0.28 * pace * swing, -0.20 + 0.58 * swing, r) + 0.02 * still * sinf(time * 0.7 + s)
            let out: Float = mix(0.135, 0.26, r) + 0.02 * still * sinf(time * 0.43 + s * 2)
            let elbow = mix(0.20 + pace * (0.10 + 0.14 * late), 1.45 + 0.22 * late, r) + 0.02 * still * sinf(time * 0.6 - s)
            P.attach(clav, turn(axisZ, s * (0.012 * breath + 0.02 * r)) * turn(axisY, -s * 0.10 * forward))
            let u = V3(s * Frame.arm.x, Frame.arm.y, 0), down = -s * (.pi / 6 - out)
            // Swing in the plane of walking, whatever the chest does.
            let twistIn = -s * mix(0.10 + 0.10 * max(0, forward), 0.12 + 0.15 * max(0, forward), r)
            P.attach(arm, turn(axisX, -forward - lean * 0.6) * turn(axisY, twistIn) * turn(axisZ, down))
            let inward: Float = mix(0.10, 0.16, r), toward = V3(-s * sinf(inward), 0, cosf(inward))
            P.attach(fore, turn(simd_normalize(simd_cross(u, toward)), elbow))
            let back = V3(s * 0.8660254, 0.5, 0)
            P.attach(hand, turn(simd_cross(u, -back), 0.10 + 0.06 * late * pace) * turn(back, s * 0.05 * swing * pace))
            P.attach(fingers, turn(simd_normalize(simd_cross(u, -back)), mix(0.10, 1.05, r) + 0.03 * sinf(time * 0.8 + s)))
        }

        for i in 0..<2 {
            let thigh = i == 0 ? Joint.thighL : .thighR, shin = i == 0 ? Joint.shinL : .shinR, footJ = i == 0 ? Joint.footL : .footR, toe = i == 0 ? Joint.toeL : .toeR
            P.attach(thigh, simd_quatf(ix: 0, iy: 0, iz: 0, r: 1))
            var foot = feet[i]
            let h = P[thigh].p
            // A leg that can't reach lifts its heel further.
            if foot.planted {
                var tries = 0
                while simd_distance(h, foot.ankle) > Self.leg * 0.997, foot.pitch < 1.25, foot.pitch >= -0.02, tries < 84 {
                    foot.pitch = max(0, foot.pitch) + 0.015
                    foot.ankle = ankle(foot.place, foot.yaw, foot.pitch)
                    tries += 1
                }
                feet[i].pitch = foot.pitch; feet[i].ankle = foot.ankle
            }
            let mid = heading + Self.wrap(foot.yaw - heading) * 0.6
            let (a, b, knee, end) = bend(h, foot.ankle, yawed(mid, V3(0, 0.12, 1)))
            P[thigh] = (a * Self.restThigh.inverse, h)
            P[shin] = (b * Self.restShin.inverse, knee)
            P[footJ] = (turn(axisY, foot.yaw) * turn(axisX, foot.pitch), end)
            // Toes stay flat on the ground while the heel rises.
            P.attach(toe, turn(axisX, foot.planted ? -max(0, foot.pitch) * 0.95 : -max(0, foot.pitch) * 0.35 * (1 - r) - 0.05))
        }
        pose = P

        // Keep the face level and looking where we're going.
        let c = base.inverse * P[.chest].q, f = c.act(axisZ), u = c.act(axisY)
        let aim = max(-0.35, min(0.35, turning * 0.16)) - atan2f(f.x, f.z)
        look = V3(-asinf(max(-1, min(1, -f.y))) * 0.9 + 0.05, aim * 0.9, atan2f(u.x, u.y) * 0.8)
    }
}
