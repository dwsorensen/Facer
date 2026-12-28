import AppKit
import SceneKit
import simd

/// Headless check of the walking character:
/// `Facer --walk-check SCAN OUT [stills] [gait] [walk] [run] [video]` renders pictures and measures the steps.
enum WalkCheck {
    static func runIfRequested() {
        let args = CommandLine.arguments
        guard let i = args.firstIndex(of: "--walk-check"), args.count > i + 2 else { return }
        do { try run(URL(fileURLWithPath: args[i + 1]), URL(fileURLWithPath: args[i + 2]), Set(args.dropFirst(i + 3))); exit(0) }
        catch { print("walk-check failed: \(error)"); exit(1) }
    }

    static func load(_ scan: URL) throws -> (Portrait, Puppet) {
        guard let (mesh, _) = ModelStore.load(scan) else { throw FusionError.message("no model") }
        let photo = try PhotoPaint.surface(mesh, scan: scan) { _ in }
        let p = Portrait(mesh: mesh)
        guard let rig = try FaceRig.fit(mesh: mesh, photo: photo, front: p.front), let rigged = RigMesh.build(mesh, rig: rig) else { throw FusionError.message("no face") }
        let field = FaceField(rig: rig, rigged: rigged)
        p.model?.update(mesh: rigged.mesh)
        p.photo = rigged.remap(photo)
        guard let puppet = Puppet(field, model: p.model!) else { throw FusionError.message("no GPU") }
        p.puppet = puppet
        p.display(.character)
        return (p, puppet)
    }

    static func run(_ scan: URL, _ out: URL, _ parts: Set<String>) throws {
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        if parts.contains("gait") { measure() }
        guard !parts.isDisjoint(with: ["lit", "stills", "walk", "run", "video", "speed"]) else { return }
        let (p, puppet) = try load(scan)
        guard let photo = p.photo, let stage = MouthCheck.time("build body", { () -> Stage? in
            let bust = Bust(mesh: puppet.skinMesh, colors: photo.colors, rig: puppet.field.rig)
            guard bust.usable else { return nil }
            return Stage(portrait: p, puppet: puppet, bust: bust, garments: Garments(bust: bust))
        }) else { throw FusionError.message("no body") }
        print(stage.bust.summary)
        print("body: \(stage.body.garments.points.count) vertices, \(stage.body.garments.faces.count) triangles")
        p.scene.background.contents = OrbitView.backdropImage
        let r = SCNRenderer(device: MTLCreateSystemDefaultDevice(), options: nil)
        r.scene = p.scene
        r.pointOfView = p.camera
        var clock = 0.0
        func shot(_ w: Int, _ h: Int) -> CGImage? {
            clock += 1.0 / 60
            return r.snapshot(atTime: clock, with: CGSize(width: w, height: h), antialiasingMode: .multisampling4X).cgImage(forProposedRect: nil, context: nil, hints: nil)
        }
        func save(_ name: String, _ w: Int = 640, _ h: Int = 960) { if let i = shot(w, h) { MouthCheck.write(i, out.appendingPathComponent(name + ".png")) } }
        let dt: Float = 1 / 60
        if parts.contains("stills") {
            for _ in 0..<60 { stage.step(dt, wish: .zero, fast: false) }
            for (n, y, pi, d, h, f) in [("full-front", Float(0.0), Float(0.03), Float(3.4), Float(0.93), CGFloat(36)), ("full-quarter", 0.7, 0.08, 3.4, 0.93, 36), ("full-side", 1.57, 0.03, 3.4, 0.93, 36), ("full-back", 3.14, 0.08, 3.4, 0.93, 36),
                                        ("neck-front", 0.0, 0.05, 1.3, 1.52, 32), ("neck-left", 1.2, 0.12, 1.3, 1.50, 32), ("neck-back", 3.0, 0.25, 1.3, 1.48, 32), ("neck-right", -1.1, 0.12, 1.3, 1.50, 32),
                                        ("hand", 0.9, 0.0, 0.9, 0.82, 24), ("feet", 0.7, 0.25, 1.3, 0.12, 30), ("torso", 0.35, 0.05, 1.6, 1.15, 34), ("legs", 0.4, 0.05, 1.8, 0.45, 34)] {
                stage.yaw = y; stage.pitch = pi; stage.distance = d
                stage.aim(height: h, fov: f)
                save(n, 640, 800)
            }
        }
        if parts.contains("lit") {
            for _ in 0..<30 { stage.step(dt, wish: .zero, fast: false) }
            stage.yaw = 0.5; stage.pitch = 0.35; stage.distance = 3.4; stage.aim(height: 0.8)
            save("lit" + (ProcessInfo.processInfo.environment["TAG"] ?? ""), 480, 560)
        }
        for (name, fast) in [("walk", false), ("run", true)] where parts.contains(name) {
            for _ in 0..<150 { stage.step(dt, wish: axisZ, fast: fast) }
            var next: Float = 0
            var taken = 0, guardrail = 0
            while stage.gait.phase > 0.02, guardrail < 400 { stage.step(1 / 240, wish: axisZ, fast: fast); guardrail += 1 }
            while taken < 8, guardrail < 1200 {
                if stage.gait.phase >= next, stage.gait.phase < next + 0.1 {
                    for (v, y) in [("side", Float(1.57)), ("front", 0.35)] {
                        stage.yaw = y; stage.pitch = 0.04; stage.distance = 3.4
                        stage.aim(height: 0.93)
                        save("\(name)-\(v)-\(taken)", 400, 720)
                    }
                    taken += 1; next += 0.125
                }
                stage.step(1 / 240, wish: axisZ, fast: fast)
                guardrail += 1
            }
        }
        if parts.contains("speed") {
            var s = 0.0
            for _ in 0..<120 { let t = CFAbsoluteTimeGetCurrent(); stage.step(dt, wish: axisZ, fast: false); s += CFAbsoluteTimeGetCurrent() - t }
            print(String(format: "step: %.2f ms", s / 120 * 1000))
            let t = CFAbsoluteTimeGetCurrent()
            for _ in 0..<30 { _ = shot(1600, 1000) }
            print(String(format: "frame 1600x1000 incl. readback: %.1f ms", (CFAbsoluteTimeGetCurrent() - t) / 30 * 1000))
        }
        if parts.contains("video") { try film(stage, puppet, out, shot) }
    }

    /// A stroll: stand, walk toward the camera, turn, run round, stop.
    static func film(_ stage: Stage, _ puppet: Puppet, _ out: URL, _ shot: (Int, Int) -> CGImage?) throws {
        let frames = out.appendingPathComponent("frames")
        try? FileManager.default.removeItem(at: frames)
        try FileManager.default.createDirectory(at: frames, withIntermediateDirectories: true)
        let face = Performer(idle: 60)
        stage.yaw = 0.35; stage.pitch = 0.10; stage.distance = 4.0
        var k = 0
        let writer = DispatchQueue(label: "png", attributes: .concurrent), group = DispatchGroup(), room = DispatchSemaphore(value: 8)
        for i in 0..<(60 * 17) {
            let t = Float(i) / 60
            var wish = V3.zero, fast = false
            switch t {
            case ..<1.5: break
            case ..<5: wish = axisZ
            case ..<8: let a = (t - 5) * 1.05; wish = V3(sinf(a), 0, cosf(a))
            case ..<13: let a = 3.15 + (t - 8) * 1.1; wish = V3(sinf(a), 0, cosf(a)); fast = true
            case ..<14.5: wish = axisZ
            default: break
            }
            stage.yaw = 0.35 + 0.35 * t / 4
            puppet.apply(face.state(at: Double(t)))
            stage.step(1 / 60, wish: wish, fast: fast)
            guard i % 2 == 0 else { continue }
            autoreleasepool {
                if let img = shot(960, 720) {
                    let url = frames.appendingPathComponent(String(format: "%05d.png", k))
                    room.wait()
                    writer.async(group: group) { MouthCheck.write(img, url); room.signal() }
                    k += 1
                }
            }
        }
        group.wait()
        let ff = Process()
        ff.executableURL = URL(fileURLWithPath: "/opt/homebrew/bin/ffmpeg")
        ff.arguments = ["-y", "-loglevel", "error", "-framerate", "30", "-i", frames.path + "/%05d.png", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", out.appendingPathComponent("walk.mp4").path]
        try ff.run(); ff.waitUntilExit()
        print("video: \(k) frames")
    }

    /// Numbers a gait lab would check, without drawing anything.
    static func measure() {
        let dt: Float = 1 / 120
        func knee(_ p: Posed, _ l: Bool) -> Float {
            let a = p[l ? .thighL : .thighR].p, b = p[l ? .shinL : .shinR].p, c = p[l ? .footL : .footR].p
            return acosf(max(-1, min(1, simd_dot(simd_normalize(b - a), simd_normalize(c - b))))) * 180 / .pi
        }
        for hz in [120, 60, 30] as [Float] { for (name, fast) in [("walk", false), ("run", true)] {
            let dt = 1 / hz
            var g = Gait()
            for _ in 0..<360 { g.step(dt, wish: axisZ, fast: fast) }
            _ = g.takeSteps()
            var knees = [[Float]](repeating: [], count: 20), lo = Float.infinity, hi = -lo, slip: Float = 0, deep: Float = 0, stretch: Float = 0, jerk: Float = 0
            var last = g, n = 0, when: Float = 0
            let start = g.position
            var v0 = V3.zero
            while n < 1200 {
                last = g
                g.step(dt, wish: axisZ, fast: fast); n += 1
                knees[min(19, Int(g.phase * 20))].append(knee(g.pose, true))
                let h = g.pose[.hips].p
                lo = min(lo, h.y); hi = max(hi, h.y)
                let v = (h - last.pose[.hips].p) / dt
                if n > 2, abs(v.y - v0.y) / dt > jerk { jerk = abs(v.y - v0.y) / dt; when = g.phase }
                v0 = v
                for (i, f) in [Joint.footL, .footR].enumerated() {
                    // The planted contact point must not move, nor sink.
                    let m = g.pose.matrix(f), m0 = last.pose.matrix(f), x = (i == 0 ? 1 : -1) * Frame.foot.x
                    for z in [g.feet[i].pitch > 0 ? Frame.ball : Frame.heel] {
                        let q = SIMD4(x, 0, Frame.foot.z + z, 1), a = m * q, b = m0 * q
                        deep = min(deep, a.y)
                        if g.feet[i].planted, last.feet[i].planted, (g.feet[i].pitch > 0) == (last.feet[i].pitch > 0) { slip = max(slip, simd_length(simd_make_float3(a - b)) / dt) }
                    }
                    if g.feet[i].planted { stretch = max(stretch, simd_distance(g.pose[f].p, g.feet[i].ankle)) }
                }
            }
            let steps = g.takeSteps(), secs = Float(n) * dt
            print(String(format: "%@ at %.0f/s: %.2f m/s, %.0f steps/min, stride %.2f m, hips rise %.1f cm, contact slip max %.3f m/s, sole lowest %.1f mm, ankle miss %.1f mm, hip accel max %.1f m/s² at phase %.3f", name, hz,
                         simd_distance(g.position, start) / secs, Float(steps) / secs * 60, simd_distance(g.position, start) / Float(steps) * 2, (hi - lo) * 100, slip, deep * 1000, stretch * 1000, jerk, when))
            if hz == 120 { print("  left knee bend by 5% of the cycle: " + knees.map { $0.isEmpty ? "-" : String(format: "%.0f", $0.reduce(0, +) / Float($0.count)) }.joined(separator: " ")) }
        } }
        // Start, stop, turn on the spot, reverse: feet must end planted near home.
        var g = Gait(), worst: Float = 0, miss: Float = 0
        for (secs, wish, fast) in [(1.0, V3.zero, false), (2.0, axisX, false), (1.5, .zero, false), (2.0, -axisX, false), (0.4, axisZ, true), (1.5, .zero, false), (3.0, V3(0.7, 0, -0.7), true), (2.5, .zero, false)] as [(Double, V3, Bool)] {
            for _ in 0..<Int(secs * 120) {
                let old = g.pose
                g.step(dt, wish: wish, fast: fast)
                for f in [Joint.footL, .footR, .handL, .handR, .chest] {
                    let v = simd_distance(g.pose[f].p, old[f].p) / dt
                    if v > 12 { print(String(format: "    pop: %@ %.0f m/s at speed %.2f phase %.3f running %.2f, planted ", "\(f)", v, g.speed, g.phase, g.running), g.feet.map(\.planted)) }
                    worst = max(worst, v)
                }
                for (i, f) in [Joint.footL, .footR].enumerated() where g.feet[i].planted {
                    let m = simd_distance(g.pose[f].p, g.feet[i].ankle)
                    if m > 0.004 { print(String(format: "    miss: %@ %.0f mm at speed %.2f heading %.0f° phase %.3f running %.2f pitch %.2f", "\(f)", m * 1000, g.speed, g.heading * 180 / .pi, g.phase, g.running, g.feet[i].pitch)) }
                    miss = max(miss, m)
                }
            }
            print(String(format: "  after %@ for %.1f s: speed %.2f, heading %.0f°, feet planted %@ %@, apart %.2f m", simd_length(wish) > 0 ? "moving" : "standing", secs, g.speed, g.heading * 180 / .pi,
                         g.feet[0].planted ? "yes" : "no", g.feet[1].planted ? "yes" : "no", simd_distance(g.feet[0].place, g.feet[1].place)))
        }
        print(String(format: "  fastest joint %.1f m/s, worst ankle miss %.0f mm", worst, miss * 1000))
    }

    /// `Facer --walk-app-check SCAN OUT [AUDIO]`: the real window, driven by key events. The scan must be in the last opened folder.
    @MainActor static func appCheck(_ library: Library) {
        let args = CommandLine.arguments
        guard let i = args.firstIndex(of: "--walk-app-check"), args.count > i + 2 else { return }
        let scan = args[i + 1], out = URL(fileURLWithPath: args[i + 2]), audio = args.count > i + 3 ? URL(fileURLWithPath: args[i + 3]) : nil
        try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        setvbuf(stdout, nil, _IOLBF, 0)
        print("window open")
        var failed = 0
        func check(_ ok: Bool, _ what: String) { print((ok ? "ok    " : "FAIL  ") + what); if !ok { failed += 1 } }
        func wait(_ seconds: Double, until done: () -> Bool) async -> Bool {
            let end = CACurrentMediaTime() + seconds
            while CACurrentMediaTime() < end { if done() { return true }; try? await Task.sleep(for: .milliseconds(20)) }
            return done()
        }
        Task { @MainActor in
            let t0 = CACurrentMediaTime()
            guard await wait(25, until: { !library.scans.isEmpty }), let item = library.scans.first(where: { $0.id.path == scan }) else {
                print("FAIL  scan not listed: \(library.scans.count) scans in \(library.folder?.path ?? "no folder"), \(library.error ?? "no error")"); exit(1)
            }
            print(String(format: "      %d scans listed after %.1f s", library.scans.count, CACurrentMediaTime() - t0))
            library.selected = item.id
            guard await wait(20, until: { Walker.latest?.viewer?.scan.id == item.id && Walker.latest?.viewer?.portrait?.mesh != nil && Walker.latest?.viewer?.message == nil }),
                  let walker = Walker.latest, let viewer = walker.viewer, let window = viewer.canvas.window else { print("FAIL  scan did not load"); exit(1) }
            func shot(_ name: String) {
                if let c = viewer.canvas.snapshot().cgImage(forProposedRect: nil, context: nil, hints: nil) { MouthCheck.write(c, out.appendingPathComponent("app-\(name).png")) }
            }
            func press(_ code: UInt16, _ down: Bool, _ flags: NSEvent.ModifierFlags = []) {
                if let e = NSEvent.keyEvent(with: down ? .keyDown : .keyUp, location: .zero, modifierFlags: flags, timestamp: ProcessInfo.processInfo.systemUptime,
                                            windowNumber: window.windowNumber, context: nil, characters: "s", charactersIgnoringModifiers: "s", isARepeat: false, keyCode: code) { NSApp.postEvent(e, atStart: false) }
            }
            shot("before")
            let pose = viewer.portrait!.camera.simdTransform
            var t = CACurrentMediaTime()
            walker.start()
            check(await wait(30, until: { walker.on }), String(format: "walking starts (%.2f s)", CACurrentMediaTime() - t))
            guard let stage = walker.stage else { exit(1) }
            _ = await wait(1, until: { false })
            shot("standing")
            if let v = window.contentView, let r = v.bitmapImageRepForCachingDisplay(in: v.bounds) {
                v.cacheDisplay(in: v.bounds, to: r)
                if let c = r.cgImage { MouthCheck.write(c, out.appendingPathComponent("app-window.png")) }
            }
            var from = stage.gait.position
            let ticks = walker.ticks
            press(1, true)
            _ = await wait(2, until: { false })
            let went = simd_distance(stage.gait.position, from)
            check(went > 1.8 && went < 2.9, String(format: "S for 2 s walks %.2f m at %.2f m/s", went, stage.gait.speed))
            print(String(format: "      %.0f updates/s", Double(walker.ticks - ticks) / 2))
            shot("walking")
            press(2, true, .shift)
            _ = await wait(2, until: { false })
            check(stage.gait.speed > 3, String(format: "Shift runs at %.2f m/s, heading %.0f°", stage.gait.speed, stage.gait.heading * 180 / .pi))
            shot("running")
            press(1, false); press(2, false)
            check(await wait(2.5, until: { stage.gait.speed == 0 && stage.gait.feet.allSatisfy(\.planted) }), "stops on both feet when the keys are let go")
            if let audio {
                viewer.actor.loadSong(audio, vocals: nil)
                check(await wait(15, until: { viewer.actor.singing }), "speech plays while walking")
                from = stage.gait.position
                press(13, true)
                let there = await wait(4, until: { simd_distance(stage.gait.position, from) > 0.8 || !viewer.actor.singing })
                check(there && viewer.actor.singing && walker.on, String(format: "walks while talking (%.2f m)", simd_distance(stage.gait.position, from)))
                shot("talking")
                press(13, false)
                viewer.actor.stopSinging(restore: true)
            }
            walker.stop()
            _ = await wait(0.6, until: { false })
            let camera = viewer.portrait!.camera.simdTransform
            check(!walker.on && viewer.canvas.stage == nil && viewer.portrait!.puppet!.place == matrix_identity_float4x4
                  && viewer.portrait!.model!.node.parent === viewer.portrait!.scene.rootNode && simd_distance(camera.columns.3, pose.columns.3) < 1e-4, "stopping puts the bust and camera back")
            shot("after")
            t = CACurrentMediaTime()
            walker.start()
            check(await wait(10, until: { walker.on }), String(format: "starts again (%.2f s)", CACurrentMediaTime() - t))
            viewer.setMode(.clay)
            check(!walker.on, "choosing Clay ends the walk")
            _ = await wait(0.3, until: { false })
            shot("clay")
            print(failed == 0 ? "all passed" : "\(failed) failed")
            exit(failed == 0 ? 0 : 1)
        }
    }
}
