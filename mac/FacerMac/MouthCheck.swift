import SceneKit
import ImageIO
import UniformTypeIdentifiers

/// Headless check of the mouth rig: `Facer --mouth-check SCAN OUT [AUDIO [SECONDS]]` fits the rig
/// to a scan, renders a set of mouth poses to PNG files and, given audio, a talking video.
enum MouthCheck {
    static func runIfRequested() {
        let args = CommandLine.arguments
        guard let i = args.firstIndex(of: "--mouth-check"), args.count > i + 2 else { return }
        let scan = URL(fileURLWithPath: args[i + 1]), out = URL(fileURLWithPath: args[i + 2])
        let audio = args.count > i + 3 && !args[i + 3].hasPrefix("--") ? URL(fileURLWithPath: args[i + 3]) : nil
        let seconds = args.count > i + 4 ? Double(args[i + 4]) ?? 20 : 20
        do {
            try run(scan: scan, out: out, audio: audio, seconds: seconds)
            exit(0)
        } catch {
            print("mouth-check failed: \(error)")
            exit(1)
        }
    }

    static func time<T>(_ label: String, _ body: () throws -> T) rethrows -> T {
        let t = CFAbsoluteTimeGetCurrent()
        let r = try body()
        print(String(format: "%@: %.2f s", label, CFAbsoluteTimeGetCurrent() - t))
        return r
    }

    static func write(_ image: CGImage, _ url: URL) {
        guard let d = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else { return }
        CGImageDestinationAddImage(d, image, nil)
        CGImageDestinationFinalize(d)
    }

    static func aim(_ scene: ModelScene, _ rig: FaceRig, azimuth: Float, distance: Float, fov: CGFloat,
                    lift: Float = 10, elevation: Float = 0) {
        let target = rig.world(SIMD3(rig.mouth.x, rig.seam.y(rig.mouth.x) + lift, 0))
        let up = scene.up, front = rig.axes.columns.2
        let a = azimuth * .pi / 180, e = elevation * .pi / 180
        var dir = simd_quatf(angle: a, axis: up).act(front)
        dir = simd_normalize(cos(e) * dir + sin(e) * up)
        let eye = target + dir * distance
        let back = simd_normalize(eye - target)
        let right = simd_normalize(simd_cross(up, back))
        scene.cameraNode.simdPosition = eye
        scene.cameraNode.simdOrientation = simd_quatf(simd_float3x3(columns: (right, simd_cross(back, right), back)))
        scene.cameraNode.camera?.fieldOfView = fov
        scene.cameraNode.camera?.zNear = 0.01
    }

    static func run(scan: URL, out: URL, audio: URL?, seconds: Double) throws {
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        guard let (mesh, _) = time("load mesh", { ModelStore.load(scan) }) else { throw FusionError.message("no model") }
        print("mesh: \(mesh.vertices.count) vertices, \(mesh.faces.count) triangles, normals \(mesh.normals != nil)")
        let photo = try time("load colour") { try PhotoPaint.surface(mesh, scan: scan) { _ in } }
        let up = SIMD3<Float>(simd_normalize(mesh.up))
        let axis = SIMD3<Float>(0, 0, -1)
        let front = simd_normalize(axis - up * simd_dot(axis, up))
        guard let rig = try time("fit face", { try FaceRig.fit(mesh: mesh, photo: photo, front: front) }) else {
            throw FusionError.message("face fit failed")
        }
        print(String(format: "rig: mouth (%.1f, %.1f) half %.1f cut %.1f…%.1f, scale %.4f",
                     rig.mouth.x, rig.mouth.y, rig.halfWidth, rig.cutLo, rig.cutHi, rig.scale * 1000))
        print("seam: " + stride(from: rig.cutLo, through: rig.cutHi, by: 6).map { String(format: "(%.0f %.1f %.1f)", $0, rig.seam.y($0), rig.seam.z($0)) }.joined(separator: " "))
        if CommandLine.arguments.contains("--features") {
            let sc = ModelScene(mesh: mesh)
            sc.showPhoto(photo)
            for (n, c, h) in [("face", SIMD2<Float>(0, -20), Float(105)), ("lips", rig.mouth, 38), ("eyeL", SIMD2(31.5, 0), 22), ("eyeR", SIMD2(-31.5, 0), 22)] {
                guard let v = Closeup(sc, origin: rig.origin, axes: rig.axes, scale: rig.scale, center: c, half: h, size: 1400) else { continue }
                write(v.image, out.appendingPathComponent("feature-\(n).png"))
                if n == "face" { for (k, p) in v.landmarks().sorted(by: { $0.key < $1.key }) { print(k, p.map { String(format: "(%.1f,%.1f)", $0.x, $0.y) }.joined(separator: " ")) } }
            }
            return
        }
        print("eyes: " + rig.eyes.map { String(format: "centre (%.1f, %.1f, %.1f) iris %.1f, lids x %.1f…%.1f", $0.center.x, $0.center.y, $0.center.z, $0.iris, $0.x0, $0.x1) }.joined(separator: "; "))
        guard let rigged = time("cut lips and eyes", { RigMesh.build(mesh, rig: rig) }) else { throw FusionError.message("cut failed") }
        print("cut: \(rigged.pairs.count) lip pairs, \(rigged.mesh.vertices.count - rigged.addedStart) added vertices")
        let field = time("weights") { FaceField(rig: rig, rigged: rigged) }
        print("moving vertices: \(field.activeCount)")
        let scene = ModelScene(mesh: rigged.mesh)
        scene.showPhoto(rigged.remap(photo))
        guard let puppet = time("puppet", { Puppet(field, model: scene) }) else { throw FusionError.message("no GPU") }
        puppet.rebind(.lit)
        _ = time("20 poses") { for k in 0..<20 { var s = Performer.still(.aa); s.blink.x = Float(k) / 20; puppet.apply(s) } }
        let renderer = SCNRenderer(device: MTLCreateSystemDefaultDevice(), options: nil)
        renderer.scene = scene.scene
        renderer.pointOfView = scene.cameraNode
        var clock = 0.0
        func shot(_ size: Int) -> CGImage? {
            clock += 1.0 / 30
            return renderer.snapshot(atTime: clock, with: CGSize(width: size, height: size), antialiasingMode: .multisampling4X)
                .cgImage(forProposedRect: nil, context: nil, hints: nil)
        }
        func option(_ name: String) -> String? {
            CommandLine.arguments.firstIndex(of: name).flatMap { CommandLine.arguments.count > $0 + 1 ? CommandLine.arguments[$0 + 1] : nil }
        }
        if audio == nil || option("--poses") != nil {
            // Green backdrop: any hole shows up green.
            scene.scene.background.contents = CGColor(red: 0.1, green: 0.75, blue: 0.2, alpha: 1)
            var poses: [(String, FaceState)] = [("00-rest", FaceState())]
            for v in SpeechTrack.Viseme.allCases where v != .sil { poses.append((String(format: "%02d-%@", v.rawValue, String(describing: v)), Performer.still(v))) }
            var s = FaceState(); s.blink = [0.5, 0.5]; poses.append(("20-half", s))
            s.blink = [1, 1]; poses.append(("21-shut", s))
            s = FaceState(); s.gaze = [0.3, 0]; poses.append(("22-left", s))
            s.gaze = [0, -0.3]; poses.append(("23-down", s))
            s = Performer.still(.aa); s.head = [0.12, 0.2, 0.08]; poses.append(("24-turn", s))
            s = FaceState(); s.handles = Expression.delight.handles(); poses.append(("25-delight", s))
            s.handles = Expression.surprised.handles(); poses.append(("26-surprised", s))
            let only = option("--poses").map { $0.split(separator: ",").map(String.init) }
            for (name, state) in poses where only == nil || only! == ["all"] || only!.contains(where: { name.hasPrefix($0) }) {
                puppet.apply(state)
                for (view, az, el, dist, fov, lift) in [("mouth", Float(0), Float(0), Float(0.42), CGFloat(13), Float(0)), ("three", 38, 0, 0.42, 15, 5),
                                                        ("eyes", 0, 0, 0.42, 14, 70), ("face", 14, 2, 0.6, 24, 30)] {
                    aim(scene, rig, azimuth: az, distance: dist, fov: fov, lift: lift, elevation: el)
                    if let img = shot(700) { write(img, out.appendingPathComponent("\(name)-\(view).png")) }
                }
            }
        }
        guard let audio else { return }
        let track = try time("analyse audio") { try SpeechTrack.analyze(audio) }
        var csv = "t,level," + SpeechTrack.Viseme.allCases.map { "\($0)" }.joined(separator: ",") + "\n"
        for i in 0..<track.frames {
            csv += String(format: "%.2f,%.3f,", Double(i) / SpeechTrack.rate, track.level[i])
                + (0..<SpeechTrack.count).map { String(format: "%.3f", track.shapes[i * SpeechTrack.count + $0]) }.joined(separator: ",") + "\n"
        }
        try csv.write(to: out.appendingPathComponent("track.csv"), atomically: true, encoding: .utf8)
        let performer = Performer(track)
        let frames = out.appendingPathComponent("frames")
        try? FileManager.default.removeItem(at: frames)
        try FileManager.default.createDirectory(at: frames, withIntermediateDirectories: true)
        let fps = 30.0
        let count = Int(min(seconds, track.duration) * fps)
        scene.scene.background.contents = OrbitView.backdropImage
        aim(scene, rig, azimuth: 10, distance: 0.62, fov: 27, lift: 32, elevation: 2)
        time("render \(count) frames") {
            for k in 0..<count {
                autoreleasepool {
                    puppet.apply(performer.state(at: Double(k) / fps))
                    if let cg = shot(900) { write(cg, frames.appendingPathComponent(String(format: "%05d.png", k))) }
                }
            }
        }
        let video = out.appendingPathComponent("talk.mp4")
        let ffmpeg = Process()
        ffmpeg.executableURL = URL(fileURLWithPath: "/opt/homebrew/bin/ffmpeg")
        ffmpeg.arguments = ["-y", "-loglevel", "error", "-framerate", "30", "-i", frames.path + "/%05d.png",
                            "-i", audio.path, "-t", String(Double(count) / fps), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-shortest", video.path]
        try ffmpeg.run()
        ffmpeg.waitUntilExit()
        print("video: \(video.path) (\(ffmpeg.terminationStatus))")
    }
}
