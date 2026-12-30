// facerfuse: run the app's Metal fusion on the Mac, for checking it against python/scripts/reconstruct.py.
//
//   facerfuse SESSION_DIR OUT_DIR [--max-frames N] [--python] [--cut CM] [--preset NAME] [--preview] [--views]
//             [--detail VOXEL_MM [--detail-passes N] [--detail-trunc MM] [--segments SECONDS] [--hold-out]] [--live-view]
//
// --segments: length of the scan segments the detail pass aligns to each other (0: off).
// --hold-out: the detail pass aligns every other second of frames but never fuses them, so
// detail.json has poses to score it on frames it did not use.
//
// --python uses reconstruct.py's volume and mesh settings (for comparing numbers with Python);
// without it, the app's (taller volume, 28 cm neck cut). --preview also writes the live-view
// shading of the last frame as preview.png; --live-view meshes the raw surface the live view shows
// (the app's default for new scans, MeshSettings.preview) instead of the statue finish; --views renders the viewer's lighting from six sides
// (views.png) and a thumbnail (thumb.png), to check every side of the model reads.
//
// Writes poses.json (same keys as reconstruct.py), head.ply (world metres + confidence), head.stl
// and volume.bin (the app's stored volume), and checks the stored volume meshes like the live one.

import CoreGraphics
import Foundation
import ImageIO
import Metal
import simd
import UniformTypeIdentifiers

func writePNG(_ img: CGImage, _ name: String) {
    let dst = CGImageDestinationCreateWithURL(out.appendingPathComponent(name) as CFURL, UTType.png.identifier as CFString, 1, nil)!
    CGImageDestinationAddImage(dst, img, nil)
    CGImageDestinationFinalize(dst)
}

func fail(_ s: String) -> Never { FileHandle.standardError.write((s + "\n").data(using: .utf8)!); exit(1) }

var args = Array(CommandLine.arguments.dropFirst())
var maxFrames = Int.max
if let i = args.firstIndex(of: "--max-frames"), i + 1 < args.count {
    maxFrames = Int(args[i + 1]) ?? .max
    args.removeSubrange(i...(i + 1))
}
func flag(_ f: String) -> Bool { if let i = args.firstIndex(of: f) { args.remove(at: i); return true }; return false }
func option(_ f: String) -> String? {
    guard let i = args.firstIndex(of: f), i + 1 < args.count else { return nil }
    defer { args.removeSubrange(i...(i + 1)) }
    return args[i + 1]
}
let modeOption = option("--tracking")
if let name = modeOption, TrackingMode(rawValue: name) == nil { fail("--tracking GPT or Claude") }
let trackingOnly = flag("--tracking-only")
let python = flag("--python")
let wantPreview = flag("--preview")
let wantViews = flag("--views")
let remeshPath = option("--remesh")
let viewAzimuth = Float(option("--az").flatMap(Double.init) ?? 0)
let detailMM = option("--detail").flatMap(Double.init)       // second pass at this voxel size (DetailPass)
let detailPasses = option("--detail-passes").flatMap(Int.init) ?? 2
let detailTrunc = option("--detail-trunc").flatMap(Double.init).map { $0 / 1000 }
let segmentSeconds = option("--segments").flatMap(Double.init) ?? SegmentAlign.seconds
let holdOut = flag("--hold-out")
let liveSkip = option("--live-skip").flatMap(Int.init) ?? 1     // first pass sees every n-th frame (phone GPU behind)
let budgetMB = option("--budget-mb").flatMap(Int.init)             // detail pass memory budget
let noGate = flag("--no-gate")
let noGyro = flag("--no-gyro")                                      // live pass without the gyro check
var settings = python ? MeshSettings.python : MeshSettings()
if let c = option("--cut").flatMap(Double.init) { settings.neckCutCM = c }
if let v = option("--radius").flatMap(Double.init) { settings.radiusMM = v }
if let v = option("--strength").flatMap(Double.init) { settings.strength = v }
if let v = option("--polish").flatMap(Int.init) { settings.polish = v }
if let v = option("--fill").flatMap(Int.init) { settings.fillSmooth = v }
if let v = option("--sculpt").flatMap(Int.init) { settings.sculpt = v }
if let v = option("--thin").flatMap(Double.init) { settings.thinMM = v }
if let v = option("--drape").flatMap(Double.init) { settings.drapeMM = v }
if flag("--live-view") { settings.preview = true }                 // the app's "Match live view" mesh
if let p = option("--preset") {
    guard let pr = MeshSettings.Preset(rawValue: p) else { fail("presets: " + MeshSettings.Preset.allCases.map(\.rawValue).joined(separator: ", ")) }
    settings = settings.with(pr)
}
guard args.count == 2 || (remeshPath != nil && args.count == 1) else { fail("usage: facerfuse SESSION_DIR OUT_DIR [--max-frames N] [--python] [--cut CM] [--preset NAME] [--preview] [--views] [--az DEG]\n       facerfuse OUT_DIR --remesh VOLUME.bin [mesh options] [--views]") }
let root = URL(fileURLWithPath: (args[0] as NSString).expandingTildeInPath)
let out = URL(fileURLWithPath: (args[remeshPath != nil ? 0 : 1] as NSString).expandingTildeInPath)
try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)

/// views.png (6 sides), front.png (large), front_face_normals.png, coverage.png; --az turns them.
func writeViews(_ mesh: FusedMesh, device: MTLDevice) {
    let az0 = viewAzimuth
    // front, three-quarter, profile, back, other profile, top: one strip
    let ms = ModelScene(mesh: mesh)
    let views: [(Float, Float)] = [(0, 5), (45, 10), (90, 5), (180, 5), (-90, 5), (20, 70)]
    let tw = 360, th = 440
    let strip = CGContext(data: nil, width: tw * views.count, height: th, bitsPerComponent: 8, bytesPerRow: 0,
                          space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    for (i, v) in views.enumerated() {
        ms.setView(azimuth: v.0 + az0, elevation: v.1)
        if let im = ms.snapshot(width: tw, height: th, device: device) {
            strip.draw(im, in: CGRect(x: i * tw, y: 0, width: tw, height: th))
        }
    }
    writePNG(strip.makeImage()!, "views.png")
    // a large front view, and the same with face-averaged normals, to compare shading
    ms.setView(azimuth: az0, elevation: 5)
    if let im = ms.snapshot(width: 900, height: 1100, device: device) { writePNG(im, "front.png") }
    var plain = mesh
    plain.normals = nil
    let ps = ModelScene(mesh: plain)
    ps.setView(azimuth: az0, elevation: 5)
    if let im = ps.snapshot(width: 900, height: 1100, device: device) { writePNG(im, "front_face_normals.png") }
    ms.coverage = true
    ms.setView(azimuth: az0, elevation: 5)
    if let im = ms.snapshot(width: tw, height: th, device: device) { writePNG(im, "coverage.png") }
}

if let vpath = remeshPath {
    // mesh a stored volume (the app's volume.bin, or python volume_file.write_volume) into OUT_DIR
    do {
        let t0 = Date()
        let v = try StoredVolume(data: Data(contentsOf: URL(fileURLWithPath: vpath)))
        print("volume \(v.dims.x) x \(v.dims.y) x \(v.dims.z) at \(v.voxel * 1000) mm, read \(String(format: "%.1f", Date().timeIntervalSince(t0))) s")
        let t1 = Date()
        guard let mesh = v.extractMesh(settings) else { fail("no surface") }
        print(String(format: "mesh %.1f s, %d triangles", Date().timeIntervalSince(t1), mesh.faces.count))
        try mesh.plyData().write(to: out.appendingPathComponent("head.ply"))
        try mesh.stlData().write(to: out.appendingPathComponent("head.stl"))
        if wantViews { writeViews(mesh, device: v.device) }
    } catch { fail("\(error)") }
    exit(0)
}

do {
    let t0 = Date()
    let s = try FusionSession(root: root)
    let n = min(s.frames.count, maxFrames)
    print("\(s.frames.count) frames in \(root.path), fusing \(n)")
    var params = python ? FusionParams.pythonReference : FusionParams()
    params.trackingMode = modeOption.flatMap(TrackingMode.init(rawValue:)) ?? s.trackingMode
    if !python, let z = s.maxDepth { params.zMax = z }   // as recorded ("exclude beyond")
    if noGate { params.gateMove = 10; params.gateRotDeg = 180; params.maxFuseRms = 1 }
    let eng = try FusionEngine(intrinsics: s.intrinsics, remap: s.remap, params: params)
    print("GPU: \(eng.device.name), volume \(eng.dims.x) x \(eng.dims.y) x \(eng.dims.z)")
    var tRead = 0.0, tFuse = 0.0
    var frameIds: [Int] = []
    for i in stride(from: 0, to: n, by: liveSkip) {
        frameIds.append(i)
        let a = Date()
        let d = try s.readDepth(i)
        tRead += Date().timeIntervalSince(a)
        let b = Date()
        if i == 0 {
            try eng.begin(depth: d, gravityCamera: s.gravityCamera(0), gyro: noGyro ? nil : s.gyro(i), time: s.frames[i].t)
        } else {
            let info = eng.add(depth: d, gap: liveSkip, gyro: noGyro ? nil : s.gyro(i), time: s.frames[i].t)
            if i % 50 == 0 || !info.ok {
                print(String(format: "frame %4d  ok %@  pairs %5d  rms %.2f mm", i, info.ok ? "y" : "n", info.pairs, info.rmsMetres * 1e3))
            }
        }
        tFuse += Date().timeIntervalSince(b)
    }
    if trackingOnly {
        let report: [String: Any] = [
            "mode": params.trackingMode.rawValue, "seconds": tFuse, "frame_ids": frameIds,
            "poses_world_from_camera": eng.poses.map { T in (0..<4).map { r in (0..<4).map { T[$0][r] } } },
            "info": eng.infos.map { f -> [String: Any] in
                ["ok": f.ok, "pairs": f.pairs, "rms": f.rmsMetres, "fused": f.fused,
                 "overlap": f.overlap, "translation": f.translation, "lever": f.lever, "support": f.support, "recovered": f.recovered]
            }
        ]
        try JSONSerialization.data(withJSONObject: report).write(to: out.appendingPathComponent("tracking.json"))
        exit(0)
    }
    var model = eng
    if let mm = detailMM {
        let a = Date()
        guard let (P, ok) = DetailPass.sessionPoses(count: n, frameIds: frameIds, poses: eng.poses, tracked: eng.infos.map(\.ok), interpolate: eng.params.trackingMode == .gpt)
        else { fail("nothing tracked") }
        let (fine, st) = try DetailPass.run(session: s, coarse: eng, frames: Array(0..<n), poses: P, ok: ok,
                                             voxel: mm / 1000, depthBelowCrown: max(settings.neckCutCM / 100 + 0.04, 0.30),
                                             memoryBudget: budgetMB.map { $0 << 20 }, passes: detailPasses, maxDepth: params.zMax,
                                             trunc: detailTrunc, segmentSeconds: segmentSeconds,
                                             heldOut: holdOut ? (0..<n).map { Int((s.frames[$0].t ?? 0) - (s.frames[0].t ?? 0)) % 2 == 1 } : nil)
        print(String(format: "%d segments aligned, moved up to %.1f mm, %.1f deg%@", st.segments.segments, st.segments.maxMM, st.segments.maxDeg,
                     st.segments.failed ? " (failed, left as tracked)" : ""))
        print(String(format: "detail pass: %d x %d x %d at %.2f mm (asked %.2f), head-only fit median %.2f mm, fused %d/%d frames, %.1f s, peak est. %.0f MB",
                     st.dims.x, st.dims.y, st.dims.z, st.voxel * 1000, mm, st.medianFitMM, st.used, st.frames, Date().timeIntervalSince(a),
                     Double(DetailPass.peakBytes(size: SIMD3(Double(st.dims.x), Double(st.dims.y), Double(st.dims.z)) * st.voxel, voxel: st.voxel)) / 1e6))
        model = fine
        func rows4(_ T: simd_double4x4) -> [[Double]] { (0..<4).map { r in (0..<4).map { c in T[c][r] } } }
        let dj: [String: Any] = ["poses_world_from_camera": st.poses.map(rows4), "start_poses": P.map(rows4), "start_ok": ok,
                                 "rms_mm": st.rmsMM.map { $0.isFinite ? $0 : -1 }, "fused": st.fused]
        try JSONSerialization.data(withJSONObject: dj).write(to: out.appendingPathComponent("detail.json"))
    }
    let c = Date()
    guard let mesh = model.extractMesh(settings) else { fail("no surface") }
    let tMesh = Date().timeIntervalSince(c)
    let lost = eng.infos.filter { !$0.ok }.count
    let pv = mesh.printFrameVertices()
    var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
    for p in pv { lo = simd_min(lo, p); hi = simd_max(hi, p) }
    let filled = settings.preview ? 0 : Double(mesh.confidence.filter { $0 < 0.5 }.count) / Double(max(mesh.confidence.count, 1)) * 100
    print(String(format: "read %.1f s, fuse %.1f s (%.1f ms/frame), mesh %.1f s; %d lost",
                 tRead, tFuse, tFuse / Double(frameIds.count) * 1e3, tMesh, lost))
    print(String(format: "%d triangles, %.0f x %.0f x %.0f mm, %.1f%% of vertices hole-filled, total %.1f s",
                 mesh.faces.count, hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, filled, Date().timeIntervalSince(t0)))

    func rows(_ T: simd_double4x4) -> [[Double]] { (0..<4).map { r in (0..<4).map { c in T[c][r] } } }
    let info: [[String: Any]] = eng.infos.map { ["ok": $0.ok, "n": $0.pairs, "rms": $0.rmsMetres] }
    let json: [String: Any] = ["frame_ids": frameIds, "poses_world_from_camera": eng.poses.map(rows),
                               "world_from_camera0": rows(eng.poses[0]), "info": info,
                               "up": [eng.up.x, eng.up.y, eng.up.z], "cut_height": mesh.cutHeight, "origin": [eng.origin.x, eng.origin.y, eng.origin.z]]
    try JSONSerialization.data(withJSONObject: json).write(to: out.appendingPathComponent("poses.json"))
    try mesh.plyData().write(to: out.appendingPathComponent("head.ply"))
    try mesh.stlData().write(to: out.appendingPathComponent("head.stl"))

    // stored volume: size, and how far its mesh is from the live one
    let d0 = Date()
    let vol = try StoredVolume.encode(model)
    try vol.write(to: out.appendingPathComponent("volume.bin"))
    let back = try StoredVolume(data: vol, device: model.device)
    let tVol = Date().timeIntervalSince(d0)
    let e0 = Date()
    if let m2 = back.extractMesh(settings) {
        print(String(format: "volume.bin %.1f MB (encode+decode %.2f s); its mesh: %d triangles (live %d), remesh %.2f s",
                     Double(vol.count) / 1e6, tVol, m2.faces.count, mesh.faces.count, Date().timeIntervalSince(e0)))
    }
    if wantPreview {
        let px = eng.renderPreview(pose: eng.currentPose)
        let (w, h) = eng.previewSize
        let img = px.withUnsafeBytes { b in
            CGContext(data: UnsafeMutableRawPointer(mutating: b.baseAddress!), width: w, height: h, bitsPerComponent: 8,
                      bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!.makeImage()!
        }
        writePNG(img, "preview.png")
    }
    if wantViews { writeViews(mesh, device: eng.device) }
    print("wrote \(out.path)/head.stl, head.ply, poses.json, volume.bin")
} catch {
    fail("error: \(error)")
}
