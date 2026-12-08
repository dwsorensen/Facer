// facerfuse: run the app's Metal fusion on the Mac, for checking it against python/scripts/reconstruct.py.
//
//   facerfuse SESSION_DIR OUT_DIR [--max-frames N]
//
// Writes poses.json (same keys as reconstruct.py), head.ply (world metres + confidence) and head.stl.

import Foundation
import simd

func fail(_ s: String) -> Never { FileHandle.standardError.write((s + "\n").data(using: .utf8)!); exit(1) }

var args = Array(CommandLine.arguments.dropFirst())
var maxFrames = Int.max
if let i = args.firstIndex(of: "--max-frames"), i + 1 < args.count {
    maxFrames = Int(args[i + 1]) ?? .max
    args.removeSubrange(i...(i + 1))
}
guard args.count == 2 else { fail("usage: facerfuse SESSION_DIR OUT_DIR [--max-frames N]") }
let root = URL(fileURLWithPath: (args[0] as NSString).expandingTildeInPath)
let out = URL(fileURLWithPath: (args[1] as NSString).expandingTildeInPath)
try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)

do {
    let t0 = Date()
    let s = try FusionSession(root: root)
    let n = min(s.frames.count, maxFrames)
    print("\(s.frames.count) frames in \(root.path), fusing \(n)")
    let eng = try FusionEngine(intrinsics: s.intrinsics, remap: s.remap)
    print("GPU: \(eng.device.name), volume \(eng.dims.x)^3")
    var tRead = 0.0, tFuse = 0.0
    for i in 0..<n {
        let a = Date()
        let d = try s.readDepth(i)
        tRead += Date().timeIntervalSince(a)
        let b = Date()
        if i == 0 {
            try eng.begin(depth: d, gravityCamera: s.gravityCamera(0))
        } else {
            let info = eng.add(depth: d)
            if i % 50 == 0 || !info.ok {
                print(String(format: "frame %4d  ok %@  pairs %5d  rms %.2f mm", i, info.ok ? "y" : "n", info.pairs, info.rmsMetres * 1e3))
            }
        }
        tFuse += Date().timeIntervalSince(b)
    }
    let c = Date()
    guard let mesh = eng.extractMesh() else { fail("no surface") }
    let tMesh = Date().timeIntervalSince(c)
    let lost = eng.infos.filter { !$0.ok }.count
    let pv = mesh.printFrameVertices()
    var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
    for p in pv { lo = simd_min(lo, p); hi = simd_max(hi, p) }
    let filled = Double(mesh.confidence.filter { $0 < 0.5 }.count) / Double(max(mesh.confidence.count, 1)) * 100
    print(String(format: "read %.1f s, fuse %.1f s (%.1f ms/frame), mesh %.1f s; %d lost",
                 tRead, tFuse, tFuse / Double(n) * 1e3, tMesh, lost))
    print(String(format: "%d triangles, %.0f x %.0f x %.0f mm, %.1f%% of vertices hole-filled, total %.1f s",
                 mesh.faces.count, hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, filled, Date().timeIntervalSince(t0)))

    func rows(_ T: simd_double4x4) -> [[Double]] { (0..<4).map { r in (0..<4).map { c in T[c][r] } } }
    let info: [[String: Any]] = eng.infos.map { ["ok": $0.ok, "n": $0.pairs, "rms": $0.rmsMetres] }
    let json: [String: Any] = ["frame_ids": Array(0..<n), "poses_world_from_camera": eng.poses.map(rows),
                               "world_from_camera0": rows(eng.poses[0]), "info": info,
                               "up": [eng.up.x, eng.up.y, eng.up.z], "cut_height": mesh.cutHeight, "origin": [eng.origin.x, eng.origin.y, eng.origin.z]]
    try JSONSerialization.data(withJSONObject: json).write(to: out.appendingPathComponent("poses.json"))
    try mesh.plyData().write(to: out.appendingPathComponent("head.ply"))
    try mesh.stlData().write(to: out.appendingPathComponent("head.stl"))
    print("wrote \(out.path)/head.stl, head.ply, poses.json")
} catch {
    fail("error: \(error)")
}
