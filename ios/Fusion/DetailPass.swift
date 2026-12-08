// The second pass after a scan (python/headscan/refine.py): every saved frame is registered
// again to the finished model, using only points near the head (shoulders, hood and chair move
// relative to it), frames that still fit badly are dropped, and the rest are fused into a finer
// volume cropped to the person. A second round registers to that sharper model and fuses again.
//
// The live (coarse, 1.5 mm) volume does the tracking while recording; this pass is where the
// detail comes from: 1.5 mm voxels leave visible terraces on smooth skin, 0.75 mm don't.

import Foundation
import simd

enum DetailPass {
    struct Stats {
        var frames: Int
        var used: Int
        var medianFitMM: Double
        var seconds: Double
        var dims: SIMD3<Int32>
    }

    /// Bytes the fine volume needs (tsdf + weight) and, roughly, meshing on top of it.
    static func memoryEstimate(size: SIMD3<Double>, voxel: Double) -> (volume: Int, meshing: Int) {
        let n = (size / voxel).rounded(.up)
        let nv = Int(n.x * n.y * n.z)
        return (nv * 8, nv * 12)
    }

    /// Head centre (refine.head_centre) and the box around the person (refine.fine_box).
    static func headAndBox(_ v: FusedVolume, minWeight: Float = 0.5, depthBelowCrown: Double = 0.46,
                           radius: Double = 0.30, margin: Double = 0.02) -> (centre: SIMD3<Double>, origin: SIMD3<Double>, size: SIMD3<Double>)? {
        let nx = Int(v.dims.x), ny = Int(v.dims.y), nz = Int(v.dims.z), nv = nx * ny * nz
        let T = v.tsdf.contents().bindMemory(to: Float.self, capacity: nv)
        let W = v.weight.contents().bindMemory(to: Float.self, capacity: nv)
        let up = simd_normalize(v.up)
        var pts: [SIMD3<Double>] = []
        for i in 0..<nx { for j in 0..<ny {
            let row = (i * ny + j) * nz
            for k in 0..<nz where W[row + k] >= minWeight && abs(T[row + k]) < 0.5 {
                pts.append(v.origin + (SIMD3<Double>(Double(i), Double(j), Double(k)) + 0.5) * v.voxel)
            }
        } }
        guard pts.count > 1000 else { return nil }
        let h = pts.map { simd_dot($0, up) }
        let top = FusionMath.percentile(h, 99.9)
        let head = zip(pts, h).filter { $0.1 > top - 0.22 }.map(\.0)
        var c = SIMD3(FusionMath.median(head.map(\.x)), FusionMath.median(head.map(\.y)), FusionMath.median(head.map(\.z)))
        c = c - simd_dot(c, up) * up + (top - 0.11) * up
        var lo = SIMD3<Double>(repeating: .infinity), hi = -lo
        for (p, hp) in zip(pts, h) where hp > top - depthBelowCrown {
            let d = p - c
            guard simd_length(d - simd_dot(d, up) * up) < radius else { continue }
            lo = simd_min(lo, p); hi = simd_max(hi, p)
        }
        guard lo.x.isFinite else { return nil }
        let vlo = v.origin, vhi = v.origin + SIMD3<Double>(Double(nx), Double(ny), Double(nz)) * v.voxel
        lo = simd_max(lo - margin, vlo); hi = simd_min(hi + margin, vhi)
        return (c, lo, hi - lo)
    }

    /// Runs on the calling thread. `poses[i]`: the first pass's pose of session frame `frames[i]`;
    /// `ok[i]`: whether the first pass tracked it (lost frames are left out).
    /// progress(done, total). Returns the fine volume (a FusionEngine placed on the box).
    static func run(session s: FusionSession, coarse: FusionEngine, frames: [Int], poses: [simd_double4x4], ok: [Bool],
                    voxel: Double, passes: Int = 2, maxDepth: Double? = nil, roiRadius: Double = 0.15,
                    cancelled: () -> Bool = { false },
                    progress: (Int, Int) -> Void = { _, _ in }) throws -> (FusionEngine, Stats) {
        let t0 = Date()
        guard let box = headAndBox(coarse) else { throw FusionError.message("No head found for the detail pass.") }
        var p = coarse.params
        p.voxel = voxel
        p.volumeSize = (box.size / voxel).rounded(.up) * voxel   // refine.py: ceil(size / voxel)
        if let z = maxDepth { p.zMax = z }
        let fine = try FusionEngine(intrinsics: s.intrinsics, remap: s.remap, params: p, device: coarse.device)
        var model: FusionEngine = coarse
        var centre = box.centre
        var cur = poses
        var used = 0
        var fit = 0.0
        let total = passes * frames.count * 2
        var done = 0
        for pass in 0..<passes {
            if pass > 0 {
                model = fine
                // head centre of the sharper model (refine.py recomputes it every round)
                if let b = headAndBox(fine) { centre = b.centre }
            }
            var aligned: [simd_double4x4] = []
            var rms: [Double] = []
            for (k, (f, T)) in zip(frames, cur).enumerated() {
                if cancelled() { throw ModelCancelled() }
                guard ok[k] else { aligned.append(T); rms.append(.infinity); done += 1; continue }
                let d = try s.readDepth(f)
                let (T2, info) = model.realign(depth: d, pose: T, centre: centre, radius: roiRadius)
                aligned.append(T2)
                rms.append(info.ok ? info.rmsMetres : .infinity)
                done += 1
                if done % 5 == 0 { progress(done, total) }
            }
            let finite = rms.filter(\.isFinite).sorted()
            guard !finite.isEmpty else { throw FusionError.message("The detail pass lost every frame.") }
            let thr = 2.5 * finite[finite.count / 2]
            fine.place(origin: box.origin, up: coarse.up)
            used = 0
            for (f, (T, r)) in zip(frames, zip(aligned, rms)) {
                if cancelled() { throw ModelCancelled() }
                if r <= thr {
                    fine.fuse(depth: try s.readDepth(f), pose: T)
                    used += 1
                }
                done += 1
                if done % 5 == 0 { progress(done, total) }
            }
            fit = FusionMath.median(finite) * 1e3
            cur = aligned
        }
        return (fine, Stats(frames: frames.count, used: used, medianFitMM: fit, seconds: Date().timeIntervalSince(t0), dims: fine.dims))
    }
}

struct ModelCancelled: Error, CustomStringConvertible { var description: String { "Cancelled." } }
