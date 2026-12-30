// The second pass after a scan (python/headscan/refine.py): every saved frame is registered
// again to the finished model, using only points near the head (shoulders, hood and chair move
// relative to it), frames that still fit badly are dropped, and the rest are fused into a finer
// volume cropped to the person. A second round registers to that sharper model and fuses again.
// Before the first fusion, short segments of the scan are aligned to each other (SegmentAlign):
// single frames follow whatever model they are aligned to, including its drift.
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
        var voxel: Double          // what was used (the memory gate may have coarsened it)
        var poses: [simd_double4x4] = []   // per frame, after the last round
        var rmsMM: [Double] = []           // per frame, last round's head-only fit (inf: lost)
        var fused: [Bool] = []             // per frame, whether the last round fused it
        var segments = SegmentAlign.Info() // how far the scan's segments were moved to agree
        var gyroDropped = 0                // last round: re-alignments the gyro check turned away
    }

    /// Bytes at peak for a fine volume of this size: tsdf + weight (8 per voxel) while fusing,
    /// plus three float fields and a byte mask while meshing (13 per voxel), plus ~64 MB of
    /// frame buffers.
    static func peakBytes(size: SIMD3<Double>, voxel: Double) -> Int {
        let n = (size / voxel).rounded(.up)
        return Int(n.x * n.y * n.z) * 21 + 64 << 20
    }

    /// The finest voxel >= `requested` whose peak fits in `budget` bytes (steps of 5%).
    static func fitVoxel(requested: Double, size: SIMD3<Double>, budget: Int?) -> Double {
        guard let budget else { return requested }
        var v = requested
        while peakBytes(size: size, voxel: v) > budget && v < 0.01 { v *= 1.05 }
        return v
    }

    /// Starting poses for all `count` session frames from a first pass that saw only `frameIds`
    /// (poses[i], tracked[i] for frame frameIds[i]): each frame takes the nearest tracked frame's
    /// pose (the earlier one on a tie); frames more than `maxGap` from any are left out (ok false).
    static func sessionPoses(count: Int, frameIds: [Int], poses: [simd_double4x4], tracked: [Bool],
                             maxGap: Int = 3, interpolate: Bool = false) -> (poses: [simd_double4x4], ok: [Bool])? {
        let t = frameIds.indices.filter { tracked[$0] }.sorted { frameIds[$0] < frameIds[$1] }
        guard !t.isEmpty else { return nil }
        var P: [simd_double4x4] = [], ok: [Bool] = []
        var j = 0
        for f in 0..<count {
            while j + 1 < t.count && abs(frameIds[t[j + 1]] - f) < abs(frameIds[t[j]] - f) { j += 1 }
            var pose = poses[t[j]]
            // Interpolate only short, bracketed gaps. Never bridge tracking loss.
            if interpolate && frameIds[t[j]] != f {
                let lo = frameIds[t[j]] < f ? j : j - 1
                if lo >= 0, lo + 1 < t.count {
                    let a = t[lo], b = t[lo+1], span = frameIds[b] - frameIds[a]
                    if span > 0 && span <= maxGap + 1 {
                        let u = Double(f - frameIds[a]) / Double(span)
                        let q = simd_slerp(simd_quatd(poses[a]), simd_quatd(poses[b]), u)
                        let p = (1-u) * FusionMath.translation(poses[a]) + u * FusionMath.translation(poses[b])
                        pose = FusionMath.pose(simd_double3x3(q), p)
                    }
                }
            }
            P.append(pose)
            ok.append(abs(frameIds[t[j]] - f) <= maxGap)
        }
        return (P, ok)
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
    /// `depthBelowCrown`: how far down the person the fine box reaches (the neck cut plus a
    /// margin; the editor's base can go lower, the mesh then ends at the box). `memoryBudget`:
    /// bytes the pass may use at peak (nil: no limit); the voxel grows until it fits, and the
    /// pass throws if that would be no finer than the coarse volume. `segmentSeconds`: length of the
    /// segments aligned to each other (0: off). `heldOut`: frames to align but never fuse or use to
    /// correct others, to measure the pass on frames it did not see (facerfuse --hold-out).
    static func run(session s: FusionSession, coarse: FusionEngine, frames: [Int], poses: [simd_double4x4], ok: [Bool],
                    voxel requested: Double, depthBelowCrown: Double = 0.46, memoryBudget: Int? = nil,
                    passes: Int = 2, maxDepth: Double? = nil, roiRadius: Double = 0.15, trunc: Double? = nil,
                    segmentSeconds: Double = SegmentAlign.seconds, heldOut: [Bool]? = nil,
                    cancelled: () -> Bool = { false },
                    progress: (Int, Int) -> Void = { _, _ in }) throws -> (FusionEngine, Stats) {
        let t0 = Date()
        guard let box = headAndBox(coarse, depthBelowCrown: depthBelowCrown) else {
            throw FusionError.message("No head found for the detail pass.")
        }
        let voxel = fitVoxel(requested: requested, size: box.size, budget: memoryBudget)
        guard voxel < coarse.voxel * 0.95 else { throw FusionError.message("Not enough memory for a finer grid.") }
        var p = coarse.params
        p.voxel = voxel
        p.volumeSize = (box.size / voxel).rounded(.up) * voxel   // refine.py: ceil(size / voxel)
        if let z = maxDepth { p.zMax = z }
        if let t = trunc { p.trunc = t }
        let fine = try FusionEngine(intrinsics: s.intrinsics, remap: s.remap, params: p, device: coarse.device)
        var model: FusionEngine = coarse
        var centre = box.centre
        var cur = poses
        var used = 0
        var fit = 0.0
        var fusedFlags: [Bool] = [], lastRms: [Double] = []
        var gyroDropped = 0, lastGyroDropped = 0
        var segments = SegmentAlign.Info()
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
            // a re-alignment that turns the frame away from the gyro slid (GyroGate): drop it
            let passed = GyroGate.filter(aligned, frames.map { s.gyro($0) }, ok: rms.map(\.isFinite))
            for k in rms.indices where rms[k].isFinite && !passed[k] { rms[k] = .infinity; gyroDropped += 1 }
            let finite = rms.filter(\.isFinite).sorted()
            guard !finite.isEmpty else { throw FusionError.message("The detail pass lost every frame.") }
            let thr = 2.5 * finite[finite.count / 2]
            let use = rms.indices.map { rms[$0] <= thr && !(heldOut?[$0] ?? false) }
            let times = frames.compactMap { s.frames[$0].t }
            if pass == 0 && segmentSeconds > 0 && times.count == frames.count {
                (aligned, segments) = try SegmentAlign.run(engine: coarse, intrinsics: s.intrinsics, remap: s.remap, times: times,
                                                           poses: aligned, use: use, centre: centre, seconds: segmentSeconds,
                                                           cancelled: cancelled) { try s.readDepth(frames[$0]) }
            }
            fine.place(origin: box.origin, up: coarse.up)
            used = 0
            fusedFlags = []
            for (k, (f, T)) in zip(frames, aligned).enumerated() {
                if cancelled() { throw ModelCancelled() }
                if use[k] {
                    fine.fuse(depth: try s.readDepth(f), pose: T)
                    used += 1
                }
                fusedFlags.append(use[k])
                done += 1
                if done % 5 == 0 { progress(done, total) }
            }
            fit = FusionMath.median(finite) * 1e3
            cur = aligned
            lastRms = rms
            lastGyroDropped = gyroDropped
            gyroDropped = 0
        }
        return (fine, Stats(frames: frames.count, used: used, medianFitMM: fit, seconds: Date().timeIntervalSince(t0), dims: fine.dims, voxel: voxel,
                           poses: cur, rmsMM: lastRms.map { $0 * 1e3 }, fused: fusedFlags, segments: segments, gyroDropped: lastGyroDropped))
    }
}

struct ModelCancelled: Error, CustomStringConvertible { var description: String { "Cancelled." } }
