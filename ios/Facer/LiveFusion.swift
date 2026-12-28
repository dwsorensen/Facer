// Real-time reconstruction: while recording, every saved depth frame also goes to the GPU
// fusion (ios/Fusion), and the growing model is ray-cast from the phone's current pose and
// shown in place of the depth view. When the recording stops, the volume is meshed and saved
// straight away, so the model is ready about as soon as the scan is.
//
// Threads: push() is called on the capture data queue, everything else runs on one serial
// fusion queue. If the GPU falls behind, at most `maxBacklog` frames wait and the oldest is skipped,
// so the live model works on what the camera sees now (the saved session still has every frame;
// Regenerate Model uses them all).
// Save this exact volume once. Only an explicit edit or regeneration can replace it.

import AVFoundation
import CoreGraphics
import Foundation
import simd

final class LiveFusion {
    struct Frame {
        var image: CGImage?
        var tracking: Bool
        var integrating: Bool
    }

    /// Called on the fusion queue with each new view of the model.
    var onOrbit: ((Double) -> Void)?
    var onFrame: ((Frame) -> Void)?
    var maxBacklog = 2
    /// When frames are waiting, still draw the model this often (seconds).
    var maxDrawInterval = 0.12

    private let queue = DispatchQueue(label: "facer.fusion", qos: .userInitiated)
    private let lock = NSLock()
    private final class Job { var skip = false }
    private var waiting: [Job] = []  // lock; frames not started yet, oldest first
    private var skipped = 0          // lock
    // fusion queue only
    private var engine: FusionEngine?
    private var mode = TrackingMode.gpt
    private var depthLimit = 0.8
    private var key = ""
    private var started = false
    private var lostRun = 0
    private var startTime = Date()
    private var frameIDs = [Int]()
    private var lastFrame: Int?
    private var lastDraw = 0.0

    /// Build the engine (shaders, ~280 MB of volume) for this calibration ahead of the first
    /// recording. Cheap to call again: it only rebuilds if the calibration changed.
    func prepare(_ cal: AVCameraCalibrationData?, width: Int, height: Int) {
        guard let intr = SessionWriter.describe(cal, width: width, height: height)["intrinsics"] as? [String: Any],
              let fx = intr["fx"] as? Double, let fy = intr["fy"] as? Double,
              let cx = intr["cx"] as? Double, let cy = intr["cy"] as? Double else { return }
        let k = String(format: "%.3f %.3f %.3f %.3f %d %d", fx, fy, cx, cy, width, height)
        var remap: [Int32]?
        if let cal, let lut = cal.lensDistortionLookupTable {
            let table = lut.withUnsafeBytes { Array($0.bindMemory(to: Float32.self)).map(Double.init) }
            let ref = cal.intrinsicMatrixReferenceDimensions
            let c = cal.lensDistortionCenter
            let center = (Double(c.x) * Double(width) / Double(ref.width), Double(c.y) * Double(height) / Double(ref.height))
            if table.count > 1 { remap = FusionSession.remapTable(lut: table, center: center, width: width, height: height) }
        }
        queue.async {
            guard self.key != k else { return }
            self.engine = nil
            let fi = FusionIntrinsics(fx: fx, fy: fy, cx: cx, cy: cy, width: width, height: height)
            self.engine = try? FusionEngine(intrinsics: fi, remap: remap ?? (0..<(width * height)).map { Int32($0) })
            self.engine?.setTrackingMode(self.mode)
            self.engine?.setMaxDepth(self.depthLimit)
            self.key = self.engine == nil ? "" : k
        }
    }

    /// Start a new model (call when recording starts).
    func begin(maxDepth: Double, mode: TrackingMode) {
        lock.withLock { skipped = 0 }
        queue.async {
            self.started = false
            self.lastFrame = nil
            self.frameIDs.removeAll()
            self.lostRun = 0
            self.startTime = Date()
            self.mode = mode
            self.depthLimit = maxDepth
            self.engine?.setTrackingMode(mode)
            self.engine?.setMaxDepth(maxDepth)
        }
    }

    /// One depth frame (DepthFloat32, sensor orientation) with gravity in camera axes; `frame`:
    /// its index in the saved session; `gyro`: its attitude in camera axes (FusionEngine.add).
    func push(_ map: CVPixelBuffer, frame: Int, gravityCamera: SIMD3<Double>?, gyro: GyroSample?, time: Double, display: DepthDisplay) {
        let depth = LiveFusion.copy(map)
        let job = Job()
        lock.withLock {
            waiting.append(job)
            if waiting.count > maxBacklog {
                waiting.removeFirst().skip = true
                skipped += 1
            }
        }
        queue.async {
            let skip = self.lock.withLock { () -> Bool in
                self.waiting.removeAll { $0 === job }
                return job.skip
            }
            guard !skip, let eng = self.engine else { return }
            var tracking = true
            if !self.started {
                // waits for a frame with something in it
                guard (try? eng.begin(depth: depth, gravityCamera: gravityCamera, gyro: gyro, time: time)) != nil else { return }
                self.started = true
            } else {
                tracking = eng.add(depth: depth, gap: frame - (self.lastFrame ?? frame - 1), gyro: gyro, time: time).ok
                self.lostRun = tracking ? 0 : self.lostRun + 1
            }
            if let degrees = eng.orbitDegrees { self.onOrbit?(degrees) }
            self.frameIDs.append(frame)
            self.lastFrame = frame
            // Fusion comes first, but a GPU that never quite catches up must not freeze the view.
            let behind = self.lock.withLock { !self.waiting.isEmpty }
            let now = ProcessInfo.processInfo.systemUptime
            guard !behind || now - self.lastDraw >= self.maxDrawInterval, let onFrame = self.onFrame else { return }
            self.lastDraw = now
            let (w, h) = eng.previewSize
            let img = DepthColormap.oriented(eng.renderPreview(pose: eng.currentPose), w: w, h: h, display: display)
            onFrame(Frame(image: img, tracking: self.lostRun < 3, integrating: eng.orbitDegrees == nil || eng.infos.last?.fused == true))
        }
    }

    /// After the last push: mesh the volume and save the model into `scan` (on the fusion
    /// queue, which keeps the engine to itself until done).
    func finish(writer: SessionWriter, resolution: ScanResolution) {
        let scan = writer.root
        let pending = PendingModels.shared
        let skippedNow = lock.withLock { skipped }
        queue.async {
            defer { pending.end(scan) }
            guard let eng = self.engine, self.started, eng.poses.count > 1 else {
                pending.warn(scan, "Live tracking failed. The raw scan was kept for recovery.")
                return
            }
            if self.mode == .gpt && !eng.infos.dropFirst().contains(where: \.fused) {
                pending.warn(scan, "No additional views aligned. The raw scan was kept for recovery.")
                return
            }
            let stats = ModelBuilder.stats(eng, seconds: Date().timeIntervalSince(self.startTime), live: true)
            if skippedNow > 0 { NSLog("live fusion skipped %d frames (GPU behind)", skippedNow) }
            do {
                let settings = AppSettings.mesh
                var refined = false
                var keepRaw = writer.keepRaw
                do {
                    try writer.waitForWrites()
                    if resolution != .standard {
                        refined = try autoreleasepool {
                            try ModelBuilder.refine(eng, frameIds: self.frameIDs, scan: scan,
                                                    settings: settings, stats: stats, targetMM: resolution.gridMM,
                                                    progress: { pending.refining(scan, done: $0, total: $1) }) != nil
                        }
                        if !refined { throw FusionError.message("No usable detail alignment.") }
                    }
                } catch {
                    keepRaw = true
                    pending.warn(scan, "Saved the live model and kept the raw scan. \(error)")
                }
                if !refined {
                    _ = try ModelBuilder.finish(eng, stats: stats, settings: settings, scan: scan,
                                                cameras: PhotoCamera.tracked(eng, self.frameIDs))
                }
                try CompactScan.finish(scan, keepRaw: keepRaw) { pending.update(scan, $0) }
            } catch {
                pending.warn(scan, "Finishing failed. The original scan was kept. \(error)")
            }
        }
    }

    /// Free the GPU memory (when the camera stops).
    func release() {
        queue.async { self.engine = nil; self.key = "" }
    }

    /// DepthFloat32 pixel buffer -> dense metres, 0 = no data.
    static func copy(_ buf: CVPixelBuffer) -> [Float] {
        CVPixelBufferLockBaseAddress(buf, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buf, .readOnly) }
        let w = CVPixelBufferGetWidth(buf), h = CVPixelBufferGetHeight(buf)
        let stride = CVPixelBufferGetBytesPerRow(buf) / MemoryLayout<Float32>.size
        var out = [Float](repeating: 0, count: w * h)
        guard let base = CVPixelBufferGetBaseAddress(buf)?.assumingMemoryBound(to: Float32.self) else { return out }
        out.withUnsafeMutableBufferPointer { o in
            for y in 0..<h {
                let row = base + y * stride
                for x in 0..<w {
                    let d = row[x]
                    o[y * w + x] = d.isFinite && d > 0 ? d : 0
                }
            }
        }
        return out
    }
}
