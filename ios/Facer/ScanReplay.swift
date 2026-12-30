// The Simulator has no depth camera: -replay <session folder> plays a saved scan through the live
// picture and the live fusion instead, so the camera and scanning screens can be checked there.
#if DEBUG && targetEnvironment(simulator)
import CoreVideo
import Foundation
import simd

private final class Replay {
    let session: FusionSession
    var timer: DispatchSourceTimer?
    var frame = 0, recorded = 0
    var recording = false
    init(_ s: FusionSession) { session = s }
}
private var replay: Replay?

extension CaptureController {
    /// Capture queue at the scan's own 15 frames per second.
    func startReplay() -> Bool {
        if replay == nil, let path = UserDefaults.standard.string(forKey: "replay"),
           let s = try? FusionSession(root: URL(fileURLWithPath: path)) { replay = Replay(s) }
        guard let r = replay else { return false }
        let k = r.session.intrinsics
        live.prepare(k, remap: r.session.remap, key: "replay")
        let timer = DispatchSource.makeTimerSource(queue: dataQueue)
        timer.schedule(deadline: .now() + 0.3, repeating: 1.0 / 15)
        timer.setEventHandler { [weak self] in self?.replayFrame(r) }
        r.timer?.cancel()
        r.timer = timer
        timer.resume()
        cameraReady = true
        return true
    }

    private func replayFrame(_ r: Replay) {
        guard cameraReady else { r.timer?.cancel(); return }
        let s = r.session, k = s.intrinsics, i = r.frame
        // back and forth, so the end of the scan doesn't jump
        let n = r.recording ? s.frames.count : min(90, s.frames.count)
        let index = r.recording ? min(i, n - 1) : (i / n % 2 == 0 ? i % n : n - 1 - i % n)
        r.frame += 1
        guard let depth = try? s.readDepth(index) else { return }
        var pb: CVPixelBuffer?
        CVPixelBufferCreate(nil, k.width, k.height, kCVPixelFormatType_DepthFloat32,
                            [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &pb)
        guard let pb else { return }
        CVPixelBufferLockBaseAddress(pb, [])
        let row = CVPixelBufferGetBytesPerRow(pb) / 4, p = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: Float.self)
        for y in 0..<k.height { for x in 0..<k.width { let d = depth[y * k.width + x]; p[y * row + x] = d > 0 ? d : .nan } }
        CVPixelBufferUnlockBaseAddress(pb, [])
        relief.push(pb)
        let stats = DepthStats.measure(pb)
        guide.update(distance: stats.centerMedian, validFraction: stats.validFraction, motion: nil, time: Double(i) / 15, gyroProgress: false)
        report(stats.centerMedian)
        if r.recording {
            live.push(pb, frame: r.recorded, gravityCamera: s.gravityCamera(index), gyro: s.gyro(index), time: s.frames[index].t ?? Double(index) / 15)
            r.recorded += 1
        }
    }

    func toggleReplay(_ mode: TrackingMode) -> Bool {
        guard let r = replay else { return false }
        dataQueue.async {
            r.recording.toggle()
            self.fusionProgress = r.recording
            r.frame = 0; r.recorded = 0
            if r.recording { self.live.begin(maxDepth: r.session.maxDepth ?? 0.8, mode: mode); self.guide.begin(); self.relief.push(model: nil) }
            else { self.guide.finished() }
            let on = r.recording
            DispatchQueue.main.async {
                self.isRecording = on
                self.progressDegrees = 0
                if !on { self.finishedScan = ScanInfo.directories().first(where: ModelStore.exists) }
            }
        }
        return true
    }
}
#endif
