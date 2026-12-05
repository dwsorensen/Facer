// Front TrueDepth capture: synchronized depth + colour, written as a scan session.
//
// UNTESTED: written on Linux without a compiler. Expect small API fixes on first build.
//
// Choices (see HANDOFF.md for the reasoning):
//  * Front TrueDepth, not the rear LiDAR. TrueDepth gives a dense 640x480 depth map at
//    face distance; the rear LiDAR depth is 256x192 and heavily smoothed, fine for rooms,
//    too coarse for a face.
//  * Depth filtering OFF (isFilteringEnabled = false). Apple's filter fills holes with
//    interpolated values and smooths over time, which smears edges while the camera moves.
//    The volume fusion averages hundreds of frames anyway, and it needs to know which
//    pixels had no data.
//  * Depth, not disparity: we convert every frame to DepthFloat32 (metres along the optical
//    axis) before saving.
//  * Buffers are saved in the sensor's native (landscape) orientation, unmirrored, with
//    intrinsics scaled to that buffer. Nothing is rotated, so nothing can be rotated wrong.

import AVFoundation
import CoreVideo
import UIKit

final class CaptureController: NSObject, ObservableObject {
    @Published var status = "Starting camera…"
    @Published var isRecording = false
    @Published var savedFrames = 0
    @Published var distanceText = "—"
    @Published var inRange = false
    @Published var lastSessionURL: URL?

    let session = AVCaptureSession()
    let motion = MotionRecorder()
    let guide = ScanGuide()

    /// Keep every n-th synchronized frame (30 fps capture -> 15 fps on disk at n = 2).
    var keepEveryNth = 2

    private let sessionQueue = DispatchQueue(label: "headscan.session")
    private let dataQueue = DispatchQueue(label: "headscan.data", qos: .userInitiated)
    private let videoOutput = AVCaptureVideoDataOutput()
    private let depthOutput = AVCaptureDepthDataOutput()
    private var synchronizer: AVCaptureDataOutputSynchronizer?

    // Touched only on dataQueue
    private var writer: SessionWriter?
    private var recording = false
    private var rawCount = 0
    private var uiThrottle = 0

    // MARK: setup

    func start() {
        motion.start()
        sessionQueue.async { self.configure() }
    }

    func stop() {
        sessionQueue.async { self.session.stopRunning() }
        motion.stop()
    }

    private func configure() {
        guard let device = AVCaptureDevice.default(.builtInTrueDepthCamera, for: .video, position: .front) else {
            setStatus("This phone has no front TrueDepth camera.")
            return
        }
        session.beginConfiguration()
        session.automaticallyConfiguresApplicationAudioSession = false  // we use audio for spoken cues
        session.sessionPreset = .vga640x480   // colour 640x480, matches the 640x480 depth grid
        do {
            let input = try AVCaptureDeviceInput(device: device)
            guard session.canAddInput(input) else { throw CaptureError.cannotAdd("camera input") }
            session.addInput(input)

            videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
            videoOutput.alwaysDiscardsLateVideoFrames = true
            guard session.canAddOutput(videoOutput) else { throw CaptureError.cannotAdd("video output") }
            session.addOutput(videoOutput)

            depthOutput.isFilteringEnabled = false
            depthOutput.alwaysDiscardsLateDepthData = true
            guard session.canAddOutput(depthOutput) else { throw CaptureError.cannotAdd("depth output") }
            session.addOutput(depthOutput)
            depthOutput.connection(with: .depthData)?.isEnabled = true

            // keep everything in sensor orientation and unmirrored
            for conn in [videoOutput.connection(with: .video), depthOutput.connection(with: .depthData)] {
                guard let c = conn else { continue }
                if c.isVideoMirroringSupported {
                    c.automaticallyAdjustsVideoMirroring = false
                    c.isVideoMirrored = false
                }
            }

            // highest-resolution depth (not disparity) format offered by the active video format
            let depthFormats = device.activeFormat.supportedDepthDataFormats.filter {
                let t = CMFormatDescriptionGetMediaSubType($0.formatDescription)
                return t == kCVPixelFormatType_DepthFloat32 || t == kCVPixelFormatType_DepthFloat16
            }
            guard let best = depthFormats.max(by: {
                CMVideoFormatDescriptionGetDimensions($0.formatDescription).width <
                    CMVideoFormatDescriptionGetDimensions($1.formatDescription).width
            }) else { throw CaptureError.cannotAdd("depth format") }
            try device.lockForConfiguration()
            device.activeDepthDataFormat = best
            device.unlockForConfiguration()
            let dims = CMVideoFormatDescriptionGetDimensions(best.formatDescription)
            session.commitConfiguration()

            let sync = AVCaptureDataOutputSynchronizer(dataOutputs: [videoOutput, depthOutput])
            sync.setDelegate(self, queue: dataQueue)
            synchronizer = sync
            session.startRunning()
            setStatus("Ready. Depth \(dims.width)×\(dims.height).")
        } catch {
            session.commitConfiguration()
            setStatus("Camera setup failed: \(error)")
        }
    }

    // MARK: recording

    func toggleRecording(mode: ScanGuide.Mode) {
        dataQueue.async {
            if self.recording {
                self.recording = false
                let w = self.writer
                self.writer = nil
                self.guide.finished()
                w?.finish { url, err in
                    DispatchQueue.main.async {
                        self.isRecording = false
                        self.lastSessionURL = url
                        self.status = err.map { "Save failed: \($0)" } ?? "Saved \(url?.lastPathComponent ?? "")"
                    }
                }
            } else {
                do {
                    self.writer = try SessionWriter(mode: mode.rawValue)
                    self.rawCount = 0
                    self.recording = true
                    self.guide.begin(mode: mode)
                    DispatchQueue.main.async {
                        self.isRecording = true
                        self.savedFrames = 0
                        self.status = "Recording"
                    }
                } catch {
                    self.setStatus("Could not create scan folder: \(error)")
                }
            }
        }
    }

    private func setStatus(_ s: String) {
        DispatchQueue.main.async { self.status = s }
    }
}

enum CaptureError: Error { case cannotAdd(String) }

// MARK: - frames

extension CaptureController: AVCaptureDataOutputSynchronizerDelegate {
    func dataOutputSynchronizer(_ synchronizer: AVCaptureDataOutputSynchronizer,
                                didOutput collection: AVCaptureSynchronizedDataCollection) {
        guard let synced = collection.synchronizedData(for: depthOutput) as? AVCaptureSynchronizedDepthData,
              !synced.depthDataWasDropped else { return }
        let video = collection.synchronizedData(for: videoOutput) as? AVCaptureSynchronizedSampleBufferData
        let depth = synced.depthData.depthDataType == kCVPixelFormatType_DepthFloat32
            ? synced.depthData
            : synced.depthData.converting(toDepthDataType: kCVPixelFormatType_DepthFloat32)
        let t = CMTimeGetSeconds(synced.timestamp)

        // live cues, every frame, recording or not
        let stats = DepthStats.measure(depth.depthDataMap)
        let m = motion.nearest(to: t)
        guide.update(distance: stats.centerMedian, validFraction: stats.validFraction, motion: m, time: t)

        uiThrottle += 1
        if uiThrottle % 5 == 0 {
            let d = stats.centerMedian
            let ok = guide.isInRange(d)
            DispatchQueue.main.async {
                self.distanceText = d.isFinite ? String(format: "%.0f cm", d * 100) : "no depth"
                self.inRange = ok
            }
        }

        guard recording, let writer else { return }
        rawCount += 1
        guard rawCount % keepEveryNth == 0 else { return }
        let color: CVPixelBuffer? = video.flatMap { $0.sampleBufferWasDropped ? nil : CMSampleBufferGetImageBuffer($0.sampleBuffer) }
        writer.append(depthData: depth, color: color, time: t, motion: m)
        if writer.frameCount % 5 == 0 {
            let n = writer.frameCount
            DispatchQueue.main.async { self.savedFrames = n }
        }
    }
}

// MARK: - quick per-frame statistics for the guide

struct DepthStats {
    var centerMedian: Float
    var validFraction: Float

    /// Median depth of the central 20% window and the fraction of valid pixels overall.
    static func measure(_ buf: CVPixelBuffer) -> DepthStats {
        CVPixelBufferLockBaseAddress(buf, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buf, .readOnly) }
        let w = CVPixelBufferGetWidth(buf), h = CVPixelBufferGetHeight(buf)
        let stride = CVPixelBufferGetBytesPerRow(buf) / MemoryLayout<Float32>.size
        guard let base = CVPixelBufferGetBaseAddress(buf)?.assumingMemoryBound(to: Float32.self) else {
            return DepthStats(centerMedian: .nan, validFraction: 0)
        }
        var valid = 0
        var center: [Float] = []
        center.reserveCapacity(w * h / 25)
        let x0 = w * 2 / 5, x1 = w * 3 / 5, y0 = h * 2 / 5, y1 = h * 3 / 5
        for y in Swift.stride(from: 0, to: h, by: 2) {
            let row = base + y * stride
            for x in Swift.stride(from: 0, to: w, by: 2) {
                let d = row[x]
                guard d.isFinite, d > 0 else { continue }
                valid += 1
                if x >= x0, x < x1, y >= y0, y < y1 { center.append(d) }
            }
        }
        let frac = Float(valid) / Float((w / 2) * (h / 2))
        guard !center.isEmpty else { return DepthStats(centerMedian: .nan, validFraction: frac) }
        center.sort()
        return DepthStats(centerMedian: center[center.count / 2], validFraction: frac)
    }
}
