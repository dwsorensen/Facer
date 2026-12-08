// Front TrueDepth capture: synchronized depth + colour, written as a scan session.
//
// Compiles (Xcode 27, iOS 26 SDK). Not yet run on a device.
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
//    Only the on-screen depth view is rotated, with the same angle and mirroring as the
//    camera preview (from AVCaptureDevice.RotationCoordinator).

import AVFoundation
import CoreVideo
import UIKit

struct ScanSummary {
    var name: String
    var frames: Int
    var seconds: Double
    var degrees: Double
    var depthLockFraction: Double   // fraction of saved frames with a usable depth reading in the centre
}

final class CaptureController: NSObject, ObservableObject {
    @Published var status = "Starting camera…"
    @Published var isRecording = false
    @Published var savedFrames = 0
    @Published var distanceText = "—"
    @Published var inRange = false
    @Published var lastSessionURL: URL?
    @Published var lastSummary: ScanSummary?
    @Published var depthImage: CGImage?
    @Published var cameraReady = false
    @Published var progressDegrees = 0.0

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
    private var configured = false

    // main thread only
    private var device: AVCaptureDevice?
    private weak var previewLayer: AVCaptureVideoPreviewLayer?
    private var rotationCoordinator: AVCaptureDevice.RotationCoordinator?
    private var rotationObservations: [NSKeyValueObservation] = []

    // Touched only on dataQueue
    private var writer: SessionWriter?
    private var recording = false
    private var rawCount = 0
    private var uiThrottle = 0
    private var depthViewOn = false
    private var depthStyle = DepthStyle(rawValue: UserDefaults.standard.string(forKey: "depthStyle") ?? "") ?? .turbo
    private var contour = ContourSettings.load()
    private var display = DepthDisplay(angle: 90, mirrored: true)
    private var orientationHint: OrientationHint?
    private var snapshotRequest: ((DepthSnapshot?) -> Void)?
    private var recStartT: Double?
    private var recLastT = 0.0
    private var recLockedFrames = 0

    // MARK: setup

    func start() {
        motion.start()
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            sessionQueue.async { self.configureAndRun() }
        case .notDetermined:
            sessionQueue.suspend()
            AVCaptureDevice.requestAccess(for: .video) { granted in
                if !granted { self.setStatus("Camera access is off. Turn it on in Settings › Facer.") }
                self.sessionQueue.resume()
            }
            sessionQueue.async {
                if AVCaptureDevice.authorizationStatus(for: .video) == .authorized { self.configureAndRun() }
            }
        default:
            setStatus("Camera access is off. Turn it on in Settings › Facer.")
        }
    }

    func stop() {
        sessionQueue.async { self.session.stopRunning() }
        motion.stop()
    }

    /// Resume after the app comes back to the foreground.
    func resume() {
        sessionQueue.async { if self.configured, !self.session.isRunning { self.session.startRunning() } }
    }

    private func configureAndRun() {
        if configured {
            if !session.isRunning { session.startRunning() }
            return
        }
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
            configured = true
            session.startRunning()
            setStatus("Ready. Depth \(dims.width)×\(dims.height).")
            DispatchQueue.main.async {
                self.device = device
                self.cameraReady = true
                self.setUpRotation()
            }
        } catch {
            session.commitConfiguration()
            setStatus("Camera setup failed: \(error)")
        }
    }

    // MARK: orientation (display only; saved buffers are never rotated)

    /// Called by the preview view once its layer exists.
    func attach(previewLayer: AVCaptureVideoPreviewLayer) {
        self.previewLayer = previewLayer
        setUpRotation()
    }

    private func setUpRotation() {
        guard rotationCoordinator == nil, let device, let previewLayer else { return }
        let rc = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: previewLayer)
        rotationCoordinator = rc
        let update: () -> Void = { [weak self] in
            guard let self, let rc = self.rotationCoordinator else { return }
            let angle = rc.videoRotationAngleForHorizonLevelPreview
            var mirrored = true
            if let conn = self.previewLayer?.connection {
                if conn.isVideoRotationAngleSupported(angle) { conn.videoRotationAngle = angle }
                mirrored = conn.isVideoMirrored
            }
            let d = DepthDisplay(angle: Int(angle.rounded()), mirrored: mirrored)
            let hint = OrientationHint(captureAngle: Int(rc.videoRotationAngleForHorizonLevelCapture.rounded()),
                                       previewAngle: Int(angle.rounded()), previewMirrored: mirrored)
            self.dataQueue.async {
                self.display = d
                self.orientationHint = hint
            }
        }
        rotationObservations = [
            rc.observe(\.videoRotationAngleForHorizonLevelPreview, options: [.initial, .new]) { _, _ in
                DispatchQueue.main.async(execute: update)
            },
            rc.observe(\.videoRotationAngleForHorizonLevelCapture, options: [.new]) { _, _ in
                DispatchQueue.main.async(execute: update)
            },
        ]
    }

    // MARK: UI hooks

    func setDepthStyle(_ style: DepthStyle, contour: ContourSettings) {
        dataQueue.async { self.depthStyle = style; self.contour = contour }
    }

    func setDepthView(_ on: Bool) {
        dataQueue.async {
            self.depthViewOn = on
            if !on { DispatchQueue.main.async { self.depthImage = nil } }
        }
    }

    /// Grab the next synchronized depth + colour frame (for the 3D selfie).
    func takeSnapshot(_ completion: @escaping (DepthSnapshot?) -> Void) {
        dataQueue.async { self.snapshotRequest = completion }
    }

    // MARK: recording

    func toggleRecording(mode: ScanGuide.Mode) {
        dataQueue.async {
            if self.recording {
                self.recording = false
                let w = self.writer
                self.writer = nil
                self.guide.finished()
                let summary = ScanSummary(name: w?.root.lastPathComponent ?? "",
                                          frames: w?.frameCount ?? 0,
                                          seconds: self.recStartT.map { self.recLastT - $0 } ?? 0,
                                          degrees: self.guide.progressDegrees,
                                          depthLockFraction: Double(self.recLockedFrames) / Double(max(w?.frameCount ?? 0, 1)))
                w?.finish { url, err in
                    DispatchQueue.main.async {
                        self.isRecording = false
                        self.lastSessionURL = url
                        self.lastSummary = err == nil ? summary : nil
                        self.status = err.map { "Save failed: \($0)" } ?? "Saved \(url?.lastPathComponent ?? "")"
                    }
                }
            } else {
                do {
                    let g = self.motion.latest()?.gravity
                    self.writer = try SessionWriter(mode: mode.rawValue, orientation: self.orientationHint, gravityAtStart: g)
                    self.rawCount = 0
                    self.recStartT = nil
                    self.recLockedFrames = 0
                    self.recording = true
                    self.guide.begin(mode: mode)
                    DispatchQueue.main.async {
                        self.isRecording = true
                        self.savedFrames = 0
                        self.progressDegrees = 0
                        self.lastSummary = nil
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

/// How the camera preview is drawn: clockwise rotation of the raw buffer, then a horizontal flip.
struct DepthDisplay {
    var angle: Int
    var mirrored: Bool
}

/// What AVCaptureDevice.RotationCoordinator reported when a recording started. Saved in
/// session.json so the IMU-to-camera rotation can be derived instead of guessed.
struct OrientationHint {
    var captureAngle: Int
    var previewAngle: Int
    var previewMirrored: Bool
}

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
        // Capture timestamps are on the session's synchronization clock; CoreMotion uses host time
        // (seconds since boot). Convert so the two can be paired.
        let hostTime = session.synchronizationClock.map {
            CMSyncConvertTime(synced.timestamp, from: $0, to: CMClockGetHostTimeClock())
        } ?? synced.timestamp
        let t = CMTimeGetSeconds(hostTime)
        let colorBuffer: CVPixelBuffer? = video.flatMap {
            $0.sampleBufferWasDropped ? nil : CMSampleBufferGetImageBuffer($0.sampleBuffer)
        }

        if let req = snapshotRequest {
            snapshotRequest = nil
            let snap = DepthSnapshot.make(depth: depth, color: colorBuffer, display: display)
            DispatchQueue.main.async { req(snap) }
        }

        // live cues, every frame, recording or not
        let stats = DepthStats.measure(depth.depthDataMap)
        let m = motion.nearest(to: t)
        guide.update(distance: stats.centerMedian, validFraction: stats.validFraction, motion: m, time: t)

        uiThrottle += 1
        if depthViewOn, uiThrottle % 2 == 0 {
            let img = DepthColormap.image(depth.depthDataMap, display: display, style: depthStyle, contour: contour)
            DispatchQueue.main.async { self.depthImage = img }
        }
        if uiThrottle % 5 == 0 {
            let d = stats.centerMedian
            let ok = guide.isInRange(d)
            let deg = guide.progressDegrees
            DispatchQueue.main.async {
                self.distanceText = d.isFinite ? String(format: "%.0f cm", d * 100) : "no depth"
                self.inRange = ok
                self.progressDegrees = deg
            }
        }

        guard recording, let writer else { return }
        rawCount += 1
        guard rawCount % keepEveryNth == 0 else { return }
        if recStartT == nil { recStartT = t }
        recLastT = t
        if stats.centerMedian.isFinite { recLockedFrames += 1 }
        writer.append(depthData: depth, color: colorBuffer, time: t, motion: m)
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
        guard center.count > 20 else { return DepthStats(centerMedian: .nan, validFraction: frac) }
        center.sort()
        return DepthStats(centerMedian: center[center.count / 2], validFraction: frac)
    }
}
