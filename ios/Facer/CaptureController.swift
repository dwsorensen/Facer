// Front TrueDepth capture: synchronized depth + colour, written as a scan session.
//
// Compiles (Xcode 27, iOS 26 SDK). Not yet run on a device.
//
// Choices (see HANDOFF.md for the reasoning):
//  * Front TrueDepth with a depth grid chosen from the active color format at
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
import simd

final class CaptureController: NSObject, ObservableObject {
    @Published var status = "Starting camera…"
    @Published var isRecording = false
    /// What the person in front of the camera should do (changes only when the answer does).
    @Published private(set) var cue = ScanGuide.Cue.none
    @Published var cameraReady = false
    @Published private(set) var resolution = ScanResolution.selected
    @Published private(set) var colorSize = ""
    private var activeResolution = ScanResolution.selected // dataQueue
    private var reportedSize = false
    @Published var progressDegrees = 0.0
    @Published var liveTracking = true
    @Published var liveIntegrating = true
    /// Set when a recording stops: the scan whose model is being finished.
    @Published var finishedScan: URL?

    let session = AVCaptureSession()
    let motion = MotionRecorder()
    let guide = ScanGuide()
    let live = LiveFusion()
    /// The live picture: depth frames and the growing model go straight to it, not through SwiftUI.
    let relief = ReliefFeed()

    /// Keep every n-th synchronized frame (30 fps capture -> 15 fps on disk at n = 2).
    var keepEveryNth = 2

    private let sessionQueue = DispatchQueue(label: "headscan.session")
    let dataQueue = DispatchQueue(label: "headscan.data", qos: .userInitiated)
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
    private var shownCue = ScanGuide.Cue.none, shownDegrees = 0.0
    private var maxDepth = Float(AppSettings.maxDepth)
    var livePrepared = false
    var fusionProgress = false             // this scan's progress comes from the fusion, not the gyro
    private var cameraFromDevice = matrix_identity_double3x3
    private var orientationHint: OrientationHint?

    override init() {
        super.init()
        live.onOrbit = { [weak self] degrees in
            self?.dataQueue.async { [weak self] in
                guard let self, self.fusionProgress else { return }
                self.guide.updateProgress(degrees)
            }
        }
        live.onFrame = { [weak self] f in
            guard let self else { return }
            self.relief.push(model: f.pixels, width: f.width, height: f.height)
            DispatchQueue.main.async {        // publish changes only
                if self.liveTracking != f.tracking { self.liveTracking = f.tracking }
                if self.liveIntegrating != f.integrating { self.liveIntegrating = f.integrating }
            }
        }
    }

    // MARK: setup

    func start() {
        #if DEBUG && targetEnvironment(simulator)
        if startReplay() { return }
        #endif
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
        cameraReady = false
        sessionQueue.async { self.session.stopRunning() }
        motion.stop()
        // give the GPU memory back (a model being finished keeps it until it is done)
        dataQueue.async { self.livePrepared = false; self.live.release() }
    }

    /// Resume after the app comes back to the foreground.
    func resume() {
        sessionQueue.async { if self.configured, !self.session.isRunning { self.session.startRunning() } }
    }

    func chooseResolution(_ mode: ScanResolution) {
        guard cameraReady, !isRecording, resolution != mode, let device else { return }
        cameraReady = false
        colorSize = ""
        status = "Changing resolution…"
        sessionQueue.async {
            let running = self.session.isRunning
            if running { self.session.stopRunning() }
            self.session.beginConfiguration()
            do {
                try self.configureFormats(device, mode)
                self.session.commitConfiguration()
                UserDefaults.standard.set(mode.rawValue, forKey: ScanResolution.preference)
                DispatchQueue.main.async { self.resolution = mode }
            } catch {
                self.session.commitConfiguration()
                self.setStatus("Resolution unavailable. Keeping the previous setting.")
            }
            self.dataQueue.sync { self.reportedSize = false; self.livePrepared = false }
            if running { self.session.startRunning() }
        }
    }

    @discardableResult
    private func configureFormats(_ device: AVCaptureDevice, _ mode: ScanResolution) throws -> CMVideoDimensions {
        guard let (video, depth) = mode.formats(on: device) else { throw CaptureError.cannotAdd("depth format") }
        try device.lockForConfiguration()
        device.activeFormat = video
        device.activeDepthDataFormat = depth
        if video.videoSupportedFrameRateRanges.contains(where: { $0.minFrameRate <= 30 && $0.maxFrameRate >= 30 }) {
            device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 30)
        }
        device.unlockForConfiguration()
        dataQueue.sync { self.activeResolution = mode }
        return CMVideoFormatDescriptionGetDimensions(depth.formatDescription)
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
        session.automaticallyConfiguresApplicationAudioSession = false  // no audio: leave other apps' audio alone
        do {
            let input = try AVCaptureDeviceInput(device: device)
            guard session.canAddInput(input) else { throw CaptureError.cannotAdd("camera input") }
            session.addInput(input)

            videoOutput.automaticallyConfiguresOutputBufferDimensions = false
            videoOutput.deliversPreviewSizedOutputBuffers = false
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

            let dims = try configureFormats(device, ScanResolution.selected)
            session.commitConfiguration()

            let sync = AVCaptureDataOutputSynchronizer(dataOutputs: [videoOutput, depthOutput])
            sync.setDelegate(self, queue: dataQueue)
            synchronizer = sync
            configured = true
            session.startRunning()
            setStatus("Ready. Depth \(dims.width)×\(dims.height).")
            DispatchQueue.main.async {
                self.device = device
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
                self.relief.display = d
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

    /// "Exclude beyond" (metres): the depth view and the fusion ignore anything further.
    func setMaxDepth(_ d: Double) {
        relief.limit = Float(d)
        dataQueue.async { self.maxDepth = Float(d) }
    }

    // MARK: recording

    func toggleRecording(mode: TrackingMode) {
        #if DEBUG && targetEnvironment(simulator)
        if toggleReplay(mode) { return }
        #endif
        dataQueue.async {
            if self.recording {
                self.recording = false
                self.fusionProgress = false
                let w = self.writer
                self.writer = nil
                self.guide.finished()
                if let w { PendingModels.shared.begin(w.root) }
                w?.finish { url, err in
                    DispatchQueue.main.async {
                        self.isRecording = false
                        self.status = err.map { "Save failed: \($0)" } ?? "Saved \(url?.lastPathComponent ?? "")"
                    }
                }
                if let w {
                    self.live.finish(writer: w, resolution: self.activeResolution)
                    DispatchQueue.main.async { self.finishedScan = w.root }
                }
            } else {
                do {
                    let g = self.motion.latest()?.gravity
                    let maxDepth = Double(self.maxDepth)
                    self.writer = try SessionWriter(orientation: self.orientationHint, gravityAtStart: g, maxDepth: maxDepth, resolution: self.activeResolution, trackingMode: mode)
                    let cfd = SessionWriter.cameraFromDevice(self.orientationHint, gravity: g).matrix
                    self.cameraFromDevice = simd_double3x3(rows: cfd.map { SIMD3($0[0], $0[1], $0[2]) })
                    self.live.begin(maxDepth: maxDepth, mode: mode)
                    self.rawCount = 0
                    self.recording = true
                    self.fusionProgress = mode == .gpt
                    self.guide.begin()
                    self.relief.push(model: nil)
                    DispatchQueue.main.async {
                        self.liveTracking = true
                        self.liveIntegrating = mode == .claude
                        self.isRecording = true
                        self.progressDegrees = 0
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

        if !reportedSize, let colorBuffer {
            reportedSize = true
            let size = "\(CVPixelBufferGetWidth(colorBuffer))×\(CVPixelBufferGetHeight(colorBuffer))"
            DispatchQueue.main.async { self.colorSize = size }
        }
        relief.push(depth.depthDataMap)

        // live cues, every frame, recording or not
        let stats = DepthStats.measure(depth.depthDataMap)
        let m = motion.nearest(to: t, interpolate: writer?.trackingMode == .gpt)
        guide.update(distance: stats.centerMedian, validFraction: stats.validFraction, motion: m, time: t, gyroProgress: writer?.trackingMode != .gpt)

        if !livePrepared {
            livePrepared = true
            live.prepare(depth.cameraCalibrationData, width: CVPixelBufferGetWidth(depth.depthDataMap),
                         height: CVPixelBufferGetHeight(depth.depthDataMap))
            DispatchQueue.main.async { self.cameraReady = true }
        }

        report(stats.centerMedian)

        guard recording, let writer else { return }
        rawCount += 1
        guard rawCount % keepEveryNth == 0 else { return }
        writer.append(depthData: depth, color: colorBuffer, time: t, motion: m)
        var gCam: SIMD3<Double>?
        if let g = m?.gravity, simd_length(g) > 0 { gCam = simd_normalize(cameraFromDevice * g) }
        // the same attitude and time the session saves for this frame (FusionSession.gyro)
        let gyro = m.map { GyroSample(R: simd_double3x3($0.quaternion) * cameraFromDevice.transpose, t: t) }
        live.push(depth.depthDataMap, frame: writer.frameCount - 1, gravityCamera: gCam, gyro: gyro, time: t)
    }

    /// Tell the screen about distance and progress, only when what it shows would change.
    func report(_ distance: Float) {
        uiThrottle += 1
        guard uiThrottle % 3 == 0 else { return }
        let next = guide.cue(distance, limit: maxDepth, now: shownCue)
        if next != shownCue {
            shownCue = next
            DispatchQueue.main.async { self.cue = next }
        }
        let degrees = guide.progressDegrees
        if abs(degrees - shownDegrees) >= 2.5 {
            shownDegrees = degrees
            DispatchQueue.main.async { self.progressDegrees = degrees }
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
