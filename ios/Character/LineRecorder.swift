import AVFoundation

/// One line spoken into the microphone. It goes to a scratch file that the actor reads into
/// memory and then deletes; nothing is kept.
@MainActor
final class LineRecorder {
    enum Failure: Error, CustomStringConvertible {
        case denied, unavailable, silent
        var description: String {
            switch self {
            case .denied:
                #if os(iOS)
                return "Facer can’t use the microphone. Allow it in Settings, under Facer."
                #else
                return "Facer can’t use the microphone. Allow it in System Settings > Privacy & Security > Microphone."
                #endif
            case .unavailable: return "Couldn’t start the microphone."
            case .silent: return "No voice heard. Check the microphone and try again."
            }
        }
    }

    static let limit = 300.0            // seconds
    static let name = "Recorded line"
    private static let folder = FileManager.default.temporaryDirectory.appendingPathComponent("Line")
    private let recorder: AVAudioRecorder
    let url: URL
    /// The loudest moment so far, in dB below full scale.
    private var peak: Float = -160

    /// Ask once; afterwards the system remembers the answer.
    static func allowed() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: return true
        case .notDetermined: return await AVCaptureDevice.requestAccess(for: .audio)
        default: return false
        }
    }

    /// Starts recording.
    init() throws {
        Self.clean()                    // a take left behind if the app quit during one
        let own = Self.folder.appendingPathComponent(UUID().uuidString)
        url = own.appendingPathComponent(Self.name + ".wav")
        do {
            try FileManager.default.createDirectory(at: own, withIntermediateDirectories: true)
            #if os(iOS)
            try AVAudioSession.sharedInstance().setCategory(.record)
            try AVAudioSession.sharedInstance().setActive(true)
            #endif
            recorder = try AVAudioRecorder(url: url, settings: [
                AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 44100.0, AVNumberOfChannelsKey: 1,
                AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false])
        } catch { Self.clean(); throw Failure.unavailable }
        recorder.isMeteringEnabled = true
        guard recorder.record(forDuration: Self.limit) else { Self.clean(); throw Failure.unavailable }
    }

    /// False once the limit is reached or something else took the microphone.
    var running: Bool { recorder.isRecording }
    var time: Double { recorder.currentTime }

    /// Loudness now, 0...1 over 50 dB.
    func level() -> Float {
        recorder.updateMeters()
        let db = recorder.averagePower(forChannel: 0)
        peak = max(peak, db)
        return min(1, max(0, (db + 50) / 50))
    }

    /// Close the file. Throws, and deletes it, if nobody spoke.
    func finish() throws -> URL {
        _ = level()
        recorder.stop()
        guard peak > -50 else { Self.discard(url); throw Failure.silent }
        return url
    }

    func cancel() {
        recorder.stop()
        Self.discard(url)
    }

    static func discard(_ take: URL) { try? FileManager.default.removeItem(at: take.deletingLastPathComponent()) }
    private static func clean() { try? FileManager.default.removeItem(at: folder) }
}
