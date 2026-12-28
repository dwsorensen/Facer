import AVFoundation
import XCTest
@testable import Facer

/// The talking character: what the phone needs from its bundle and files. How it looks is checked
/// with the Mac viewer's --mouth-check, which draws with the same code.
final class CharacterTests: XCTestCase {
    /// One second of a buzzy, vowel-like tone between half seconds of silence.
    private func voice() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("tone-\(UUID().uuidString).wav")
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 44100, channels: 1))
        let n = AVAudioFrameCount(88200)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: n))
        buffer.frameLength = n
        let out = try XCTUnwrap(buffer.floatChannelData)[0]
        for i in 0..<Int(n) {
            let t = Float(i) / 44100
            var s: Float = 0
            if t > 0.5, t < 1.5 { for h in 1...20 { s += sin(2 * .pi * 120 * Float(h) * t) / Float(h) } }
            out[i] = s * 0.2
        }
        let file = try AVAudioFile(forWriting: url, settings: format.settings)
        try file.write(from: buffer)
        return url
    }

    func testVoiceMovesTheMouthAndSilenceDoesNot() throws {
        let track = try SpeechTrack.analyze(voice())     // reads Visemes.bin from the app
        XCTAssertEqual(track.duration, 2, accuracy: 0.05)
        XCTAssertEqual(track.shapes.count, track.frames * SpeechTrack.count)
        for i in 0..<track.frames {
            let sum = track.shapes[(i * SpeechTrack.count)..<((i + 1) * SpeechTrack.count)].reduce(0, +)
            XCTAssertEqual(sum, 1, accuracy: 0.001)
        }
        let silence = SpeechTrack.Viseme.sil.rawValue
        XCTAssertGreaterThan(track.shapes[20 * SpeechTrack.count + silence], 0.8)
        XCTAssertLessThan(track.shapes[100 * SpeechTrack.count + silence], 0.2)
        let performer = Performer(track)
        let chin = FaceHandle.chin.rawValue
        let quiet = -performer.state(at: 0.1).handles[chin].y, loud = -performer.state(at: 1.0).handles[chin].y
        XCTAssertLessThan(quiet, 1)
        XCTAssertGreaterThan(loud, quiet + 1)            // millimetres
    }

    func testUnreadableAudioIsReported() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("not-audio.mp3")
        try Data("hello".utf8).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        XCTAssertThrowsError(try SpeechTrack.analyze(url))
    }

    func testPickedFilesAreCopiedAndCleaned() throws {
        let source = try voice()
        let a = try AnimateSheet.copy(source), b = try AnimateSheet.copy(source)     // same name twice
        XCTAssertNotEqual(a, b)
        XCTAssertEqual(a.lastPathComponent, source.lastPathComponent)
        XCTAssertEqual(try Data(contentsOf: a), try Data(contentsOf: source))
        AnimateSheet.cleanCopies()
        XCTAssertFalse(FileManager.default.fileExists(atPath: a.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: source.path))
    }

    /// Takes leave no file behind. The simulator may pass on real sound or silence, depending on
    /// its microphone permission, so either outcome of `finish` is right.
    @MainActor func testRecordingIsTemporary() async throws {
        let take = try LineRecorder()
        XCTAssertTrue(take.running)
        try await Task.sleep(for: .milliseconds(400))
        XCTAssertTrue(FileManager.default.fileExists(atPath: take.url.path))
        XCTAssertGreaterThan(take.time, 0.1)
        if let heard = try? take.finish() {
            XCTAssertGreaterThan(try SpeechTrack.samples(heard, rate: 16000).count, 1600)
            LineRecorder.discard(heard)
        }                                    // silence: `finish` has deleted it
        XCTAssertFalse(take.running)
        XCTAssertFalse(FileManager.default.fileExists(atPath: take.url.path))

        let dropped = try LineRecorder()
        dropped.cancel()
        XCTAssertFalse(FileManager.default.fileExists(atPath: dropped.url.path))
    }

    func testIdleOnlyMovesGently() {
        let idle = Performer(idle: 60)
        for k in 0..<600 {
            let s = idle.state(at: Double(k) / 10)
            XCTAssertLessThan(abs(s.head.x) + abs(s.head.y) + abs(s.head.z), 0.35)       // radians
            XCTAssertEqual(s.seal, 1)
        }
    }

    @MainActor func testActorWithoutAModelStaysQuiet() {
        let actor = FaceActor()
        actor.select(.smile)
        actor.setMouth(\.open, 1)
        actor.loadSong(URL(fileURLWithPath: "/nowhere.mp3"), vocals: nil)
        XCTAssertEqual(actor.expression, .neutral)
        XCTAssertNil(actor.song)
        XCTAssertNil(actor.message)
        XCTAssertFalse(actor.singing)
        actor.forget()
    }
}
