import AVFoundation
import XCTest
@testable import Facer

/// Cloned voices, against a stand-in for Google: nothing here touches the network or costs money.
@MainActor final class VoiceTests: XCTestCase {
    private var folder: URL!
    private var keys: KeyStore!
    private var defaults: UserDefaults!
    private var suite = ""
    private let secret = "test-key-123"

    override func setUp() async throws {
        suite = "voice-tests-" + UUID().uuidString
        folder = FileManager.default.temporaryDirectory.appendingPathComponent(suite)
        keys = KeyStore(service: suite)
        defaults = UserDefaults(suiteName: suite)
        FakeGoogle.reset()
    }

    override func tearDown() async throws {
        try? keys.delete()
        try? FileManager.default.removeItem(at: folder)
        defaults.removePersistentDomain(forName: suite)
    }

    private func studio() -> VoiceStudio { VoiceStudio(folder: folder, keys: keys, session: FakeGoogle.session(), defaults: defaults) }
    private var cloud: VoiceCloud { VoiceCloud(key: secret, session: FakeGoogle.session()) }

    /// A buzzy, vowel-like tone.
    private func tone(_ seconds: Double) -> [Float] {
        (0..<Int(seconds * Wave.rate)).map { i in
            let t = Float(i) / Float(Wave.rate)
            return (1...20).reduce(Float(0)) { $0 + sin(2 * .pi * 120 * Float($1) * t) / Float($1) } * 0.2
        }
    }

    /// A studio with a working key and one voice.
    private func ready() async throws -> VoiceStudio {
        FakeGoogle.answer = { _ in (200, ["voices": [["id": "voice_a", "display_name": "Ann", "type": "replicated"]]]) }
        let s = studio()
        s.useKey("  \(secret)\n")
        await s.settle()
        XCTAssertNil(s.error)
        return s
    }

    private func spoken(_ audio: Data) -> [String: Any] {
        ["status": "completed", "steps": [["type": "model_output", "content": [["type": "audio", "mime_type": "audio/wav", "data": audio.base64EncodedString()]]]]]
    }

    // MARK: requests

    func testKeyTravelsOnlyInAHeaderToGoogle() async throws {
        FakeGoogle.answer = { _ in (200, [:]) }
        let none = try await cloud.voices()
        XCTAssertEqual(none, [])
        let r = try XCTUnwrap(FakeGoogle.seen.first)
        XCTAssertEqual(r.url?.scheme, "https")
        XCTAssertEqual(r.url?.host, "generativelanguage.googleapis.com")
        XCTAssertEqual(r.url?.path, "/v1beta/voices")
        XCTAssertEqual(r.value(forHTTPHeaderField: "x-goog-api-key"), secret)
        XCTAssertFalse(r.url!.absoluteString.contains(secret))
    }

    func testRedirectsAreNotFollowed() async throws {
        FakeGoogle.redirect = URL(string: "https://elsewhere.example/steal")
        do { _ = try await cloud.voices(); XCTFail("followed") } catch VoiceCloud.Failure.refused(let code, _) { XCTAssertEqual(code, 302) }
        XCTAssertEqual(FakeGoogle.seen.compactMap { $0.url?.host }, ["generativelanguage.googleapis.com"])
    }

    func testErrorsAreGooglesWordsWithoutTheKey() async throws {
        let error: [String: Any] = ["error": ["code": 400, "message": "Consent does not match. Key \(secret)."]]
        for body in [error, [error]] as [Any] {            // the speech endpoint wraps it in an array
            FakeGoogle.answer = { _ in (400, body) }
            do { _ = try await cloud.speak("Hi", style: "", voice: "voice_a"); XCTFail("no error") } catch {
                let text = String(describing: error)
                XCTAssertTrue(text.contains("Consent does not match"), text)
                XCTAssertFalse(text.contains(secret))
            }
        }
    }

    func testListReadsEveryPageAndDropsBadIDs() async throws {
        FakeGoogle.answer = { r in
            r.url!.query!.contains("page_token=next")
                ? (200, ["voices": [["id": "voice_b"], ["id": "../../oops"], ["id": ""]]])
                : (200, ["voices": [["id": "voice_a", "display_name": "Ann"]], "next_page_token": "next"])
        }
        let found = try await cloud.voices()
        XCTAssertEqual(found.map(\.id), ["voice_a", "voice_b"])
        XCTAssertEqual(found.map(\.name), ["Ann", "voice_b"])
    }

    // MARK: the key

    func testKeyIsTriedThenKeptInTheKeychainOnly() async throws {
        FakeGoogle.answer = { _ in (400, ["error": ["message": "API key not valid."]]) }
        let s = studio()
        XCTAssertFalse(s.hasKey)
        s.useKey(secret)
        await s.settle()
        XCTAssertFalse(s.hasKey)
        XCTAssertFalse(keys.saved)
        XCTAssertEqual(s.error, "Google said: API key not valid.")

        let good = try await ready()
        XCTAssertTrue(good.hasKey)
        XCTAssertEqual(try keys.read(), secret)
        XCTAssertEqual(good.voices.map(\.name), ["Ann"])
        XCTAssertFalse(String(describing: defaults.dictionaryRepresentation()).contains(secret))
        good.deleteKey()
        XCTAssertFalse(keys.saved)
        XCTAssertFalse(studio().hasKey)
    }

    // MARK: making a voice

    func testVoiceIsMadeKeptAndDeleted() async throws {
        let s = try await ready()
        s.draft = .init(name: " Bob ")
        XCTAssertThrowsError(try s.accept(.sample, tone(4)))          // Google needs 10 seconds
        try s.accept(.sample, tone(11))
        XCTAssertFalse(s.draft!.ready)
        try s.accept(.consent, tone(5))
        XCTAssertTrue(s.draft!.ready)

        FakeGoogle.seen = []
        FakeGoogle.answer = { _ in (200, ["id": "voice_b", "display_name": "Bob", "type": "replicated"]) }
        s.createVoice()
        await s.settle()
        XCTAssertNil(s.error)
        XCTAssertNil(s.draft)
        XCTAssertEqual(s.chosen, "voice_b")
        let sent = try XCTUnwrap(FakeGoogle.body(0)), voice = try XCTUnwrap(sent["voice"] as? [String: Any])
        XCTAssertEqual(sent["store"] as? Bool, true)
        XCTAssertEqual(voice["type"] as? String, "replicated")
        XCTAssertEqual(voice["display_name"] as? String, "Bob")
        let takes = try XCTUnwrap(voice["replicated"] as? [String: [String: String]])
        let sample = try XCTUnwrap(Data(base64Encoded: takes["source_audio"]!["data"]!))
        XCTAssertEqual(sample.count, 44 + 11 * 24000 * 2)             // plain header, 24 kHz, 16 bits, one channel
        XCTAssertEqual(takes["consent_audio"]?["mime_type"], "audio/wav")
        let own = folder.appendingPathComponent("Recordings/voice_b")
        XCTAssertEqual(try Data(contentsOf: own.appendingPathComponent("sample.wav")), sample)

        // Google drops it: it can be made again from the kept recordings.
        FakeGoogle.answer = { _ in (200, [:]) }
        s.refresh()
        await s.settle()
        XCTAssertEqual(s.missing.map(\.name), ["Bob"])
        XCTAssertNil(s.chosen)
        FakeGoogle.answer = { _ in (200, ["id": "voice_c"]) }
        s.remake(s.missing[0])
        await s.settle()
        XCTAssertEqual(s.voices.map(\.name), ["Bob"])
        XCTAssertEqual(s.missing, [])
        XCTAssertFalse(FileManager.default.fileExists(atPath: own.path))

        FakeGoogle.seen = []
        s.delete(s.voices[0])
        await s.settle()
        XCTAssertEqual(FakeGoogle.seen.first?.httpMethod, "DELETE")
        XCTAssertEqual(FakeGoogle.seen.first?.url?.path, "/v1beta/voices/voice_c")
        XCTAssertEqual(s.voices, [])
        XCTAssertFalse(FileManager.default.fileExists(atPath: folder.appendingPathComponent("Recordings/voice_c").path))
    }

    func testRecordingsAreNotKeptWhenAskedNotTo() async throws {
        let s = try await ready()
        s.draft = .init(name: "Bob", keep: false)
        try s.accept(.sample, tone(10))
        try s.accept(.consent, tone(3))
        FakeGoogle.answer = { _ in (200, ["id": "voice_b"]) }
        s.createVoice()
        await s.settle()
        XCTAssertEqual(s.chosen, "voice_b")
        XCTAssertFalse(FileManager.default.fileExists(atPath: folder.appendingPathComponent("Recordings").path))
    }

    func testRefusedVoiceKeepsTheTakes() async throws {
        let s = try await ready()
        s.draft = .init(name: "Bob")
        try s.accept(.sample, tone(10))
        try s.accept(.consent, tone(3))
        FakeGoogle.answer = { _ in (400, ["error": ["message": "The speakers do not match."]]) }
        s.createVoice()
        await s.settle()
        XCTAssertEqual(s.error, "Google said: The speakers do not match.")
        XCTAssertTrue(try XCTUnwrap(s.draft).ready)                    // try again without recording again
        XCTAssertEqual(s.voices.map(\.id), ["voice_a"])
    }

    // MARK: speaking

    func testTextBecomesASavedClipTheMouthCanFollow() async throws {
        let s = try await ready()
        s.text = "  Hello there, <laugh> how are you?\n"
        s.style = "tired"
        FakeGoogle.seen = []
        let audio = Wave.data(tone(2))
        FakeGoogle.answer = { [self] _ in (200, spoken(audio)) }
        var played: URL?
        s.speak { played = $0 }
        await s.settle()
        XCTAssertNil(s.error)

        XCTAssertEqual(FakeGoogle.seen.first?.url?.path, "/v1beta/interactions")
        let sent = try XCTUnwrap(FakeGoogle.body(0))
        XCTAssertEqual(sent["model"] as? String, "gemini-3.8-flash-tts")
        XCTAssertEqual(sent["store"] as? Bool, false)
        let line = try XCTUnwrap(((sent["input"] as? [[String: Any]])?.first?["content"] as? [[String: Any]])?.first)
        XCTAssertEqual(line["text"] as? String, "Hello there, <laugh> how are you?")
        XCTAssertEqual((line["annotations"] as? [[String: String]])?.first, ["type": "speech_metadata", "style": "tired"])
        XCTAssertEqual(((sent["generation_config"] as? [String: Any])?["speech_config"] as? [[String: String]])?.first, ["voice": "voice_a"])

        let url = try XCTUnwrap(played), clip = try XCTUnwrap(s.clips.first)
        XCTAssertEqual(url, s.url(clip))
        XCTAssertEqual(url.lastPathComponent, "Hello there laugh how are you.wav")
        XCTAssertEqual(clip.seconds, 2, accuracy: 0.01)
        XCTAssertEqual(try Data(contentsOf: url), audio)
        let track = try SpeechTrack.analyze(url)                       // what loadSong does with it
        XCTAssertLessThan(track.shapes[100 * SpeechTrack.count + SpeechTrack.Viseme.sil.rawValue], 0.2)

        let later = studio()                                            // the next launch
        XCTAssertEqual(later.clips.map(\.id), [clip.id])
        later.delete(clip)
        XCTAssertFalse(FileManager.default.fileExists(atPath: url.path))
        XCTAssertEqual(studio().clips, [])
    }

    func testNothingIsSavedWithoutAudio() async throws {
        let s = try await ready()
        s.text = "Hello"
        for reply in [["status": "completed", "steps": []], ["status": "incomplete"], spoken(Data("not audio".utf8))] as [[String: Any]] {
            FakeGoogle.answer = { _ in (200, reply) }
            s.speak { _ in XCTFail("played") }
            await s.settle()
            XCTAssertNotNil(s.error)
        }
        XCTAssertEqual(s.clips, [])
        s.text = String(repeating: "a", count: VoiceCloud.longestText + 1)
        XCTAssertFalse(s.canSpeak)
        s.text = "  "
        XCTAssertFalse(s.canSpeak)
    }

    func testOfflineIsExplainedInPlainWords() async throws {
        let s = try await ready()
        FakeGoogle.offline = true
        s.refresh()
        await s.settle()
        XCTAssertEqual(s.error, "No internet connection.")
        XCTAssertEqual(s.voices.map(\.name), ["Ann"])            // what was there stays
    }

    func testCancelIsQuiet() async throws {
        let s = try await ready()
        s.text = "Hello"
        FakeGoogle.stall = true
        s.speak { _ in XCTFail("played") }
        XCTAssertNotNil(s.busy)
        try await Task.sleep(for: .milliseconds(100))
        s.cancel()
        await s.settle()
        XCTAssertNil(s.busy)
        XCTAssertNil(s.error)
    }

    func testClipNames() {
        XCTAssertEqual(VoiceStudio.fileName("../../etc/passwd: a/b"), "etc passwd a b.wav")
        XCTAssertEqual(VoiceStudio.fileName("?!"), "Clip.wav")
        XCTAssertLessThanOrEqual(VoiceStudio.fileName(String(repeating: "word", count: 99)).count, 52)
    }
}

/// Answers requests in place of Google and remembers them.
final class FakeGoogle: URLProtocol {
    nonisolated(unsafe) static var answer: (URLRequest) -> (Int, Any) = { _ in (500, [:]) }
    nonisolated(unsafe) static var redirect: URL?
    nonisolated(unsafe) static var stall = false
    nonisolated(unsafe) static var offline = false
    nonisolated(unsafe) static var seen: [URLRequest] = []
    nonisolated(unsafe) private static var bodies: [Data] = []

    static func reset() { answer = { _ in (500, [:]) }; redirect = nil; stall = false; offline = false; seen = []; bodies = [] }
    static func session() -> URLSession {
        let c = URLSessionConfiguration.ephemeral
        c.protocolClasses = [FakeGoogle.self]
        return VoiceCloud.session(c)
    }
    /// The JSON sent, counted from the end of `seen`'s last reset.
    static func body(_ i: Int) -> [String: Any]? {
        bodies.suffix(seen.count).dropFirst(i).first.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
    }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}
    override func startLoading() {
        var data = Data()
        if let stream = request.httpBodyStream {
            stream.open()
            var chunk = [UInt8](repeating: 0, count: 65536)
            while case let n = stream.read(&chunk, maxLength: chunk.count), n > 0 { data.append(chunk, count: n) }
            stream.close()
        }
        Self.seen.append(request)
        Self.bodies.append(data)
        if Self.stall { return }
        if Self.offline { client?.urlProtocol(self, didFailWithError: URLError(.notConnectedToInternet)); return }
        if let to = Self.redirect, request.url?.host != to.host,
           let r = HTTPURLResponse(url: request.url!, statusCode: 302, httpVersion: nil, headerFields: ["Location": to.absoluteString]) {
            client?.urlProtocol(self, wasRedirectedTo: URLRequest(url: to), redirectResponse: r)
            client?.urlProtocol(self, didReceive: r, cacheStoragePolicy: .notAllowed)
            client?.urlProtocolDidFinishLoading(self)
            return
        }
        let (code, json) = Self.answer(request)
        client?.urlProtocol(self, didReceive: HTTPURLResponse(url: request.url!, statusCode: code, httpVersion: nil, headerFields: nil)!, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: try! JSONSerialization.data(withJSONObject: json))
        client?.urlProtocolDidFinishLoading(self)
    }
}
