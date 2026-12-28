import Foundation

/// A cloned voice stored in the user's Google project. Google deletes it after a year without use.
struct ClonedVoice: Codable, Identifiable, Equatable {
    let id: String
    var display_name: String?
    /// Letters, digits, _ and - only: the id becomes part of an address and a folder name.
    var valid: Bool { !id.isEmpty && id.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "_" || $0 == "-") } }
    var name: String { display_name.flatMap { $0.isEmpty ? nil : $0 } ?? id }
}

/// Google's text-to-speech with cloned voices, over its REST interface (v1beta).
/// Docs: ai.google.dev/gemini-api/docs/voice-replication and /speech-generation.
struct VoiceCloud {
    /// The one place that names the model. A newer one may need the voices made again.
    static let model = "gemini-3.8-flash-tts"
    static let host = "generativelanguage.googleapis.com"
    /// Google checks that the speaker says exactly this, in the same voice as the sample.
    static let consent = "I am the owner of this voice and I consent to Google using this voice to create a synthetic voice model."
    /// Accepted length of the voice sample, in seconds.
    static let sample = 10.0...30.0
    /// Below the model's limit of about 11 minutes of speech per request.
    static let longestText = 5000

    enum Failure: Error, CustomStringConvertible {
        case refused(Int, String), unexpected, cutShort
        var description: String {
            switch self {
            case .refused(401, _):
                return "Google didn’t accept the API key. A new key can take a minute to start working."
            case .refused(429, let why): return "Google’s rate limit was reached. Wait a minute and try again. " + why
            case .refused(500..., _): return "Google’s speech service has a problem right now. Try again in a minute."
            case .refused(_, let why): return "Google said: " + why
            case .unexpected: return "Google’s answer had no audio or voice in it. Try again."
            case .cutShort: return "That text is too long for one clip. Split it up."
            }
        }
    }

    let key: String
    var session = VoiceCloud.session()

    /// Keeps nothing on disk, and never follows a redirect: the key must not reach another server.
    static func session(_ configuration: URLSessionConfiguration = .ephemeral) -> URLSession {
        configuration.urlCache = nil
        configuration.httpCookieStorage = nil
        configuration.waitsForConnectivity = false
        return URLSession(configuration: configuration, delegate: NoRedirects(), delegateQueue: nil)
    }

    private final class NoRedirects: NSObject, URLSessionTaskDelegate {
        func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
            completionHandler(nil)
        }
    }

    // MARK: voices

    /// Needs two recordings (WAV) of the same person: a sample, and the consent sentence.
    func create(name: String, sample: Data, consent: Data) async throws -> ClonedVoice {
        func audio(_ d: Data) -> [String: String] { ["mime_type": "audio/wav", "data": d.base64EncodedString()] }
        let body: [String: Any] = ["store": true, "voice": [
            "model": Self.model, "type": "replicated", "display_name": name,
            "replicated": ["source_audio": audio(sample), "consent_audio": audio(consent)]] as [String: Any]]
        let data = try await send("POST", "voices", body: body, timeout: 120)
        guard let voice = try? JSONDecoder().decode(ClonedVoice.self, from: data), voice.valid else { throw Failure.unexpected }
        return ClonedVoice(id: voice.id, display_name: voice.display_name ?? name)
    }

    /// The cloned voices in this key's project, newest first.
    func voices() async throws -> [ClonedVoice] {
        struct Page: Decodable { var voices: [ClonedVoice]?; var next_page_token: String? }
        var all: [ClonedVoice] = [], token: String?
        repeat {
            var query = [URLQueryItem(name: "type", value: "replicated"), URLQueryItem(name: "page_size", value: "1000")]
            if let token { query.append(URLQueryItem(name: "page_token", value: token)) }
            let data = try await send("GET", "voices", query: query)
            guard let page = try? JSONDecoder().decode(Page.self, from: data) else { throw Failure.unexpected }
            all += (page.voices ?? []).filter(\.valid)
            token = page.next_page_token.flatMap { $0.isEmpty ? nil : $0 }
        } while token != nil && all.count < 1000
        return all
    }

    /// Fine if Google no longer has it.
    func delete(_ id: String) async throws {
        do { _ = try await send("DELETE", "voices/" + id) } catch Failure.refused(404, _) {}
    }

    // MARK: speech

    /// The text read aloud, exactly as written, as a WAV file. `style` directs the delivery.
    func speak(_ text: String, style: String, voice: String) async throws -> Data {
        var line: [String: Any] = ["type": "text", "text": text]
        if !style.isEmpty { line["annotations"] = [["type": "speech_metadata", "style": style]] }
        let body: [String: Any] = [
            "model": Self.model,
            "store": false,                 // otherwise Google keeps the text and audio for 55 days
            "input": [["type": "user_input", "content": [line]] as [String: Any]],
            "response_format": ["type": "audio", "mime_type": "audio/wav"],
            "generation_config": ["speech_config": [["voice": voice]]]]
        struct Reply: Decodable {
            struct Step: Decodable { var type: String?; var content: [Part]? }
            struct Part: Decodable { var type: String?; var data: String? }
            var status: String?
            var steps: [Step]?
        }
        let data = try await send("POST", "interactions", body: body, timeout: 300)
        guard let reply = try? JSONDecoder().decode(Reply.self, from: data) else { throw Failure.unexpected }
        if reply.status == "incomplete" { throw Failure.cutShort }
        let parts = (reply.steps ?? []).filter { $0.type == "model_output" }.flatMap { $0.content ?? [] }
        guard let audio = parts.last(where: { $0.type == "audio" })?.data.flatMap({ Data(base64Encoded: $0) }),
              audio.starts(with: Array("RIFF".utf8)) else { throw Failure.unexpected }
        return audio
    }

    // MARK: transport

    private func send(_ method: String, _ path: String, query: [URLQueryItem] = [], body: [String: Any]? = nil,
                      timeout: TimeInterval = 30) async throws -> Data {
        var url = URLComponents()
        url.scheme = "https"
        url.host = Self.host
        url.path = "/v1beta/" + path
        if !query.isEmpty { url.queryItems = query }
        guard let address = url.url else { throw Failure.unexpected }
        var request = URLRequest(url: address, timeoutInterval: timeout)
        request.httpMethod = method
        request.setValue(key, forHTTPHeaderField: "x-goog-api-key")
        if let body {
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = try JSONSerialization.data(withJSONObject: body)
        }
        let (data, response) = try await session.data(for: request)
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(code) else {
            let why = Self.reason(data) ?? "error \(code)"
            throw Failure.refused(code, key.isEmpty ? why : why.replacingOccurrences(of: key, with: "…"))
        }
        return data
    }

    /// Google's own explanation. Some endpoints wrap the error in an array.
    private static func reason(_ data: Data) -> String? {
        let json = try? JSONSerialization.jsonObject(with: data)
        let object = (json as? [String: Any]) ?? (json as? [[String: Any]])?.first
        return (object?["error"] as? [String: Any])?["message"] as? String
    }
}
