import AVFoundation
import Foundation

/// Cloned voices, for the Mac viewer and the phone: recording a new one, picking one, and turning
/// text into clips the face can speak. Voices live at Google; clips and the original recordings
/// live on this device.
@MainActor
final class VoiceStudio: ObservableObject {
    static let shared = VoiceStudio()

    /// A generated line, in its own folder with its audio.
    struct Clip: Codable, Identifiable, Equatable {
        var id = UUID()
        var text: String, style: String, voice: String
        var date = Date()
        var seconds: Double
        var file: String
    }

    /// A voice being made: two takes, kept in memory until Google has accepted them.
    struct Draft {
        var name = ""
        var sample: Data?, consent: Data?
        /// Keep the takes on this device, to make the voice again if Google drops it.
        var keep = true
        var ready: Bool { sample != nil && consent != nil && !name.trimmingCharacters(in: .whitespaces).isEmpty }
    }
    enum Take { case sample, consent }

    enum Failure: Error, CustomStringConvertible {
        case short(Double), file
        var description: String {
            switch self {
            case .short(let s): return String(format: "That was %.0f seconds. Google needs at least %.0f.", s, VoiceCloud.sample.lowerBound)
            case .file: return "Couldn’t save the file on this device."
            }
        }
    }

    @Published private(set) var hasKey: Bool
    @Published private(set) var voices: [ClonedVoice] = []
    /// Voices whose recordings are here but which this key's project no longer has.
    @Published private(set) var missing: [ClonedVoice] = []
    @Published var chosen: String? { didSet { defaults.set(chosen, forKey: "clonedVoice") } }
    @Published var text = ""
    @Published var style = ""
    @Published private(set) var clips: [Clip] = []
    @Published var draft: Draft?
    /// What is being waited for, if anything.
    @Published private(set) var busy: String?
    @Published var error: String?
    /// A text field has the keyboard: single-key shortcuts must stay out of the way.
    @Published var typing = false
    @Published private(set) var recording: Take?
    @Published private(set) var recordTime = 0.0
    @Published private(set) var recordLevel: Float = 0

    private let folder: URL, keys: KeyStore, session: URLSession, defaults: UserDefaults
    private var recorder: LineRecorder?
    private var meter: Timer?
    private var asking = false
    /// Counts cancellations, so a recording that was still asking for the microphone doesn't start late.
    private var attempt = 0
    private var work: Task<Void, Never>?
    private var refreshed = false

    init(folder: URL? = nil, keys: KeyStore = KeyStore(), session: URLSession = VoiceCloud.session(), defaults: UserDefaults = .standard) {
        self.folder = folder ?? URL.applicationSupportDirectory.appendingPathComponent("Facer/Voices")
        self.keys = keys
        self.session = session
        self.defaults = defaults
        hasKey = keys.saved
        chosen = defaults.string(forKey: "clonedVoice")
        clips = Self.folders(in: self.folder.appendingPathComponent("Clips")).compactMap { Self.load(Clip.self, $0) }
            .sorted { $0.date > $1.date }
    }

    // MARK: requests

    /// One request at a time; the panel shows what it is and can cancel it.
    private func run(_ what: String, _ job: @escaping @MainActor (VoiceCloud) async throws -> Void) {
        guard busy == nil else { return }
        busy = what
        error = nil
        work = Task {
            do {
                let keys = keys
                let key = try await Task.detached { try keys.read() }.value
                try await job(VoiceCloud(key: key, session: session))
            } catch { report(error) }
            busy = nil
        }
    }

    private func report(_ e: Error) {
        if e is CancellationError || (e as? URLError)?.code == .cancelled { return }
        switch e {
        case is Failure, is VoiceCloud.Failure, is KeyStore.Failure, is LineRecorder.Failure, is SpeechTrack.Failure: error = String(describing: e)
        case let e as URLError where e.code == .notConnectedToInternet || e.code == .networkConnectionLost: error = "No internet connection."
        case let e as URLError where e.code == .timedOut: error = "Google took too long to answer. Try again."
        default: error = e.localizedDescription
        }
    }

    func cancel() { work?.cancel() }
    /// For tests: wait for the request in progress.
    func settle() async { await work?.value }

    /// Try the key with Google, then save it. A key that doesn't work isn't kept.
    func useKey(_ typed: String) {
        let key = typed.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, busy == nil else { return }
        busy = "Checking the key…"
        error = nil
        work = Task {
            do {
                let found = try await VoiceCloud(key: key, session: session).voices()
                let keys = keys
                try await Task.detached { try keys.save(key) }.value
                hasKey = true
                show(found)
            } catch { report(error) }
            busy = nil
        }
    }

    func deleteKey() {
        do { try keys.delete() } catch { report(error); return }
        hasKey = false
        voices = []
        missing = []
        refreshed = false
    }

    /// The panel appeared: fetch the voices once.
    func open() { if hasKey, !refreshed { refresh() } }

    func refresh() { run("Getting your voices…") { [self] in show(try await $0.voices()) } }

    private func show(_ found: [ClonedVoice]) {
        refreshed = true
        voices = found
        missing = Self.folders(in: takes).compactMap { Self.load(ClonedVoice.self, $0) }
            .filter { kept in !found.contains { $0.id == kept.id } }
        if !found.contains(where: { $0.id == chosen }) { chosen = found.first?.id }
    }

    // MARK: speaking

    var canSpeak: Bool {
        chosen != nil && !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && text.count <= VoiceCloud.longestText
    }

    /// Turn the text into a clip, keep it, and hand over its audio file.
    func speak(then play: @escaping @MainActor (URL) -> Void) {
        guard canSpeak, let voice = voices.first(where: { $0.id == chosen }) else { return }
        let text = text.trimmingCharacters(in: .whitespacesAndNewlines), style = style.trimmingCharacters(in: .whitespacesAndNewlines)
        run("Making the clip…") { [self] cloud in
            let audio = try await cloud.speak(text, style: style, voice: voice.id)
            var clip = Clip(text: text, style: style, voice: voice.name, seconds: 0, file: Self.fileName(text))
            let own = url(clip).deletingLastPathComponent()
            do {
                try FileManager.default.createDirectory(at: own, withIntermediateDirectories: true)
                try audio.write(to: url(clip), options: .atomic)
                let file = try AVAudioFile(forReading: url(clip))
                clip.seconds = Double(file.length) / file.processingFormat.sampleRate
                try Self.save(clip, own)
            } catch {
                try? FileManager.default.removeItem(at: own)
                throw Failure.file
            }
            clips.insert(clip, at: 0)
            play(url(clip))
        }
    }

    func url(_ clip: Clip) -> URL { folder.appendingPathComponent("Clips/\(clip.id.uuidString)/\(clip.file)") }

    func delete(_ clip: Clip) {
        try? FileManager.default.removeItem(at: url(clip).deletingLastPathComponent())
        clips.removeAll { $0.id == clip.id }
    }

    /// The first words of the text: the player and shared files show this name.
    static func fileName(_ text: String) -> String {
        let words = text.map { $0.isLetter || $0.isNumber || $0 == "'" || $0 == "’" ? $0 : " " }
        let short = String(words).split(separator: " ").prefix(7).joined(separator: " ").prefix(48)
        return (short.isEmpty ? "Clip" : String(short)).trimmingCharacters(in: .whitespaces) + ".wav"
    }

    // MARK: making a voice

    private var takes: URL { folder.appendingPathComponent("Recordings") }

    func createVoice() {
        guard let d = draft, d.ready, let sample = d.sample, let consent = d.consent else { return }
        let name = d.name.trimmingCharacters(in: .whitespaces)
        run("Making the voice…") { [self] cloud in
            let voice = try await cloud.create(name: name, sample: sample, consent: consent)
            draft = nil
            add(voice)
            if d.keep { try keep(voice, sample: sample, consent: consent) }
        }
    }

    /// Make a voice Google has dropped again, from the recordings kept here.
    func remake(_ old: ClonedVoice) {
        let own = takes.appendingPathComponent(old.id)
        guard let sample = try? Data(contentsOf: own.appendingPathComponent("sample.wav")),
              let consent = try? Data(contentsOf: own.appendingPathComponent("consent.wav")) else { error = Failure.file.description; return }
        run("Making the voice…") { [self] cloud in
            let voice = try await cloud.create(name: old.name, sample: sample, consent: consent)
            add(voice)
            try keep(voice, sample: sample, consent: consent)
            forget(old)
        }
    }

    /// Delete a voice at Google, and its recordings here.
    func delete(_ voice: ClonedVoice) {
        guard voices.contains(voice) else { forget(voice); return }
        run("Deleting the voice…") { [self] cloud in
            try await cloud.delete(voice.id)
            voices.removeAll { $0.id == voice.id }
            if chosen == voice.id { chosen = voices.first?.id }
            forget(voice)
        }
    }

    private func add(_ voice: ClonedVoice) {
        voices.insert(voice, at: 0)
        chosen = voice.id
    }

    private func forget(_ voice: ClonedVoice) {
        try? FileManager.default.removeItem(at: takes.appendingPathComponent(voice.id))
        missing.removeAll { $0.id == voice.id }
    }

    private func keep(_ voice: ClonedVoice, sample: Data, consent: Data) throws {
        var own = takes.appendingPathComponent(voice.id)
        do {
            try FileManager.default.createDirectory(at: own, withIntermediateDirectories: true)
            var here = URLResourceValues()
            here.isExcludedFromBackup = true        // the recordings stay on this device
            try own.setResourceValues(here)
            try sample.write(to: own.appendingPathComponent("sample.wav"), options: .atomic)
            try consent.write(to: own.appendingPathComponent("consent.wav"), options: .atomic)
            try Self.save(voice, own)
        } catch { throw Failure.file }
    }

    // MARK: recording

    func startRecording(_ take: Take) {
        guard draft != nil, recording == nil, !asking, busy == nil else { return }
        error = nil
        asking = true
        let mine = attempt
        Task {
            let allowed = await LineRecorder.allowed()
            asking = false
            guard mine == attempt, draft != nil, recording == nil else { return }
            do {
                guard allowed else { throw LineRecorder.Failure.denied }
                recorder = try LineRecorder()
                recordTime = 0
                recordLevel = 0
                recording = take
                watch()
            } catch {
                quiet()
                report(error)
            }
        }
    }

    private func watch() {
        let t = Timer(timeInterval: 1 / 20, repeats: true) { [weak self] _ in MainActor.assumeIsolated { self?.listen() } }
        RunLoop.main.add(t, forMode: .common)
        meter = t
    }

    private func listen() {
        guard let recorder else { return }
        guard recorder.running, recorder.time < VoiceCloud.sample.upperBound - 0.2 else { finishRecording(); return }
        recordTime = recorder.time
        recordLevel = recorder.level()
    }

    func finishRecording() {
        guard let recorder, let take = recording else { return }
        end()
        do {
            let url = try recorder.finish()
            defer { LineRecorder.discard(url) }
            try accept(take, SpeechTrack.samples(url, rate: Wave.rate))
        } catch { report(error) }
        quiet()
    }

    /// The take as Google wants it: 24 kHz, one channel, 16 bits.
    func accept(_ take: Take, _ samples: [Float]) throws {
        let seconds = Double(samples.count) / Wave.rate
        if take == .sample, seconds < VoiceCloud.sample.lowerBound { throw Failure.short(seconds) }
        let wave = Wave.data(samples)
        if take == .sample { draft?.sample = wave } else { draft?.consent = wave }
    }

    func cancelRecording() {
        attempt += 1
        guard let recorder else { return }
        end()
        recorder.cancel()
        quiet()
    }

    private func end() {
        meter?.invalidate()
        meter = nil
        recorder = nil
        recording = nil
    }

    private func quiet() {
        #if os(iOS)
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        #endif
    }

    // MARK: files

    private static func folders(in url: URL) -> [URL] {
        (try? FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: nil)) ?? []
    }
    private static func load<T: Decodable>(_ type: T.Type, _ own: URL) -> T? {
        (try? Data(contentsOf: own.appendingPathComponent("about.json"))).flatMap { try? JSONDecoder().decode(type, from: $0) }
    }
    private static func save<T: Encodable>(_ value: T, _ own: URL) throws {
        try JSONEncoder().encode(value).write(to: own.appendingPathComponent("about.json"), options: .atomic)
    }
}

/// A plain WAV file, with nothing in it but the format and the samples.
enum Wave {
    static let rate = 24000.0

    static func data(_ samples: [Float]) -> Data {
        func bytes<T: FixedWidthInteger>(_ v: T) -> Data { withUnsafeBytes(of: v.littleEndian) { Data($0) } }
        let pcm = samples.map { Int16(max(-1, min(1, $0)) * 32767).littleEndian }.withUnsafeBytes { Data($0) }
        var d = Data("RIFF".utf8) + bytes(UInt32(36 + pcm.count)) + Data("WAVEfmt ".utf8)
        d += bytes(UInt32(16)) + bytes(UInt16(1)) + bytes(UInt16(1))                 // integer samples, one channel
        d += bytes(UInt32(rate)) + bytes(UInt32(rate) * 2) + bytes(UInt16(2)) + bytes(UInt16(16))
        return d + Data("data".utf8) + bytes(UInt32(pcm.count)) + pcm
    }
}
