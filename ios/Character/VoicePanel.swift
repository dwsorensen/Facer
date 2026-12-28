import SwiftUI

/// Type a line, and the face says it in a cloned voice. The same panel serves the phone's sheet
/// and the Mac's inspector.
struct VoicePanel: View {
    @ObservedObject var studio: VoiceStudio
    @ObservedObject var actor: FaceActor
    @State private var key = ""
    @State private var changingKey = false
    @State private var deleting: ClonedVoice?
    @FocusState private var typing: Bool

    /// Something ordinary to read for the sample: about 25 seconds.
    static let passage = "Most mornings I make coffee before I do anything else. While the water heats up, I look out the window and try to guess the weather. I am wrong about half the time, which is no better than a coin. Then I sit down, open my notebook, and write three things I want to finish. Some days I get to all of them. Other days, well, there is always tomorrow."

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let error = studio.error {
                Text(error).font(.caption).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
            }
            if let busy = studio.busy {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text(busy).font(.subheadline)
                    Spacer()
                    Button("Cancel") { studio.cancel() }.buttonStyle(.bordered).controlSize(.small)
                }
            }
            Group {
                if !studio.hasKey || changingKey { keyEntry }
                else if studio.draft != nil { newVoice }
                else { speak; clips }
            }
            .disabled(studio.busy != nil || actor.recording)
        }
        .onAppear { studio.open() }
        .onDisappear { studio.cancelRecording(); studio.typing = false }
        .onChange(of: typing) { studio.typing = typing }
        .onChange(of: studio.hasKey) { key = ""; changingKey = false }
        .confirmationDialog("Delete “\(deleting?.name ?? "")”?", isPresented: Binding(get: { deleting != nil }, set: { if !$0 { deleting = nil } }),
                            titleVisibility: .visible, presenting: deleting) { voice in
            Button("Delete Voice", role: .destructive) { studio.delete(voice) }
        } message: { _ in
            Text("This deletes the voice at Google and its recordings on this device. Clips already made stay.")
        }
    }

    // MARK: the key

    @ViewBuilder private var keyEntry: some View {
        Text("Google API Key").font(.subheadline.weight(.semibold))
        SecureField("Paste your key", text: $key).textFieldStyle(.roundedBorder).focused($typing).autocorrectionDisabled()
            .onSubmit(useKey)
        HStack {
            Button("Save Key", action: useKey).modifier(Prominent())
                .disabled(key.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            if studio.hasKey { Button("Cancel") { key = ""; changingKey = false }.buttonStyle(.bordered) }
            Spacer()
            if let page = URL(string: "https://aistudio.google.com/apikey") { Link("Get a Key", destination: page).font(.subheadline) }
        }
        note("The key is kept in this device’s Keychain and sent only to Google. Cloning voices needs a Google project with billing turned on; Google charges for each clip.")
    }

    private func useKey() {
        typing = false
        studio.useKey(key)
        if changingKey { key = ""; changingKey = false }
    }

    // MARK: speaking

    @ViewBuilder private var speak: some View {
        HStack {
            if studio.voices.isEmpty {
                Text("No voices yet").font(.subheadline).foregroundStyle(.secondary)
            } else {
                Picker("Voice", selection: $studio.chosen) {
                    ForEach(studio.voices) { Text($0.name).tag(Optional($0.id)) }
                }
                .labelsHidden()
            }
            Spacer()
            Menu {
                Button("New Voice…", systemImage: "plus") { studio.error = nil; studio.draft = .init() }
                Button("Reload Voices", systemImage: "arrow.clockwise") { studio.refresh() }
                if let voice = studio.voices.first(where: { $0.id == studio.chosen }) {
                    Button("Delete “\(voice.name)”…", systemImage: "trash", role: .destructive) { deleting = voice }
                }
                Divider()
                Button("Change API Key…", systemImage: "key") { changingKey = true }
                Button("Delete API Key", systemImage: "key.slash", role: .destructive) { studio.deleteKey() }
            } label: { Label("Voice Options", systemImage: "ellipsis.circle").labelStyle(.iconOnly) }
            .fixedSize()
        }
        ForEach(studio.missing) { voice in
            HStack {
                Text("“\(voice.name)” isn’t at Google any more.").font(.caption).foregroundStyle(.secondary)
                Spacer()
                Button("Make Again") { studio.remake(voice) }
                Button("Delete", role: .destructive) { deleting = voice }
            }
            .buttonStyle(.bordered).controlSize(.small)
        }
        if studio.voices.isEmpty {
            Button { studio.error = nil; studio.draft = .init() } label: {
                Label("Clone a Voice…", systemImage: "person.wave.2").frame(maxWidth: .infinity, minHeight: Self.tall)
            }
            .modifier(Prominent())
        } else {
            TextField("What should it say?", text: $studio.text, axis: .vertical).lineLimit(3...8)
                .textFieldStyle(.roundedBorder).focused($typing)
            TextField("How to say it (optional)", text: $studio.style)
                .textFieldStyle(.roundedBorder).focused($typing)
            Button {
                typing = false
                actor.pause()
                studio.speak { actor.loadSong($0, vocals: nil) }
            } label: { Label("Speak", systemImage: "waveform").frame(maxWidth: .infinity, minHeight: Self.tall) }
            .modifier(Prominent()).disabled(!studio.canSpeak)
            if studio.text.count > VoiceCloud.longestText {
                Text("\(studio.text.count) characters. The limit is \(VoiceCloud.longestText).").font(.caption).foregroundStyle(.orange)
            } else {
                note("How to say it: a few words, like “tired, sarcastic”. The text itself can include <laugh>, <sigh> or <short pause>.")
            }
        }
    }

    @ViewBuilder private var clips: some View {
        if !studio.clips.isEmpty {
            Text("Clips").font(.subheadline.weight(.semibold))
            ForEach(studio.clips) { clip in
                let url = studio.url(clip), loaded = actor.song == url, on = loaded && actor.singing
                HStack(spacing: 10) {
                    Button {
                        if on { actor.pause() } else if loaded { actor.play() } else { actor.loadSong(url, vocals: nil) }
                    } label: { Image(systemName: on ? "pause.fill" : "play.fill").frame(width: 26, height: Self.tall) }
                    .accessibilityLabel((on ? "Pause " : "Play ") + clip.text)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(clip.text).font(.subheadline).lineLimit(1)
                        Text("\(clip.voice), \(clip.seconds.formatted(.number.precision(.fractionLength(1)))) s").font(.caption).foregroundStyle(.secondary).lineLimit(1)
                    }
                    Spacer(minLength: 4)
                    ShareLink(item: url) { Image(systemName: "square.and.arrow.up") }.accessibilityLabel("Share clip")
                    Button { if loaded { actor.forgetSong() }; studio.delete(clip) } label: { Image(systemName: "trash") }
                        .foregroundStyle(.secondary).accessibilityLabel("Delete clip")
                }
                .buttonStyle(.borderless)
            }
        }
    }

    // MARK: a new voice

    @ViewBuilder private var newVoice: some View {
        let draft = Binding(get: { studio.draft ?? .init() }, set: { if studio.draft != nil { studio.draft = $0 } })
        Text("New Voice").font(.subheadline.weight(.semibold))
        TextField("Name", text: draft.name).textFieldStyle(.roundedBorder).focused($typing).disabled(studio.recording != nil)
        take(.sample, "1. Record 10 to 30 seconds", Self.passage, done: draft.wrappedValue.sample,
             hint: "Read this, or just talk. Use a quiet room.")
        take(.consent, "2. Record the consent sentence", VoiceCloud.consent, done: draft.wrappedValue.consent,
             hint: "The same person must read this, word for word. Google compares the two voices.")
        Toggle("Keep the recordings on this device", isOn: draft.keep).font(.subheadline)
        note("Both recordings are sent to Google, which stores the voice in your project. A kept copy lets you make the voice again.")
        HStack {
            Button("Cancel") { studio.cancelRecording(); studio.draft = nil; studio.error = nil }.buttonStyle(.bordered)
            Button { typing = false; studio.createVoice() } label: { Text("Make Voice").frame(maxWidth: .infinity) }
                .modifier(Prominent()).disabled(!draft.wrappedValue.ready || studio.recording != nil)
        }
    }

    @ViewBuilder private func take(_ kind: VoiceStudio.Take, _ title: String, _ words: String, done: Data?, hint: String) -> some View {
        HStack {
            Text(title).font(.subheadline.weight(.semibold))
            Spacer()
            if done != nil, studio.recording != kind { Image(systemName: "checkmark.circle.fill").foregroundStyle(.tint).accessibilityLabel("Recorded") }
        }
        if studio.recording == kind || done == nil {
            Text(words).font(.callout).padding(10).frame(maxWidth: .infinity, alignment: .leading)
                .background(.white.opacity(0.07), in: RoundedRectangle(cornerRadius: 8)).fixedSize(horizontal: false, vertical: true)
        }
        if studio.recording == kind {
            HStack(spacing: 10) {
                Image(systemName: "mic.fill").foregroundStyle(.red)
                ProgressView(value: studio.recordLevel).tint(.red).accessibilityLabel("Microphone level")
                Text(String(format: "%.0f s", studio.recordTime)).font(.subheadline.monospacedDigit()).foregroundStyle(.secondary)
                Button("Done") { studio.finishRecording() }.modifier(Prominent())
                    .disabled(kind == .sample && studio.recordTime < VoiceCloud.sample.lowerBound)
            }
        } else {
            Button(done == nil ? "Record" : "Record Again", systemImage: "mic.fill") {
                typing = false
                actor.pause()
                studio.startRecording(kind)
            }
            .buttonStyle(.bordered).disabled(studio.recording != nil)
            if done == nil { note(hint) }
        }
    }

    private func note(_ text: String) -> some View {
        Text(text).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
    }

    #if os(iOS)
    private static let tall: CGFloat = 32
    #else
    private static let tall: CGFloat = 20
    #endif
}

/// Dark text on the bright tint, as elsewhere in the app, but readable when disabled.
private struct Prominent: ViewModifier {
    @Environment(\.isEnabled) private var enabled
    func body(content: Content) -> some View {
        #if os(iOS)
        content.buttonStyle(.borderedProminent).foregroundStyle(enabled ? AnyShapeStyle(.black) : AnyShapeStyle(.secondary))
        #else
        content.buttonStyle(.borderedProminent)     // macOS turns the button gray when the window isn't in front
        #endif
    }
}
