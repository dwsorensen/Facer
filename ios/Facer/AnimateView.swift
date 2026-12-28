// The model as a character on the phone: expressions, mouth sliders, control points, and speech
// or song playback. The face itself is ios/Character, shared with the Mac viewer.

import AVFoundation
import SwiftUI
import UniformTypeIdentifiers

/// Controls over the lower part of the screen; the face stays visible and turnable above.
struct AnimateSheet: View {
    @ObservedObject var actor: FaceActor
    @ObservedObject private var studio = VoiceStudio.shared
    enum Tab: String, CaseIterable { case perform = "Perform", voice = "Voice", expression = "Expression", mouth = "Mouth" }
    @Environment(\.scenePhase) private var scenePhase
    @State private var tab = Tab.perform
    @State private var importing = false
    @State private var vocalsOnly = false
    @State private var importError: String?

    static let height: CGFloat = 340

    var body: some View {
        VStack(spacing: 14) {
            Picker("Controls", selection: $tab) {
                ForEach(Tab.allCases, id: \.self) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented)
            .disabled(actor.recording || studio.recording != nil)
            if let error = importError ?? actor.expressionError {
                Text(error).font(.caption).foregroundStyle(.orange).frame(maxWidth: .infinity, alignment: .leading)
            }
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    switch tab {
                    case .perform: perform
                    case .voice: VoicePanel(studio: studio, actor: actor)
                    case .expression: expression
                    case .mouth: mouth
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 20).padding(.bottom, 12)
            }
            .scrollIndicators(.hidden)
            .scrollDismissesKeyboard(.interactively)
            .padding(.horizontal, -20)      // so switches and sliders aren't clipped at the edge
        }
        .padding(.horizontal, 20)
        .padding(.top, 24)
        .disabled(actor.message != nil || actor.fitting)
        .overlay {
            if actor.message != nil || actor.fitting {
                HStack(spacing: 10) {
                    ProgressView().tint(.seafoam)
                    Text(actor.message ?? "Finding the face…").font(.footnote)
                }
                .padding(12).background(.ultraThinMaterial, in: Capsule())
            }
        }
        .onChange(of: scenePhase) { _, phase in if phase == .background { studio.cancelRecording() } }
        .fileImporter(isPresented: $importing, allowedContentTypes: [.audio]) { choose($0) }
    }

    // MARK: perform

    @ViewBuilder private var perform: some View {
        if actor.recording {
            recording
        } else if let song = actor.song {
            VStack(alignment: .leading, spacing: 2) {
                Text(song.deletingPathExtension().lastPathComponent).font(.subheadline.weight(.semibold)).lineLimit(1)
                if let vocals = actor.vocals {
                    Text("Mouth follows " + vocals.lastPathComponent).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }
            }
            HStack(spacing: 18) {
                Button { actor.singing ? actor.pause() : actor.play() } label: {
                    Image(systemName: actor.singing ? "pause.fill" : "play.fill").font(.title2).frame(width: 44, height: 44)
                }.accessibilityLabel(actor.singing ? "Pause" : "Play")
                Button { actor.stopSinging(restore: true) } label: {
                    Image(systemName: "stop.fill").font(.title3).frame(width: 44, height: 44)
                }.accessibilityLabel("Stop")
                Slider(value: Binding(get: { actor.songTime }, set: { actor.seek($0) }), in: 0...max(0.1, actor.songDuration))
                    .accessibilityLabel("Song position")
                Text(clock(actor.songTime) + " / " + clock(actor.songDuration))
                    .font(.caption.monospacedDigit()).foregroundStyle(.secondary).fixedSize()
            }
            slider("Mouth strength", actor.singStrength.formatted(.percent.precision(.fractionLength(0))),
                   $actor.singStrength, 0.3...1.6)
            HStack {
                Button("Other File…") { pick(vocals: false) }
                if !actor.recorded {
                    Button(actor.vocals == nil ? "Vocal Track…" : "Other Vocals…") { pick(vocals: true) }
                }
                Button(actor.recorded ? "Record Again" : "Record", systemImage: "mic.fill", action: record)
            }
            .buttonStyle(.bordered).font(.subheadline)
        } else {
            Button { pick(vocals: false) } label: {
                Label("Choose Speech or Song…", systemImage: "waveform").frame(maxWidth: .infinity, minHeight: 32)
            }
            .buttonStyle(.borderedProminent).foregroundStyle(.black)
            Button(action: record) {
                Label("Record a Line", systemImage: "mic.fill").frame(maxWidth: .infinity, minHeight: 32)
            }
            .buttonStyle(.bordered)
            Text("The mouth shapes follow the sounds in the voice. Clean speech or vocal-only tracks work best; in a full mix, instruments move the mouth too.")
                .font(.caption).foregroundStyle(.secondary)
        }
        Toggle(isOn: Binding(get: { actor.idle }, set: actor.setIdle)) {
            VStack(alignment: .leading, spacing: 2) {
                Text("Idle motion").font(.subheadline.weight(.semibold))
                Text("Blinks, glances and head sway while nothing plays.").font(.caption).foregroundStyle(.secondary)
            }
        }
        .accessibilityLabel("Idle motion")
    }

    @ViewBuilder private var recording: some View {
        HStack(spacing: 12) {
            Image(systemName: "mic.fill").foregroundStyle(.red)
            ProgressView(value: actor.recordLevel).tint(.red).accessibilityLabel("Microphone level")
            Text(clock(actor.recordTime)).font(.subheadline.monospacedDigit()).foregroundStyle(.secondary)
        }
        .frame(minHeight: 32)
        HStack {
            Button { actor.cancelRecording() } label: { Text("Cancel").frame(maxWidth: .infinity, minHeight: 32) }
                .buttonStyle(.bordered)
            Button { actor.finishRecording() } label: { Text("Done").frame(maxWidth: .infinity, minHeight: 32) }
                .buttonStyle(.borderedProminent).foregroundStyle(.black)
        }
        Text("Say your line, then tap Done to hear it back from the model. The recording isn’t saved.")
            .font(.caption).foregroundStyle(.secondary)
    }

    private func record() {
        importError = nil
        actor.startRecording()
    }

    private func pick(vocals: Bool) {
        importError = nil
        vocalsOnly = vocals
        importing = true
    }

    private func choose(_ result: Result<URL, Error>) {
        do {
            let url = try AnimateSheet.copy(result.get())
            if vocalsOnly, let song = actor.song { actor.loadSong(song, vocals: url) } else { actor.loadSong(url, vocals: nil) }
        } catch { importError = "Couldn’t open that file. " + error.localizedDescription }
    }

    /// Files are only readable while the picker's permission lasts, so play from a copy.
    static func copy(_ url: URL) throws -> URL {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("Perform/" + UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let copy = folder.appendingPathComponent(url.lastPathComponent)
        try FileManager.default.copyItem(at: url, to: copy)
        return copy
    }

    /// Delete the copies once nothing plays them.
    static func cleanCopies() {
        try? FileManager.default.removeItem(at: FileManager.default.temporaryDirectory.appendingPathComponent("Perform"))
    }

    // MARK: expression

    @ViewBuilder private var expression: some View {
        LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 6), count: 5), spacing: 6) {
            ForEach(Expression.allCases, id: \.self) { item in
                let active = actor.expression == item && !actor.edited
                Button { actor.select(item) } label: {
                    Text(item.rawValue).font(.caption.weight(.medium)).lineLimit(1).minimumScaleFactor(0.8)
                        .frame(maxWidth: .infinity, minHeight: 38)
                        .foregroundStyle(active ? Color.black : Color.primary)
                        .background(active ? Color.seafoam : Color.white.opacity(0.08), in: RoundedRectangle(cornerRadius: 10))
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(active ? .isSelected : [])
            }
        }
        slider("Intensity", actor.intensity.formatted(.percent.precision(.fractionLength(0))),
               Binding(get: { actor.intensity }, set: actor.setIntensity), 0...1)
            .disabled(!actor.posed)
        points
        Text("STL files keep the original shape.").font(.caption).foregroundStyle(.secondary)
    }

    @ViewBuilder private var points: some View {
        Toggle(isOn: Binding(get: { actor.showPoints }, set: actor.setShowPoints)) {
            VStack(alignment: .leading, spacing: 2) {
                Text("Control points").font(.subheadline.weight(.semibold))
                Text(actor.edited ? "Custom pose. Double-tap a point to put it back. Neutral clears all."
                                  : "Drag a point on the face to move it. The skin follows.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .accessibilityLabel("Control points")
    }

    // MARK: mouth

    @ViewBuilder private var mouth: some View {
        ForEach(MouthControls.names, id: \.0) { name, key, range in
            slider(name, actor.mouth[keyPath: key].formatted(.number.precision(.fractionLength(2))),
                   Binding(get: { Double(actor.mouth[keyPath: key]) }, set: { actor.setMouth(key, Float($0)) }),
                   Double(range.lowerBound)...Double(range.upperBound))
        }
        Button("Reset Mouth") { actor.resetMouth() }
            .font(.subheadline).frame(maxWidth: .infinity).disabled(actor.mouth.isZero)
    }

    private func slider(_ title: String, _ value: String, _ v: Binding<Double>, _ range: ClosedRange<Double>) -> some View {
        VStack(spacing: 2) {
            HStack {
                Text(title).font(.subheadline.weight(.semibold))
                Spacer()
                Text(value).font(.subheadline.monospacedDigit()).foregroundStyle(.secondary)
            }
            Slider(value: v, in: range).accessibilityLabel(title)
        }
    }

    private func clock(_ t: Double) -> String {
        let s = Int(max(0, t))
        return String(format: "%d:%02d", s / 60, s % 60)
    }
}

/// The way into the sheet, with play and pause beside it once a song is loaded.
struct AnimateButton: View {
    @ObservedObject var actor: FaceActor
    let open: () -> Void

    var body: some View {
        HStack(spacing: 0) {
            if actor.song != nil {
                Button { actor.singing ? actor.pause() : actor.play() } label: {
                    Image(systemName: actor.singing ? "pause.fill" : "play.fill").frame(width: 48, height: 44)
                }.accessibilityLabel(actor.singing ? "Pause" : "Play")
                Divider().frame(height: 20)
            }
            Button(action: open) {
                Label("Animate", systemImage: "face.smiling").font(.subheadline.weight(.semibold))
                    .padding(.horizontal, 18).frame(height: 44).contentShape(Rectangle())
            }
        }
        .foregroundStyle(.white)
        .background(.ultraThinMaterial, in: Capsule())
        .overlay(Capsule().strokeBorder(.white.opacity(0.08)))
    }
}

/// The handle being dragged and how far it has moved.
struct HandleReadout: View {
    @ObservedObject var actor: FaceActor
    var body: some View {
        if actor.showPoints, let info = actor.handleInfo {
            Text(info).font(.footnote.monospacedDigit())
                .padding(.horizontal, 12).padding(.vertical, 7).background(.ultraThinMaterial, in: Capsule())
        }
    }
}
