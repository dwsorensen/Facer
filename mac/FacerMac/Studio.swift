import SwiftUI

struct Studio: View {
    @StateObject var viewer: Viewer
    let inspector: Bool

    init(scan: Scan, inspector: Bool) {
        _viewer = StateObject(wrappedValue: Viewer(scan))
        self.inspector = inspector
    }

    var body: some View {
        content.onReceive(NotificationCenter.default.publisher(for: Library.performed)) { note in
            if let url = note.object as? URL { viewer.actor.loadSong(url, vocals: nil) }
        }
    }

    private var content: some View {
        HStack(spacing: 0) {
            VStack(spacing: 0) {
                ZStack {
                    RadialGradient(colors: [Color(white: 0.18), Color(white: 0.052)],
                                   center: .center, startRadius: 15, endRadius: 490)
                    if let portrait = viewer.portrait {
                        CanvasView(view: viewer.canvas, portrait: portrait, mode: viewer.mode, spinning: viewer.spinning)
                    }
                    if let failure = viewer.failure {
                        ContentUnavailableView("View unavailable", systemImage: "cube.transparent",
                                               description: Text(failure))
                    }
                    VStack(spacing: 12) {
                        HStack {
                            Label(viewer.frames ? "Depth frame" : "3D model", systemImage: viewer.frames ? "square.stack.3d.up" : "cube")
                                .foregroundStyle(mint)
                            Spacer()
                            if let info = viewer.actor.handleInfo, (viewer.message ?? viewer.actor.message) == nil {
                                Text(info).monospacedDigit()
                                    .padding(.horizontal, 10).padding(.vertical, 5)
                                    .background(.black.opacity(0.6), in: Capsule())
                            }
                            if let text = (viewer.message ?? viewer.actor.message) {
                                ProgressView().controlSize(.small)
                                Text(text)
                            }
                        }.font(.callout.weight(.medium)).shadow(radius: 4)
                        if let error = viewer.colorError ?? viewer.actor.expressionError { Text(error).padding(8).background(.black.opacity(0.7), in: Capsule()) }
                        Spacer()
                        if viewer.portrait != nil {
                            if viewer.mode == .coverage {
                                HStack {
                                    Circle().fill(.orange).frame(width: 7)
                                    Text("Low confidence or filled")
                                }.font(.caption).padding(8).background(.black.opacity(0.6), in: Capsule())
                            }
                            WalkHint(walker: viewer.walker)
                            tools
                        }
                    }.padding(20)
                }
                if viewer.frames && viewer.scan.frames > 0 {
                    Divider()
                    frameBar
                }
            }
            if inspector {
                Divider()
                Inspector(actor: viewer.actor, viewer: viewer).frame(width: 235)
            }
        }
        .onAppear { viewer.load() }
        .onDisappear { viewer.cancel() }
        .onChange(of: viewer.frames) { viewer.load() }
        .onChange(of: viewer.frameIndex) { viewer.load() }
    }

    var tools: some View {
        HStack(spacing: 14) {
            Picker("Surface", selection: Binding(get: { viewer.mode }, set: { viewer.setMode($0) })) {
                Text("Clay").tag(Surface.clay)
                Text("Color").tag(Surface.color)
                if !viewer.frames {
                    Text("Character").tag(Surface.character)
                    Text("Coverage").tag(Surface.coverage)
                }
            }.labelsHidden().pickerStyle(.segmented).fixedSize()
            Divider().frame(height: 18)
            Button { viewer.spinning.toggle() } label: {
                Image(systemName: viewer.spinning ? "pause.fill" : "play.fill")
                    .foregroundStyle(viewer.spinning ? mint : .white)
            }.help("Turntable")
            if !viewer.frames, viewer.portrait?.mesh != nil {
                Button { viewer.walker.toggle() } label: {
                    Image(systemName: "figure.walk").foregroundStyle(viewer.walker.on ? mint : .white)
                }.help(viewer.walker.on ? "Stop walking" : "Walk around").disabled(viewer.walker.busy)
            }
            Button { viewer.canvas.scale(by: 0.8) } label: { Image(systemName: "minus.magnifyingglass") }.help("Zoom out")
            Button { viewer.canvas.scale(by: 1.25) } label: { Image(systemName: "plus.magnifyingglass") }.help("Zoom in")
            Button { viewer.spinning = false; viewer.canvas.preset(0) } label: {
                Image(systemName: "viewfinder")
            }.help("Reset view  ⌘0").keyboardShortcut("0")
        }.font(.system(size: 14)).buttonStyle(.plain)
            .padding(.leading, 10).padding(.trailing, 16).padding(.vertical, 10)
            .background(.regularMaterial, in: Capsule())
            .overlay(Capsule().stroke(.white.opacity(0.12)))
            .shadow(color: .black.opacity(0.25), radius: 10, y: 5)
    }

    var frameBar: some View {
        let last = viewer.scan.frames - 1
        return HStack(spacing: 12) {
            Button { viewer.frameIndex -= 1 } label: { Image(systemName: "chevron.left") }
                .disabled(viewer.frameIndex <= 0)
            if last > 0 {
                Slider(value: Binding(get: { Double(viewer.frameIndex) },
                                      set: { viewer.frameIndex = Int($0) }), in: 0...Double(last), step: 1)
            }
            Button { viewer.frameIndex += 1 } label: { Image(systemName: "chevron.right") }
                .disabled(viewer.frameIndex >= last)
            Text("\(viewer.frameIndex + 1) / \(last + 1)").monospacedDigit()
        }.buttonStyle(.plain).padding(18)
    }
}

struct Inspector: View {
    @ObservedObject var actor: FaceActor
    @ObservedObject var viewer: Viewer
    @ObservedObject private var studio = VoiceStudio.shared
    /// Closed at first: opening it reads the API key, which can make macOS ask for permission.
    @State private var voiceOpen = false
    var scan: Scan { viewer.scan }

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    SectionTitle("Source")
                    Picker("Source", selection: $viewer.frames) {
                        Text("Model").tag(false)
                        Text("Depth Frames").tag(true)
                    }.pickerStyle(.segmented).labelsHidden()
                        .disabled(scan.model == nil || scan.frames == 0)
                    Divider()
                    if !viewer.frames, viewer.portrait?.mesh != nil {
                        expressions
                        Divider()
                        mouth
                        Divider()
                        sing
                        Divider()
                        voice
                        Divider()
                        WalkPanel(walker: viewer.walker)
                        Divider()
                    }
                    SectionTitle("Camera")
                    HStack(spacing: 5) {
                        ForEach(["Left", "Front", "Right", "Back"], id: \.self) { name in
                            Button {
                                viewer.spinning = false
                                viewer.canvas.preset(name == "Front" ? 0 : name == "Left" ? -90 : name == "Right" ? 90 : 180)
                            } label: { Text(name).frame(maxWidth: .infinity) }
                        }
                    }.controlSize(.small).disabled(viewer.portrait == nil)
                    VStack(spacing: 7) {
                        row("Orbit", "Drag")
                        row("Pan", "Shift + drag")
                        row("Zoom", "Scroll or pinch")
                        row("Reset", "Double-click")
                        if viewer.actor.showPoints { row("Move point", "Drag a dot") }
                    }.font(.callout)
                    Divider()
                    SectionTitle("Capture")
                    VStack(spacing: 9) {
                        row("Frames", scan.frames.formatted())
                        if let seconds = scan.duration { row("Duration", String(format: "%.1f s", seconds)) }
                        if let info = scan.model, !viewer.frames {
                            row("Tracked", (info.frames - info.lostFrames).formatted())
                            row("Median fit", String(format: "%.2f mm", info.medianFitMM))
                        }
                    }
                    Divider()
                    SectionTitle("Geometry")
                    VStack(spacing: 9) {
                        if let p = viewer.portrait {
                            row("Vertices", (p.mesh?.vertices.count ?? p.frame?.positions.count ?? 0).formatted())
                            row("Triangles", (p.mesh?.faces.count ?? p.frame?.triangleCount ?? 0).formatted())
                        }
                        if let info = scan.model, !viewer.frames {
                            if let voxel = info.detailVoxelMM { row("Detail grid", String(format: "%.2f mm", voxel)) }
                            if info.settings?.preview == true { row("Surface", "Live") }
                            else { row("Filled", String(format: "%.1f%%", info.holeFilledPercent)) }
                            if info.sizeMM.count == 3 {
                                ForEach(0..<3, id: \.self) { i in
                                    row(["Width","Depth","Height"][i], String(format: "%.1f mm", info.sizeMM[i]))
                                }
                            }
                        }
                    }
                }.padding(18)
            }
            Divider()
            Menu {
                Button("Save View as PNG…") { viewer.export(.png) }
                Divider()
                if !viewer.frames { Button("Export STL…") { viewer.export(.stl) } }
                Button(viewer.frames ? "Export Colored PLY…" : "Export Mesh PLY…") { viewer.export(.ply) }
            } label: {
                Label("Export", systemImage: "square.and.arrow.up").frame(maxWidth: .infinity)
            }.controlSize(.large).padding(16).disabled(viewer.portrait == nil || (viewer.message ?? viewer.actor.message) != nil)
        }
    }

    private var expressions: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                SectionTitle("Expressions")
                Spacer()
                if viewer.actor.fitting { ProgressView().controlSize(.small) }
            }
            LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 6) {
                ForEach(Expression.allCases, id: \.self) { item in
                    let active = viewer.actor.expression == item && !viewer.actor.edited
                    Button { viewer.actor.select(item) } label: {
                        Text(item.rawValue).font(.callout.weight(.medium))
                            .frame(maxWidth: .infinity, minHeight: 27)
                            .foregroundStyle(active ? Color.black : Color.primary)
                            .background(active ? mint : Color.white.opacity(0.08), in: RoundedRectangle(cornerRadius: 7))
                    }.buttonStyle(.plain)
                        .accessibilityAddTraits(active ? .isSelected : [])
                }
            }.disabled((viewer.message ?? viewer.actor.message) != nil || viewer.actor.fitting)
            Toggle("Show control points", isOn: Binding(get: { viewer.actor.showPoints }, set: viewer.actor.setShowPoints))
                .toggleStyle(.switch).controlSize(.small).font(.callout)
                .disabled(viewer.walker.on || (viewer.message ?? viewer.actor.message) != nil)
            if viewer.actor.showPoints {
                Text(viewer.actor.edited ? "Custom pose. Drag a point to move it, double-click to put it back. Neutral clears all."
                                   : "Drag a point to move it. The skin around it follows.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            row("Intensity", viewer.actor.intensity.formatted(.percent.precision(.fractionLength(0))))
                .font(.callout)
            Slider(value: Binding(get: { viewer.actor.intensity }, set: viewer.actor.setIntensity), in: 0...1)
                .accessibilityLabel("Expression intensity")
                .disabled(!viewer.actor.posed)
            if viewer.actor.posed {
                Text("PNG captures the expression. Mesh exports keep the original shape.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private var mouth: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                SectionTitle("Mouth")
                Spacer()
                if !viewer.actor.mouth.isZero {
                    Button("Reset") { viewer.actor.resetMouth() }.buttonStyle(.plain).font(.caption).foregroundStyle(mint)
                }
            }
            ForEach(MouthControls.names, id: \.0) { name, key, range in
                VStack(spacing: 2) {
                    row(name, viewer.actor.mouth[keyPath: key].formatted(.number.precision(.fractionLength(2))))
                        .font(.callout)
                    Slider(value: Binding(get: { Double(viewer.actor.mouth[keyPath: key]) },
                                          set: { viewer.actor.setMouth(key, Float($0)) }),
                           in: Double(range.lowerBound)...Double(range.upperBound))
                        .controlSize(.small)
                        .accessibilityLabel(name)
                }
            }
            Text("The lip points under Show control points move each lip separately; drag the jaw point to open.")
                .font(.caption).foregroundStyle(.secondary)
        }.disabled((viewer.message ?? viewer.actor.message) != nil || viewer.actor.fitting)
    }

    private var sing: some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack {
                SectionTitle("Perform")
                Spacer()
                Toggle("Idle motion", isOn: Binding(get: { viewer.actor.idle }, set: viewer.actor.setIdle))
                    .toggleStyle(.switch).controlSize(.mini).font(.caption).fixedSize()
                    .help("Blinks, glances and head sway while nothing is playing.")
            }
            if actor.recording {
                recording
            } else if let song = actor.song {
                Text(song.deletingPathExtension().lastPathComponent).font(.callout.weight(.medium)).lineLimit(2)
                if let vocals = viewer.actor.vocals {
                    Text("Mouth follows " + vocals.lastPathComponent).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }
                HStack(spacing: 12) {
                    Button { viewer.actor.singing ? viewer.actor.pause() : viewer.actor.play() } label: {
                        Image(systemName: viewer.actor.singing ? "pause.fill" : "play.fill").frame(width: 18)
                    }.keyboardShortcut(studio.typing ? nil : KeyboardShortcut(.space, modifiers: []))
                    Button { viewer.actor.stopSinging(restore: true) } label: { Image(systemName: "stop.fill") }
                    Spacer()
                    Text(clock(viewer.actor.songTime) + " / " + clock(viewer.actor.songDuration))
                        .monospacedDigit().font(.caption).foregroundStyle(.secondary)
                }.buttonStyle(.plain)
                Slider(value: Binding(get: { viewer.actor.songTime }, set: { viewer.actor.seek($0) }),
                       in: 0...max(0.1, viewer.actor.songDuration)).controlSize(.small)
                    .accessibilityLabel("Song position")
                row("Mouth strength", viewer.actor.singStrength.formatted(.percent.precision(.fractionLength(0)))).font(.callout)
                Slider(value: $actor.singStrength, in: 0.3...1.6).controlSize(.small)
                    .accessibilityLabel("Mouth strength")
                HStack {
                    Button("Other File…") { viewer.chooseSong() }
                    if !actor.recorded {
                        Button(viewer.actor.vocals == nil ? "Vocal Track…" : "Other Vocals…") { viewer.chooseSong(vocalsOnly: true) }
                            .help("A vocal-only version of the same song drives the mouth while the full mix plays.")
                    }
                }.controlSize(.small)
                Button { actor.startRecording() } label: {
                    Label(actor.recorded ? "Record Again" : "Record a Line", systemImage: "mic.fill")
                }.controlSize(.small)
            } else {
                Button { viewer.chooseSong() } label: {
                    Label("Choose Speech or Song…", systemImage: "waveform").frame(maxWidth: .infinity)
                }.controlSize(.regular)
                Button { actor.startRecording() } label: {
                    Label("Record a Line", systemImage: "mic.fill").frame(maxWidth: .infinity)
                }.controlSize(.regular)
                Text("The mouth shapes follow the sounds in the voice. Clean speech or vocal-only tracks work best; in a full mix, instruments move the mouth too.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }.disabled((viewer.message ?? viewer.actor.message) != nil || viewer.actor.fitting || studio.recording != nil)
    }

    private var voice: some View {
        VStack(alignment: .leading, spacing: 9) {
            Button { voiceOpen.toggle() } label: {
                HStack {
                    SectionTitle("Voice")
                    Spacer()
                    Image(systemName: voiceOpen ? "chevron.down" : "chevron.right").font(.caption).foregroundStyle(.secondary)
                }.contentShape(Rectangle())
            }.buttonStyle(.plain).accessibilityLabel(voiceOpen ? "Hide Voice" : "Show Voice")
            if voiceOpen { VoicePanel(studio: studio, actor: actor) }
            else { Text("Type a line and hear it in a cloned voice.").font(.caption).foregroundStyle(.secondary) }
        }.disabled((viewer.message ?? viewer.actor.message) != nil || viewer.actor.fitting)
    }

    @ViewBuilder private var recording: some View {
        HStack(spacing: 8) {
            Image(systemName: "mic.fill").foregroundStyle(.red)
            ProgressView(value: actor.recordLevel).tint(.red).accessibilityLabel("Microphone level")
            Text(clock(actor.recordTime)).monospacedDigit().font(.caption).foregroundStyle(.secondary)
        }
        HStack {
            Button("Cancel") { actor.cancelRecording() }
            Button("Done") { actor.finishRecording() }.buttonStyle(.borderedProminent)
        }
        Text("Say your line, then click Done to hear it back from the model. The recording isn’t saved.")
            .font(.caption).foregroundStyle(.secondary)
    }

    private func clock(_ t: Double) -> String {
        let s = Int(max(0, t))
        return String(format: "%d:%02d", s / 60, s % 60)
    }

    func row(_ title: String, _ value: String) -> some View {
        HStack {
            Text(title).foregroundStyle(.secondary)
            Spacer()
            Text(value).monospacedDigit()
        }
    }
}
