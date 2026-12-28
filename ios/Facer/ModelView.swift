// The 3D model viewer and editor. A model normally arrives finished from the live fusion; older
// scans (or "Rebuild") fuse every saved frame on the GPU. "Adjust" re-meshes the stored volume
// with another neck cut or smoothing, and saves for this scan.

import SceneKit
import SwiftUI

@MainActor
final class ModelEditor: ObservableObject {
    enum Phase: Equatable { case loading, finishing, fusing, refining, meshing, done, failed(String) }
    @Published var phase = Phase.loading
    @Published var done = 0
    @Published var total = 0
    @Published var lost = 0
    @Published var fitMM = 0.0
    @Published private(set) var mesh: FusedMesh?
    @Published var info: ModelInfo?
    @Published var compact = false
    @Published var sharing: ShareItem?
    @Published var preparingSTL = false
    private var exportFolder: URL?

    func share() {
        guard !preparingSTL else { return }
        preparingSTL = true
        let scan = self.scan
        task = Task {
            defer { preparingSTL = false }
            do {
                let url = try await Task.detached { try ModelStore.shareableSTL(scan) }.value
                exportFolder = url.deletingLastPathComponent()
                if Task.isCancelled { cleanExport(); return }
                sharing = ShareItem(url: url)
            } catch { editError = error.localizedDescription }
        }
    }

    func cleanExport() {
        if let exportFolder { try? FileManager.default.removeItem(at: exportFolder) }
        exportFolder = nil
    }

    func convert() {
        guard !compact, !remeshing, painting == nil else { return }
        let scan = self.scan
        actor.cancel()
        phase = .finishing
        task = Task {
            let worker = Task.detached(priority: .userInitiated) { try CompactScan.convert(scan) }
            let result = await withTaskCancellationHandler { await worker.result } onCancel: { worker.cancel() }
            guard !Task.isCancelled else { return }
            phase = .done
            compact = ModelStore.isCompact(scan)
            if case .failure(let error) = result { editError = "Raw scan kept. " + error.localizedDescription }
            else { portrait?.photo = nil; select(.color, automatic: true) }
        }
    }
    @Published private(set) var settings = AppSettings.mesh
    @Published var remeshing = false
    @Published var editError: String?
    @Published var display = Surface.clay { didSet { portrait?.display(display) } }
    /// The model on screen. New meshes go into the same scene, so the camera stays put.
    @Published private(set) var portrait: Portrait?
    /// Expressions, mouth, speech and song.
    let actor = FaceActor()
    @Published private(set) var painting: String?
    private var paintTask: Task<Void, Never>?
    private var paintID = UUID()

    func select(_ mode: Surface, automatic: Bool = false) {
        paintTask?.cancel()
        paintID = UUID()
        painting = nil
        display = mode
        guard mode.painted, let portrait, let mesh, !remeshing else { return }
        guard portrait.photo == nil else {
            if mode == .character { actor.prepare() }
            return
        }
        let scan = self.scan, id = paintID
        painting = "Preparing color…"
        paintTask = Task { [weak self] in
            let worker = Task.detached(priority: .userInitiated) { [weak self] in
                let surface = try PhotoPaint.surface(mesh, scan: scan) { [weak self] message in
                    Task { @MainActor in
                        guard let self, self.paintID == id, self.painting != nil else { return }
                        self.painting = message
                    }
                }
                try Task.checkCancellation()
                if !FileManager.default.fileExists(atPath: ModelStore.paintedThumb(scan).path) {
                    ModelStore.writeThumbnail(mesh, to: ModelStore.paintedThumb(scan), colors: surface)
                }
                return surface
            }
            let result = await withTaskCancellationHandler { await worker.result } onCancel: { worker.cancel() }
            guard let self, self.paintID == id, !Task.isCancelled else { return }
            self.painting = nil
            switch result {
            case .success(let rgb):
                portrait.photo = self.actor.fitted(rgb)
                portrait.display(mode)
                if mode == .character { self.actor.prepare() }
            case .failure(let error):
                self.display = .clay
                if !automatic { self.editError = String(describing: error) }
            }
        }
    }

    let scan: URL
    private var volume: FusedVolume?
    private var task: Task<Void, Never>?
    private var editTask: Task<Void, Never>?

    init(scan: URL) {
        self.scan = scan
        actor.loadPhoto = { [weak self] in
            guard let self else { return }
            if !self.display.painted { self.select(.color, automatic: true) }
            await self.paintTask?.value
        }
        actor.willPerform = { [weak self] in if self?.display == .color { self?.select(.character) } }
    }

    var fraction: Double { total > 0 ? Double(done) / Double(total) : 0 }

    func open(regenerate: Bool) {
        task = Task {
            if PendingModels.shared.isPending(scan) {
                phase = .finishing
                await PendingModels.shared.wait(scan)
            }
            guard !Task.isCancelled else { return }
            compact = ModelStore.isCompact(scan)
            editError = PendingModels.shared.takeWarning(scan)
            if regenerate && !compact {
                rebuild(using: AppSettings.mesh)
                return
            }
            let scan = self.scan
            if let (m, i) = await Task.detached(priority: .userInitiated, operation: { ModelStore.load(scan) }).value {
                guard !Task.isCancelled else { return }
                show(m, i)
                select(.color, automatic: true)
                settings = i.settings ?? .python
                phase = .done
            } else if compact {
                phase = .failed("Couldn’t read the compact model.")
            } else if !Task.isCancelled {
                rebuild()
            }
        }
    }

    private func show(_ m: FusedMesh, _ i: ModelInfo) {
        actor.forget()
        if let portrait { portrait.replace(mesh: m) } else { portrait = Portrait(mesh: m) }
        actor.portrait = portrait
        mesh = m
        info = i
    }

    /// Fuse every saved frame again.
    func rebuild(using requested: MeshSettings? = nil) {
        guard !remeshing, !compact else { return }
        actor.cancel()
        select(.clay)
        editTask?.cancel()
        volume = nil
        task?.cancel()
        done = 0; lost = 0; fitMM = 0; total = 0
        phase = .fusing
        let scan = self.scan, s = requested ?? settings
        task = Task { [weak self] in
            let worker = Task.detached(priority: .userInitiated) { () -> Result<(FusedMesh, ModelInfo, FusedVolume), Error> in
                Result { try ModelBuilder.rebuild(scan, settings: s, progress: { d, t, l, fit in
                    Task { @MainActor in
                        guard let self else { return }
                        self.done = d; self.total = t; self.lost = l; self.fitMM = fit
                        if d == t { self.phase = .meshing }
                    }
                }, refining: { d, t in
                    Task { @MainActor in
                        guard let self else { return }
                        self.done = d; self.total = t
                        self.phase = d >= t ? .meshing : .refining
                    }
                }) }
            }
            let result = await withTaskCancellationHandler {
                await worker.value
            } onCancel: { worker.cancel() }
            guard let self, !Task.isCancelled else { return }
            switch result {
            case .success(let (m, i, v)):
                self.settings = s
                self.volume = v
                self.show(m, i)
                self.select(.color, automatic: true)
                self.phase = .done
            case .failure(let e):
                if self.mesh != nil {
                    self.phase = .done
                    self.editError = "\(e)"
                } else {
                    self.phase = .failed("\(e)")
                }
            }
        }
    }

    /// New settings: re-mesh shortly after the last change (slider drags come in bursts).
    func apply(_ s: MeshSettings) {
        guard s != settings else { return }
        actor.cancel()
        if display.painted { select(.clay) }
        remeshing = true
        settings = s
        AppSettings.mesh = s
        let previous = editTask
        previous?.cancel()
        editTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(350))
            await previous?.value                // one re-mesh at a time
            guard let self, !Task.isCancelled, let info = self.info else { return }
            defer { if self.settings == s { self.remeshing = false } }
            let scan = self.scan
            if self.volume == nil {
                self.volume = await Task.detached(priority: .userInitiated) { () -> FusedVolume? in
                    guard let d = try? Data(contentsOf: ModelStore.volume(scan)) else { return nil }
                    return try? StoredVolume(data: d)
                }.value
            }
            guard let vol = self.volume else {
                // built before volumes were kept: fuse the frames again with the new settings
                self.remeshing = false
                if self.compact { self.editError = "Couldn’t load the editable volume."; return }
                self.rebuild()
                return
            }
            let r = await Task.detached(priority: .userInitiated) {
                Result { try ModelBuilder.remesh(vol, settings: s, scan: scan, previous: info) }
            }.value
            guard !Task.isCancelled, self.settings == s else { return }
            switch r {
            case .success(let (m, i)): self.show(m, i)
            case .failure(let e): self.editError = "\(e)"
            }
        }
    }

    func cancel() {
        task?.cancel()
        actor.forget()
        select(.clay)
        AnimateSheet.cleanCopies()
    }
}

struct ModelItem: Identifiable {
    let id = UUID()
    let scan: URL
    var regenerate = false
}

struct ModelView: View {
    let scan: URL
    let regenerate: Bool
    @Environment(\.dismiss) private var dismiss
    @StateObject private var editor: ModelEditor
    @ObservedObject private var favorites = ScanFavorites.shared
    @State private var adjusting = false
    @State private var animating = false
    @Environment(\.scenePhase) private var scenePhase
    @State private var confirmingCompact = false

    init(scan: URL, regenerate: Bool = false) {
        self.regenerate = regenerate
        self.scan = scan
        _editor = StateObject(wrappedValue: ModelEditor(scan: scan))
    }

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            switch editor.phase {
            case .done:
                if let portrait = editor.portrait {
                    ModelSceneView(portrait: portrait, actor: editor.actor)
                        .ignoresSafeArea()
                        .overlay(alignment: .bottom) {
                            // no hard edge beside a sheet's rounded corners
                            LinearGradient(colors: [.clear, .black], startPoint: .top, endPoint: .bottom)
                                .frame(height: 70).opacity(adjusting || animating ? 1 : 0).allowsHitTesting(false)
                        }
                        // keep the model above the sheets
                        .padding(.bottom, adjusting ? 230 : animating ? AnimateSheet.height - 20 : 0)
                        .animation(.spring(response: 0.35, dampingFraction: 0.9), value: adjusting || animating)
                        .overlay(alignment: .top) {
                            if let message = editor.painting {
                                HStack {
                                    ProgressView().tint(.seafoam)
                                    Text(message).font(.footnote.monospacedDigit())
                                    Button("Cancel") { editor.select(.clay) }
                                }.padding(12).background(.ultraThinMaterial, in: Capsule()).padding(.top, 64)
                            } else if editor.remeshing {
                                ProgressView().tint(.seafoam).padding(10).background(.ultraThinMaterial, in: Circle()).padding(.top, 64)
                            } else {
                                HandleReadout(actor: editor.actor).padding(.top, 64)
                            }
                        }
                }
            case .failed(let msg):
                VStack(spacing: 14) {
                    Image(systemName: "exclamationmark.triangle").font(.largeTitle).foregroundStyle(.orange)
                    Text(msg).multilineTextAlignment(.center).foregroundStyle(.secondary)
                    if !editor.compact { Button("Try Again") { editor.rebuild() }.buttonStyle(.bordered) }
                }
                .padding(32)
            default:
                progress
            }
        }
        .overlay(alignment: .top) { topBar }
        .overlay(alignment: .bottom) {
            if editor.phase == .done {
                VStack(spacing: 10) {
                    AnimateButton(actor: editor.actor) { animating = true }
                        .disabled(editor.remeshing || editor.painting != nil)
                    bottomBar
                }
            }
        }
        .tint(.seafoam)
        .preferredColorScheme(.dark)
        .sheet(isPresented: $adjusting) {
            AdjustSheet(editor: editor)
                .tint(.seafoam)
                .presentationDetents([.height(250), .medium])
                .presentationBackgroundInteraction(.enabled(upThrough: .medium))
                .presentationBackground(Color.panel)
                .presentationCornerRadius(28)
        }
        .sheet(isPresented: $animating, onDismiss: { editor.actor.finishRecording() }) {
            AnimateSheet(actor: editor.actor)
                .tint(.seafoam)
                .presentationDetents([.height(AnimateSheet.height), .large])
                .presentationBackgroundInteraction(.enabled(upThrough: .height(AnimateSheet.height)))
                .presentationBackground(Color.panel)
                .presentationCornerRadius(28)
        }
        .onChange(of: scenePhase) { _, phase in if phase == .background { editor.actor.suspend() } }
        .sheet(item: $editor.sharing, onDismiss: editor.cleanExport) { ActivityView(items: [$0.url]) }
        .confirmationDialog("Save Model & Delete Raw Scan?", isPresented: $confirmingCompact, titleVisibility: .visible) {
            Button("Delete Raw Scan", role: .destructive) { editor.convert() }
        } message: { Text(CompactScan.warning) }
        .alert("Scan", isPresented: Binding(get: { editor.editError != nil }, set: { if !$0 { editor.editError = nil } })) {
            Button("OK") {}
        } message: { Text(editor.editError ?? "") }
        .task { editor.open(regenerate: regenerate) }
        .onDisappear { editor.cancel() }
    }

    private var topBar: some View {
        HStack {
            GlassButton(icon: "xmark") { editor.cancel(); dismiss() }
            Spacer()
            Text(ScanInfo.title(scan.lastPathComponent))
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(.white.opacity(0.9))
            Spacer()
            let starred = favorites.names.contains(scan.lastPathComponent)
            Button { favorites.toggle(scan.lastPathComponent) } label: {
                Image(systemName: starred ? "star.fill" : "star")
                    .foregroundStyle(starred ? Color.yellow : Color.white)
                    .frame(width: 44, height: 44).background(.ultraThinMaterial, in: Circle())
            }.accessibilityLabel(starred ? "Remove favorite" : "Favorite")
            if editor.preparingSTL {
                ProgressView().frame(width: 44, height: 44)
            } else if editor.phase == .done {
                Button { editor.share() } label: { GlassLabel(icon: "square.and.arrow.up") }
                    .disabled(editor.remeshing).accessibilityLabel("Share STL")
            } else {
                Color.clear.frame(width: 44, height: 44)
            }
        }
        .padding(.horizontal, 16)
        .padding(.top, 6)
    }

    private var bottomBar: some View {
        HStack(spacing: 4) {
            Picker("Surface", selection: Binding(get: { editor.display }, set: { editor.select($0) })) {
                ForEach(Surface.allCases, id: \.self) { mode in Text(mode.rawValue).tag(mode) }
            }
            .pickerStyle(.segmented)
            .disabled(editor.remeshing)
            Button { adjusting = true } label: {
                Image(systemName: "slider.horizontal.3").frame(width: 40, height: 44)
            }.foregroundStyle(.white).accessibilityLabel("Adjust")
            Menu {
                if let i = editor.info {
                    Section(details(i)) {}
                }
                if editor.compact {
                    Label("Compact model", systemImage: "cube")
                } else {
                    Button { editor.rebuild(using: AppSettings.mesh) } label: {
                        Label("Regenerate Model", systemImage: "arrow.clockwise")
                    }.disabled(editor.remeshing || adjusting)
                    if !editor.settings.preview {
                        Button("Rebuild with Adjustments") { editor.rebuild() }
                            .disabled(editor.remeshing || adjusting)
                    }
                    Button(role: .destructive) { confirmingCompact = true } label: {
                        Label(ScanAction.compact.rawValue, systemImage: "cube")
                    }.disabled(editor.remeshing || adjusting || editor.painting != nil)
                }
            } label: {
                Image(systemName: "ellipsis")
                    .font(.system(size: 17, weight: .semibold))
                    .frame(width: 40, height: 44)
                    .contentShape(Rectangle())
            }
            .foregroundStyle(.white).accessibilityLabel("Model actions")
        }
        .disabled(editor.preparingSTL)
        .padding(4)
        .background(.ultraThinMaterial, in: Capsule())
        .overlay(Capsule().strokeBorder(.white.opacity(0.08)))
        .padding(.horizontal, 12)
        .padding(.bottom, 12)
    }

    private func details(_ i: ModelInfo) -> String {
        let size = String(format: "%.0f × %.0f × %.0f mm", i.sizeMM[0], i.sizeMM[1], i.sizeMM[2])
        let tri = i.triangles >= 1000 ? "\(i.triangles / 1000)k" : "\(i.triangles)"
        let surface = i.settings?.preview == true ? "Live surface" : "\(Int(i.holeFilledPercent.rounded()))% filled in"
        return "\(size)\n\(tri) triangles · \(surface)\n"
            + "\(i.frames) frames · \(i.lostFrames) lost · fit \(String(format: "%.1f", i.medianFitMM)) mm\n"
            + (i.trackingMode.map { "\($0) · " } ?? "")
            + (i.detailVoxelMM.map { String(format: "%.2f mm grid", $0) } ?? "1.5 mm grid (live)")
    }

    private var progress: some View {
        VStack(spacing: 20) {
            ZStack {
                Circle().stroke(Color.seafoam.opacity(0.12), lineWidth: 6)
                Circle()
                    .trim(from: 0, to: busy ? editor.fraction : 1)
                    .stroke(Color.seafoam, style: StrokeStyle(lineWidth: 6, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                    .opacity(busy ? 1 : 0)
                    .animation(.linear(duration: 0.15), value: editor.fraction)
                if busy {
                    Text("\(Int(editor.fraction * 100))%")
                        .font(.system(size: 34, weight: .semibold, design: .rounded).monospacedDigit())
                } else {
                    ProgressView().controlSize(.large).tint(.seafoam)
                }
            }
            .frame(width: 120, height: 120)
            if editor.phase == .finishing {
                TimelineView(.periodic(from: .now, by: 0.4)) { _ in
                    if let message = PendingModels.shared.message(scan) {
                        Text(message)
                    } else if let fraction = PendingModels.shared.fraction(scan), fraction < 0.995 {
                        ProgressView("Refining detail · \(Int(fraction*100))%", value: fraction)
                            .frame(width: 220).tint(.seafoam)
                    } else {
                        Text(phaseText)
                    }
                }
                .font(.subheadline).foregroundStyle(.secondary)
            } else {
                Text(phaseText).font(.subheadline).foregroundStyle(.secondary)
            }
        }
    }

    private var busy: Bool { editor.phase == .fusing || editor.phase == .refining }

    private var phaseText: String {
        switch editor.phase {
        case .refining: return "Refining detail"
        case .finishing: return "Finishing model"
        case .meshing: return "Building surface"
        case .fusing: return editor.total > 0 ? "Fusing \(editor.done) of \(editor.total)" : "Starting"
        default: return ""
        }
    }
}

/// Neck cut and smoothing, applied live (debounced) to the model behind the sheet.
struct AdjustSheet: View {
    @ObservedObject var editor: ModelEditor
    @State private var s = MeshSettings.livePreview
    @State private var loaded = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                HStack {
                    Text("Adjust").font(.headline)
                    Spacer()
                    if editor.remeshing { ProgressView().controlSize(.small) }
                }
                VStack(alignment: .leading, spacing: 4) {
                    Toggle(isOn: $s.preview) {
                        Text("Match live view").font(.subheadline.weight(.semibold))
                    }
                    .tint(.seafoam)
                    Text(s.preview
                         ? "Keep the surface as scanned. Unseen areas stay open, so the model needs work before printing."
                         : "Fill gaps, flatten the base and smooth the surface.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                if !s.preview { finishControls }
                Button("Reset to live view") { s = .livePreview }
                    .font(.subheadline)
                    .frame(maxWidth: .infinity, alignment: .center)
                Text(editor.compact ? "Color transfers from the saved surface. New areas may be uncolored." : "New scans and Regenerate Model always use the live surface.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .center)
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 20)
        }
        .onAppear { if !loaded { s = editor.settings; loaded = true } }
        .onChange(of: s) { _, new in editor.apply(new) }
    }

    /// Base cut and the statue finish (hidden while the model matches the live view).
    @ViewBuilder private var finishControls: some View {
                VStack(alignment: .leading, spacing: 6) {
                    row("Base", value: String(format: "%.0f cm below crown", s.neckCutCM))
                    Slider(value: $s.neckCutCM, in: 15...44, step: 1).tint(.seafoam)
                }
                VStack(alignment: .leading, spacing: 10) {
                    Text("Smoothing").font(.subheadline.weight(.semibold))
                    Picker("Smoothing", selection: Binding(get: { s.preset?.rawValue ?? "custom" },
                                                           set: { if let p = MeshSettings.Preset(rawValue: $0) { s = s.with(p) } })) {
                        ForEach(MeshSettings.Preset.allCases) { p in Text(p.name).tag(p.rawValue) }
                        if s.preset == nil { Text("Custom").tag("custom") }
                    }
                    .pickerStyle(.segmented)
                }
                VStack(alignment: .leading, spacing: 14) {
                    slider("Sculpt", intBinding(\.sculpt), 0...40, 1, s.sculpt == 0 ? "Off" : "\(s.sculpt)",
                           note: "Removes the sensor's speckle and keeps edges: nose, lips, eyelids.")
                    slider("Radius", $s.radiusMM, 1...5, 0.25, String(format: "%g mm", s.radiusMM),
                           note: "How far the surface is averaged.")
                    slider("Strength", $s.strength, 0...1, 0.05, "\(Int((s.strength * 100).rounded()))%",
                           note: "0: only smooth where the camera saw little. 100%: smooth everywhere.")
                    slider("Polish", intBinding(\.polish), 0...50, 1, s.polish == 0 ? "Off" : "\(s.polish)",
                           note: "Evens out fine bumps without shrinking the head.")
                    slider("Filled areas", intBinding(\.fillSmooth), 0...60, 1, s.fillSmooth == 0 ? "Off" : "\(s.fillSmooth)",
                           note: "Extra smoothing on parts the camera never saw.")
                    slider("Clothing", $s.drapeMM, 0...8, 0.5, s.drapeMM == 0 ? "Off" : String(format: "%g mm", s.drapeMM),
                           note: "Below the chin: removes collar flaps and fabric clutter and smooths the rest, like a sculpted bust. The head is untouched.")
                }
                DisclosureGroup("Advanced") {
                    VStack(alignment: .leading, spacing: 14) {
                        slider("Thin bits", $s.thinMM, 0...4, 0.25, s.thinMM == 0 ? "Off" : String(format: "%g mm", s.thinMM),
                               note: "Removes flaps and strands thinner than twice this (hood edges, stray hair).")
                        if !editor.compact { DetailGridSetting() }
                    }
                    .padding(.top, 10)
                }
                .font(.subheadline.weight(.semibold))
                .tint(.seafoam)
    }

    private func intBinding(_ k: WritableKeyPath<MeshSettings, Int>) -> Binding<Double> {
        Binding(get: { Double(s[keyPath: k]) }, set: { s[keyPath: k] = Int($0.rounded()) })
    }

    private func row(_ title: String, value: String) -> some View {
        HStack {
            Text(title).font(.subheadline.weight(.semibold))
            Spacer()
            Text(value).font(.subheadline.monospacedDigit()).foregroundStyle(.secondary)
        }
    }

    private func slider(_ title: String, _ v: Binding<Double>, _ r: ClosedRange<Double>, _ step: Double, _ label: String, note: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            row(title, value: label)
            Slider(value: v, in: r, step: step).tint(.seafoam)
            Text(note).font(.caption).foregroundStyle(.secondary)
        }
    }
}

struct GlassLabel: View {
    let icon: String
    var body: some View {
        Image(systemName: icon)
            .font(.system(size: 16, weight: .semibold))
            .foregroundStyle(.white)
            .frame(width: 44, height: 44)
            .background(.ultraThinMaterial, in: Circle())
            .overlay(Circle().strokeBorder(.white.opacity(0.08)))
    }
}

struct GlassButton: View {
    let icon: String
    let action: () -> Void
    var body: some View { Button(action: action) { GlassLabel(icon: icon) } }
}

/// The model, turned with the system camera gestures. A touch that starts on a control point
/// moves that point instead.
struct ModelSceneView: UIViewRepresentable {
    let portrait: Portrait
    let actor: FaceActor

    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        let actor: FaceActor
        private var grabbed: (index: Int, plane: SIMD3<Float>, normal: SIMD3<Float>, start: SIMD3<Float>)?
        init(_ actor: FaceActor) { self.actor = actor }

        @MainActor private func pick(_ view: SCNView, _ at: CGPoint) -> Int? {
            view.pick(actor.overlay, at, reach: 24, occlusion: true)
        }

        func gestureRecognizer(_ g: UIGestureRecognizer, shouldReceive touch: UITouch) -> Bool {
            guard let view = g.view as? SCNView else { return false }
            return pick(view, touch.location(in: view)) != nil
        }
        func gestureRecognizer(_ g: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer) -> Bool { true }

        @MainActor private func camera(_ view: SCNView, _ on: Bool) {
            for g in view.gestureRecognizers ?? [] where g.delegate !== self { g.isEnabled = on }
        }

        @MainActor @objc func drag(_ g: UILongPressGestureRecognizer) {
            guard let view = g.view as? SCNView else { return }
            let at = g.location(in: view)
            switch g.state {
            case .began:
                guard let k = pick(view, at), let h = actor.overlay, let cam = view.pointOfView else { return }
                let normal = cam.simdWorldFront, plane = h.positions[k]
                guard let start = view.intersect(at, plane, normal) else { return }
                camera(view, false)
                grabbed = (k, plane, normal, start)
                actor.handle(.begin(k))
            case .changed:
                guard let g = grabbed, let hit = view.intersect(at, g.plane, g.normal) else { return }
                actor.handle(.drag(g.index, hit - g.start))
            default:
                guard let g = grabbed else { return }
                grabbed = nil
                camera(view, true)
                actor.handle(.end(g.index))
            }
        }

        @MainActor @objc func reset(_ g: UITapGestureRecognizer) {
            guard let view = g.view as? SCNView, let k = pick(view, g.location(in: view)) else { return }
            actor.handle(.reset(k))
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator(actor) }

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView()
        view.backgroundColor = .black
        view.antialiasingMode = .multisampling4X
        view.allowsCameraControl = true
        view.scene = portrait.scene
        view.pointOfView = portrait.camera
        let c = view.defaultCameraController
        c.interactionMode = .orbitTurntable
        c.worldUp = SCNVector3(portrait.up)
        c.target = SCNVector3(portrait.target)
        c.inertiaEnabled = true
        let drag = UILongPressGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.drag))
        drag.minimumPressDuration = 0
        let tap = UITapGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.reset))
        tap.numberOfTapsRequired = 2
        for g in [drag, tap] { g.delegate = context.coordinator; view.addGestureRecognizer(g) }
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {}
}

/// The detail pass's grid (AppSettings.detailVoxelMM). Used by Rebuild with Adjustments.
struct DetailGridSetting: View {
    @AppStorage(AppSettings.detailKey) private var mm = 0.75

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Detail grid").font(.subheadline.weight(.semibold))
                Spacer()
                Text(mm <= 0 ? "Off" : String(format: "%.2f mm", mm))
                    .font(.subheadline.monospacedDigit()).foregroundStyle(.secondary)
            }
            Slider(value: Binding(get: { mm <= 0 ? 1.5 : mm }, set: { mm = $0 >= 1.5 ? 0 : $0 }), in: 0.5...1.5, step: 0.05)
                .tint(.seafoam)
            Text("After a scan, every frame is aligned again and fused on this grid. Finer shows more detail and needs more memory; if the phone is short, a coarser grid is used. Off (right end): keep the live 1.5 mm model. Applies to Rebuild with Adjustments.")
                .font(.footnote).foregroundStyle(.secondary)
        }
    }
}
