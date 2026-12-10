// The 3D model viewer and editor. A model normally arrives finished from the live fusion; older
// scans (or "Rebuild") fuse every saved frame on the GPU. "Adjust" re-meshes the stored volume
// with another neck cut or smoothing, and saves; the last settings used become the default for
// new scans.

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
    @Published private(set) var meshVersion = 0
    @Published var info: ModelInfo?
    @Published var shareURL: URL?
    @Published private(set) var settings = AppSettings.mesh
    @Published var remeshing = false
    /// The live model is shown; its detail pass is still running (PendingModels.refining).
    @Published var refiningLive = false
    @Published var editError: String?

    let scan: URL
    private var volume: FusedVolume?
    private var task: Task<Void, Never>?
    private var editTask: Task<Void, Never>?

    init(scan: URL) { self.scan = scan }

    var fraction: Double { total > 0 ? Double(done) / Double(total) : 0 }

    func open() {
        task = Task {
            if PendingModels.shared.isPending(scan) {
                phase = .finishing
                await PendingModels.shared.wait(scan)
            }
            let scan = self.scan
            if let (m, i) = await Task.detached(priority: .userInitiated, operation: { ModelStore.load(scan) }).value {
                show(m, i)
                settings = i.settings ?? .python
                phase = .done
                if PendingModels.refining.isPending(scan) {
                    refiningLive = true
                    await PendingModels.refining.wait(scan)
                    refiningLive = false
                    guard !Task.isCancelled else { return }
                    volume = nil      // the stored volume is now the fine one
                    if let (m, i) = await Task.detached(priority: .userInitiated, operation: { ModelStore.load(scan) }).value {
                        show(m, i)
                        settings = i.settings ?? settings
                    }
                }
            } else {
                rebuild()
            }
        }
    }

    private func show(_ m: FusedMesh, _ i: ModelInfo) {
        mesh = m
        info = i
        meshVersion += 1
        let scan = self.scan
        Task { shareURL = await Task.detached { ModelStore.shareableSTL(scan) }.value }
    }

    /// Fuse every saved frame again.
    func rebuild() {
        task?.cancel()
        done = 0; lost = 0; fitMM = 0; total = 0
        phase = .fusing
        let scan = self.scan, s = settings
        task = Task { [weak self] in
            let result = await Task.detached(priority: .userInitiated) { () -> Result<(FusedMesh, ModelInfo, FusedVolume), Error> in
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
            }.value
            guard let self, !Task.isCancelled else { return }
            switch result {
            case .success(let (m, i, v)):
                self.volume = v
                self.show(m, i)
                self.phase = .done
            case .failure(let e):
                self.phase = .failed("\(e)")
            }
        }
    }

    /// New settings: re-mesh shortly after the last change (slider drags come in bursts).
    func apply(_ s: MeshSettings) {
        guard s != settings else { return }
        settings = s
        AppSettings.mesh = s
        let previous = editTask
        previous?.cancel()
        editTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(350))
            await previous?.value                // one re-mesh at a time
            guard let self, !Task.isCancelled, let info = self.info else { return }
            self.remeshing = true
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

    func cancel() { task?.cancel() }
}

struct ModelItem: Identifiable {
    let id = UUID()
    let scan: URL
}

struct ModelView: View {
    let scan: URL
    @Environment(\.dismiss) private var dismiss
    @StateObject private var editor: ModelEditor
    @State private var coverage = false
    @State private var adjusting = false

    init(scan: URL) {
        self.scan = scan
        _editor = StateObject(wrappedValue: ModelEditor(scan: scan))
    }

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            switch editor.phase {
            case .done:
                if let mesh = editor.mesh {
                    ModelSceneView(mesh: mesh, version: editor.meshVersion, coverage: coverage)
                        .ignoresSafeArea()
                        // keep the model above the Adjust sheet
                        .padding(.bottom, adjusting ? 230 : 0)
                        .animation(.spring(response: 0.35, dampingFraction: 0.9), value: adjusting)
                        .overlay(alignment: .top) {
                            if editor.refiningLive {
                                Label("Refining detail…", systemImage: "sparkles")
                                    .font(.footnote.weight(.semibold))
                                    .padding(.horizontal, 12).padding(.vertical, 7)
                                    .background(.ultraThinMaterial, in: Capsule())
                                    .padding(.top, 64)
                            } else if editor.remeshing {
                                ProgressView().tint(.white).padding(10).background(.ultraThinMaterial, in: Circle()).padding(.top, 64)
                            }
                        }
                }
            case .failed(let msg):
                VStack(spacing: 14) {
                    Image(systemName: "exclamationmark.triangle").font(.largeTitle).foregroundStyle(.orange)
                    Text(msg).multilineTextAlignment(.center).foregroundStyle(.secondary)
                    Button("Try Again") { editor.rebuild() }.buttonStyle(.bordered)
                }
                .padding(32)
            default:
                progress
            }
        }
        .overlay(alignment: .top) { topBar }
        .overlay(alignment: .bottom) { if editor.phase == .done { bottomBar } }
        .preferredColorScheme(.dark)
        .sheet(isPresented: $adjusting) {
            AdjustSheet(editor: editor)
                .presentationDetents([.height(250), .medium])
                .presentationBackgroundInteraction(.enabled(upThrough: .medium))
                .presentationBackground(.regularMaterial)
                .presentationCornerRadius(28)
        }
        .alert("Couldn't apply that", isPresented: Binding(get: { editor.editError != nil }, set: { if !$0 { editor.editError = nil } })) {
            Button("OK") {}
        } message: { Text(editor.editError ?? "") }
        .task { editor.open() }
    }

    private var topBar: some View {
        HStack {
            GlassButton(icon: "xmark") { editor.cancel(); dismiss() }
            Spacer()
            Text(ScanInfo.title(scan.lastPathComponent))
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(.white.opacity(0.9))
            Spacer()
            if let url = editor.shareURL, editor.phase == .done {
                ShareLink(item: url) { GlassLabel(icon: "square.and.arrow.up") }
            } else {
                Color.clear.frame(width: 44, height: 44)
            }
        }
        .padding(.horizontal, 16)
        .padding(.top, 6)
    }

    private var bottomBar: some View {
        HStack(spacing: 4) {
            barButton(coverage ? "Coverage" : "Clay", icon: coverage ? "circle.lefthalf.filled" : "circle.fill", on: coverage) {
                withAnimation(.easeInOut(duration: 0.2)) { coverage.toggle() }
            }
            barButton("Adjust", icon: "slider.horizontal.3", on: adjusting) { adjusting = true }
            Menu {
                if let i = editor.info {
                    Section(details(i)) {}
                }
                Button { editor.rebuild() } label: { Label("Rebuild from All Frames", systemImage: "arrow.clockwise") }
            } label: {
                Image(systemName: "ellipsis")
                    .font(.system(size: 17, weight: .semibold))
                    .frame(width: 52, height: 44)
                    .contentShape(Rectangle())
            }
            .foregroundStyle(.white)
        }
        .padding(4)
        .background(.ultraThinMaterial, in: Capsule())
        .overlay(Capsule().strokeBorder(.white.opacity(0.08)))
        .padding(.bottom, 12)
    }

    private func barButton(_ title: String, icon: String, on: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(title, systemImage: icon)
                .font(.subheadline.weight(.semibold))
                .padding(.horizontal, 16)
                .frame(height: 44)
                .background(on ? Color.white.opacity(0.16) : .clear, in: Capsule())
        }
        .foregroundStyle(.white)
    }

    private func details(_ i: ModelInfo) -> String {
        let size = String(format: "%.0f × %.0f × %.0f mm", i.sizeMM[0], i.sizeMM[1], i.sizeMM[2])
        let tri = i.triangles >= 1000 ? "\(i.triangles / 1000)k" : "\(i.triangles)"
        return "\(size)\n\(tri) triangles · \(Int(i.holeFilledPercent.rounded()))% filled in\n"
            + "\(i.frames) frames · \(i.lostFrames) lost · fit \(String(format: "%.1f", i.medianFitMM)) mm\n"
            + (i.detailVoxelMM.map { String(format: "%.2f mm grid", $0) } ?? "1.5 mm grid (live)")
    }

    private var progress: some View {
        VStack(spacing: 20) {
            ZStack {
                Circle().stroke(Color.white.opacity(0.12), lineWidth: 6)
                Circle()
                    .trim(from: 0, to: busy ? editor.fraction : 1)
                    .stroke(Color.white, style: StrokeStyle(lineWidth: 6, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                    .opacity(busy ? 1 : 0)
                    .animation(.linear(duration: 0.15), value: editor.fraction)
                if busy {
                    Text("\(Int(editor.fraction * 100))")
                        .font(.system(size: 34, weight: .semibold, design: .rounded).monospacedDigit())
                } else {
                    ProgressView().controlSize(.large).tint(.white)
                }
            }
            .frame(width: 120, height: 120)
            Text(phaseText)
                .font(.subheadline)
                .foregroundStyle(.secondary)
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
                    .tint(.white)
                    Text(s.preview
                         ? "The model is the surface the live view showed: no filling, base or smoothing, and no detail pass. Open where the camera saw nothing, so not printable as is."
                         : "Statue finish: unseen parts filled, a flat base, smoothing, and a detail pass after new scans.")
                        .font(.caption).foregroundStyle(.tertiary)
                }
                if !s.preview { finishControls }
                Button("Reset") { s = .livePreview }
                    .font(.subheadline)
                    .frame(maxWidth: .infinity, alignment: .center)
                Text("New scans start with these settings.")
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
                    Slider(value: $s.neckCutCM, in: 15...44, step: 1).tint(.white)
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
                        DetailGridSetting()
                    }
                    .padding(.top, 10)
                }
                .font(.subheadline.weight(.semibold))
                .tint(.white)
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
            Slider(value: v, in: r, step: step).tint(.white)
            Text(note).font(.caption).foregroundStyle(.tertiary)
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

struct ModelSceneView: UIViewRepresentable {
    let mesh: FusedMesh
    let version: Int
    let coverage: Bool

    final class Coordinator {
        var scene: ModelScene?
        var version = -1
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView()
        view.backgroundColor = .black
        view.antialiasingMode = .multisampling4X
        view.allowsCameraControl = true
        let ms = ModelScene(mesh: mesh)
        ms.coverage = coverage
        context.coordinator.scene = ms
        context.coordinator.version = version
        view.scene = ms.scene
        view.pointOfView = ms.cameraNode
        let c = view.defaultCameraController
        c.interactionMode = .orbitTurntable
        c.worldUp = SCNVector3(ms.up.x, ms.up.y, ms.up.z)
        c.target = SCNVector3(ms.target.x, ms.target.y, ms.target.z)
        c.inertiaEnabled = true
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {
        guard let ms = context.coordinator.scene else { return }
        if context.coordinator.version != version {
            context.coordinator.version = version
            ms.update(mesh: mesh)          // camera stays put
        }
        if ms.coverage != coverage { ms.coverage = coverage }
    }
}

/// The detail pass's grid (AppSettings.detailVoxelMM). Takes effect on the next scan or Rebuild.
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
                .tint(.white)
            Text("After a scan, every frame is aligned again and fused on this grid. Finer shows more detail and needs more memory; if the phone is short, a coarser grid is used. Off (right end): keep the live 1.5 mm model. Applies to new scans and Rebuild.")
                .font(.footnote).foregroundStyle(.secondary)
        }
    }
}
