import SwiftUI
import SceneKit
import Combine
import UniformTypeIdentifiers

@MainActor
final class Viewer: ObservableObject {
    let scan: Scan
    let canvas = OrbitView()
    @Published var frameIndex: Int
    @Published var frames: Bool
    @Published var mode: Surface
    @Published var spinning = false
    @Published var message: String?
    @Published var failure: String?
    @Published var colorError: String?
    @Published var portrait: Portrait? { didSet { actor.portrait = portrait } }
    /// Expressions, mouth, song and idle motion.
    let actor = FaceActor()
    /// The scan's head on a generated body, under keyboard control.
    let walker = Walker()
    private var changes: AnyCancellable?
    private var savedModel: Portrait?
    private var loading: Task<Void, Never>?
    private var painting: Task<Void, Never>?
    private var paintID = UUID()

    init(_ scan: Scan) {
        self.scan = scan
        frames = scan.model == nil
        frameIndex = scan.frames / 2
        mode = scan.model == nil || FileManager.default.fileExists(atPath: SavedSurface.file(scan.id).path) || FileManager.default.fileExists(atPath:
            ModelStore.folder(scan.id).appendingPathComponent("photo-v1.bin").path) ? .color : .clay
        changes = actor.objectWillChange.merge(with: walker.objectWillChange).sink { [weak self] in self?.objectWillChange.send() }
        walker.viewer = self
        actor.redraw = { [weak self] in self?.canvas.needsDisplay = true }
        actor.willMove = { [weak self] in self?.spinning = false }
        actor.loadPhoto = { [weak self] in
            guard let self else { return }
            if !self.mode.painted { self.setMode(.color) }
            await self.painting?.value
        }
        actor.willPerform = { [weak self] in if self?.mode == .color { self?.setMode(.character) } }
        actor.attach = { [weak self] o in
            self?.canvas.handles = o
            self?.canvas.onHandle = { self?.actor.handle($0) }
        }
    }

    func cancel() {
        walker.stop()
        actor.cancel()
        loading?.cancel()
        painting?.cancel()
        paintID = UUID()
        message = nil
    }

    func load() {
        cancel()
        failure = nil
        colorError = nil
        if frames && (mode == .coverage || mode == .character) { mode = .color }
        if !frames, let cached = savedModel {
            portrait = cached
            setMode(mode)
            return
        }
        let index = frames ? frameIndex : nil
        let url = scan.id
        if !frames || portrait?.frame == nil { portrait = nil }
        message = frames ? "Reading frame…" : "Loading model…"
        loading = Task {
            let work = Task.detached(priority: .userInitiated) { () -> Portrait? in
                if let index {
                    guard let data = DepthSnapshot.load(session: url, frame: index), !Task.isCancelled else { return nil }
                    let mesh = SelfieMesh(data)
                    return mesh.triangleCount > 0 ? Portrait(frame: mesh) : nil
                }
                guard let (mesh, _) = ModelStore.load(url), !Task.isCancelled,
                      mesh.faces.allSatisfy({ $0.max() < mesh.vertices.count }) else { return nil }
                return Portrait(mesh: mesh)
            }
            let result = await withTaskCancellationHandler { await work.value } onCancel: { work.cancel() }
            guard !Task.isCancelled else { return }
            portrait = result
            message = nil
            guard let result else {
                failure = frames ? "No usable depth in this frame. Choose another frame." :
                    "Couldn’t load the saved mesh. Check the model folder or try Depth Frames."
                return
            }
            if !frames { savedModel = result }
            setMode(mode)
        }
    }

    func setMode(_ value: Surface) {
        if value != .character { walker.stop() }
        mode = value
        painting?.cancel()
        paintID = UUID()
        colorError = nil
        guard let p = portrait, let mesh = p.mesh else { return }
        message = nil
        guard value.painted, p.photo == nil else {
            if value == .character { actor.prepare() }
            return
        }
        message = "Preparing color…"
        let url = scan.id, token = paintID
        painting = Task {
            let work = Task.detached(priority: .userInitiated) { [self] in
                try PhotoPaint.surface(mesh, scan: url) { text in
                    Task { @MainActor in
                        if self.paintID == token { self.message = text }
                    }
                }
            }
            let result = await withTaskCancellationHandler { await work.result } onCancel: { work.cancel() }
            guard !Task.isCancelled else { return }
            paintID = UUID()
            switch result {
            case .success(let surface):
                p.photo = actor.fitted(surface)
                // The SwiftUI inputs can be identical before and after painting.
                // Refresh the installed scene even if updateNSView is skipped.
                p.display(mode)
                canvas.needsDisplay = true
                if mode == .character { actor.prepare() }
            case .failure(let e):
                mode = .clay
                colorError = String(describing: e)
            }
            message = nil
        }
    }

    func chooseSong(vocalsOnly: Bool = false) {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.audio]
        panel.message = vocalsOnly ? "Choose a vocal-only version of the song to drive the mouth."
                                   : "Choose a song. A vocal-only track works best."
        guard panel.runModal() == .OK, let url = panel.url else { return }
        if vocalsOnly, let song = actor.song { actor.loadSong(song, vocals: url) } else { actor.loadSong(url, vocals: nil) }
    }

    enum Export: String { case png, stl, ply }

    func export(_ kind: Export) {
        guard let p = portrait else { return }
        let panel = NSSavePanel()
        let suffix = frames ? "-frame-\(frameIndex + 1)" : ""
        panel.nameFieldStringValue = scan.id.lastPathComponent + suffix + "." + kind.rawValue
        if let type = UTType(filenameExtension: kind.rawValue) { panel.allowedContentTypes = [type] }
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            let data: Data?
            switch kind {
            case .png:
                let image = canvas.snapshot()
                data = image.tiffRepresentation.flatMap { NSBitmapImageRep(data: $0) }?
                    .representation(using: .png, properties: [:])
            case .ply: data = p.frame?.plyData() ?? p.mesh?.plyData()
            case .stl: data = p.mesh?.stlData()
            }
            guard let data else { throw CocoaError(.fileWriteUnknown) }
            try data.write(to: url, options: .atomic)
        } catch { NSAlert(error: error).runModal() }
    }
}
