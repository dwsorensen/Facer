import UniformTypeIdentifiers
import SwiftUI

struct Scan: Identifiable {
    let id: URL
    let title: String
    let detail: String
    let frames: Int
    let duration: Double?
    let model: ModelInfo?
    let thumbnail: URL

    private struct Session: Decodable {
        struct Frame: Decodable { let t: Double? }
        let frames: [Frame]
        let format: String
    }

    init?(_ folder: URL) {
        let url = folder.appendingPathComponent("session.json")
        let info = ModelStore.loadInfo(folder)
        let data = try? Data(contentsOf: url)
        let session = data.flatMap { try? JSONDecoder().decode(Session.self, from: $0) }
        guard info != nil || session?.format == "headscan-session" else { return nil }
        id = folder
        model = info
        frames = session?.frames.count ?? 0
        if let start = session?.frames.first?.t, let end = session?.frames.last?.t {
            duration = max(0, end - start)
        } else { duration = nil }
        let name = folder.lastPathComponent
        let parser = DateFormatter()
        parser.locale = Locale(identifier: "en_US_POSIX")
        parser.dateFormat = "yyyyMMdd-HHmmss"
        if let date = parser.date(from: name) {
            title = date.formatted(.dateTime.month().day().year())
            detail = date.formatted(.dateTime.hour().minute().second())
        } else {
            title = name
            detail = info == nil ? "Depth frames" : "3D model"
        }
        let painted = ModelStore.paintedThumb(folder)
        thumbnail = FileManager.default.fileExists(atPath: painted.path) ? painted : ModelStore.thumb(folder)
    }

    static func discover(_ folder: URL) throws -> [Scan] {
        if let scan = Scan(folder) { return [scan] }
        let children = try FileManager.default.contentsOfDirectory(at: folder,
            includingPropertiesForKeys: [.isDirectoryKey], options: .skipsHiddenFiles)
        return children.sorted { $0.lastPathComponent > $1.lastPathComponent }.compactMap {
            guard !Task.isCancelled, (try? $0.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true
            else { return nil }
            return Scan($0)
        }
    }
}

@MainActor
final class Library: ObservableObject {
    @Published var scans = [Scan]()
    @Published var selected: URL?
    @Published var favoritesOnly = false
    @Published var search = ""
    @Published var loading = false
    @Published var error: String?
    @Published var folder: URL?
    @Published var revision = UUID()
    @Published private var favorites = Set(UserDefaults.standard.stringArray(forKey: "favorites") ?? [])
    private var reader: Task<Void, Never>?

    var visible: [Scan] {
        scans.filter { scan in
            (!favoritesOnly || starred(scan)) && (search.isEmpty ||
                "\(scan.title) \(scan.detail) \(scan.id.lastPathComponent)".localizedCaseInsensitiveContains(search))
        }
    }

    func starred(_ scan: Scan) -> Bool { favorites.contains(scan.id.path) }

    func toggle(_ scan: Scan) {
        if !favorites.insert(scan.id.path).inserted { favorites.remove(scan.id.path) }
        UserDefaults.standard.set(Array(favorites), forKey: "favorites")
    }

    func restore() {
        if let path = UserDefaults.standard.string(forKey: "scanFolder") {
            open(URL(fileURLWithPath: path))
        }
    }

    func choose() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.message = "Choose a Facer scan folder or a folder containing multiple scans."
        panel.prompt = "Open Scans"
        if panel.runModal() == .OK, let url = panel.url { open(url) }
    }

    /// An audio file opened or dropped on the window: the current model performs it.
    static let performed = Notification.Name("FacerPerform")

    func open(_ url: URL) {
        if UTType(filenameExtension: url.pathExtension)?.conforms(to: .audio) == true {
            NotificationCenter.default.post(name: Self.performed, object: url)
            return
        }
        reader?.cancel()
        loading = true
        reader = Task {
            let work = Task.detached(priority: .userInitiated) { try Scan.discover(url) }
            let result = await withTaskCancellationHandler { await work.result } onCancel: { work.cancel() }
            guard !Task.isCancelled else { return }
            loading = false
            switch result {
            case .success(let found) where !found.isEmpty:
                folder = url
                UserDefaults.standard.set(url.path, forKey: "scanFolder")
                search = ""
                favoritesOnly = false
                scans = found
                if !found.contains(where: { $0.id == selected }) { selected = found.first?.id }
                revision = UUID()
            case .success:
                error = "No scans in \(url.lastPathComponent). Choose an extracted folder containing session.json or a parent folder of scans."
            case .failure(let e): error = e.localizedDescription
            }
        }
    }
}
