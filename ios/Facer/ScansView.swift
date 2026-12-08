// The saved scans, as a grid of model thumbnails. Tap one to open its 3D model (or build it);
// touch and hold to share the model as an STL, share the raw scan as a .zip (AirDrop to the Mac:
// python3 scripts/reconstruct.py ~/Downloads/<name>.zip), or delete.

import SwiftUI
import UIKit

struct ScanInfo: Identifiable, Hashable {
    var id: URL { url }
    var url: URL
    var name: String
    var frames: Int
    var seconds: Double
    var bytes: Int64
    var finished: Bool          // session.json written (an interrupted scan has none)
    var hasModel = false

    /// "Dec 7 at 8:44 PM" from the folder name yyyyMMdd-HHmmss.
    static func title(_ name: String) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyyMMdd-HHmmss"
        guard let d = f.date(from: name) else { return name }
        return d.formatted(.dateTime.month(.abbreviated).day().hour().minute())
    }

    static func scansFolder() -> URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("Scans")
    }

    static func loadAll() -> [ScanInfo] {
        let fm = FileManager.default
        guard let dirs = try? fm.contentsOfDirectory(at: scansFolder(), includingPropertiesForKeys: [.isDirectoryKey]) else { return [] }
        return dirs.filter { (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true }
            .map(load)
            .sorted { $0.name > $1.name }
    }

    static func load(_ url: URL) -> ScanInfo {
        var info = ScanInfo(url: url, name: url.lastPathComponent, frames: 0, seconds: 0, bytes: 0, finished: false)
        info.hasModel = ModelStore.exists(url)
        if let data = try? Data(contentsOf: url.appendingPathComponent("session.json")),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            info.finished = true
            if let frames = obj["frames"] as? [[String: Any]] {
                info.frames = frames.count
                if let t0 = frames.first?["t"] as? Double, let t1 = frames.last?["t"] as? Double { info.seconds = t1 - t0 }
            }
        }
        if let e = FileManager.default.enumerator(at: url, includingPropertiesForKeys: [.fileSizeKey]) {
            for case let f as URL in e {
                info.bytes += Int64((try? f.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
            }
        }
        return info
    }

    /// Zip the folder (the system does it: NSFileCoordinator's .forUploading) into tmp.
    func zipped() throws -> URL {
        var result: Result<URL, Error> = .failure(CocoaError(.fileWriteUnknown))
        var coordError: NSError?
        NSFileCoordinator().coordinate(readingItemAt: url, options: .forUploading, error: &coordError) { zipURL in
            let dest = FileManager.default.temporaryDirectory.appendingPathComponent("\(name).zip")
            try? FileManager.default.removeItem(at: dest)
            do {
                try FileManager.default.copyItem(at: zipURL, to: dest)
                result = .success(dest)
            } catch {
                result = .failure(error)
            }
        }
        if let coordError { throw coordError }
        return try result.get()
    }
}

extension ScanInfo {
    /// The newest scan's thumbnail, for the main screen's scans button.
    static func latestThumbnail() -> UIImage? {
        guard let newest = loadAll().first(where: { ModelStore.exists($0.url) }) else { return nil }
        ModelStore.ensureThumbnail(newest.url)
        return UIImage(contentsOfFile: ModelStore.thumb(newest.url).path)
    }
}

struct ScansView: View {
    @Environment(\.dismiss) private var dismiss
    @State private var scans: [ScanInfo] = []
    @State private var loading = true
    @State private var sharing: ShareItem?
    @State private var zipping: URL?
    @State private var toDelete: ScanInfo?
    @State private var error: String?
    @State private var viewing: SelfieItem?
    @State private var model: ModelItem?

    private let columns = [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)]

    var body: some View {
        NavigationStack {
            ScrollView {
                if scans.isEmpty && !loading {
                    ContentUnavailableView("No Scans", systemImage: "cube.transparent",
                                           description: Text("Scans you record appear here."))
                        .padding(.top, 80)
                }
                LazyVGrid(columns: columns, spacing: 18) {
                    ForEach(scans) { s in card(s).id("\(s.id)-\(thumbsVersion)") }
                }
                .padding(.horizontal, 16)
                .padding(.top, 8)
            }
            .navigationTitle("Scans")
            .toolbar { ToolbarItem(placement: .topBarTrailing) { Button("Done") { dismiss() }.fontWeight(.semibold) } }
            .overlay { if loading { ProgressView() } }
            .confirmationDialog("Delete this scan?", isPresented: Binding(
                get: { toDelete != nil }, set: { if !$0 { toDelete = nil } }), titleVisibility: .visible) {
                Button("Delete Scan", role: .destructive) { if let s = toDelete { delete(s) } }
            } message: {
                Text("The scan and its model are removed from this iPhone.")
            }
            .alert("Something Went Wrong", isPresented: Binding(get: { error != nil }, set: { if !$0 { error = nil } })) {
                Button("OK") {}
            } message: { Text(error ?? "") }
            .sheet(item: $sharing) { item in ActivityView(items: [item.url]) }
            .fullScreenCover(item: $viewing) { item in SelfieView(snapshot: item.snapshot, title: item.title) }
            .fullScreenCover(item: $model, onDismiss: { Task { await reload() } }) { item in ModelView(scan: item.scan) }
        }
        .preferredColorScheme(.dark)
        .task { await reload() }
    }

    private func card(_ s: ScanInfo) -> some View {
        Button { model = ModelItem(scan: s.url) } label: {
            VStack(alignment: .leading, spacing: 6) {
                ZStack {
                    RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Color(white: 0.09))
                    if let img = UIImage(contentsOfFile: ModelStore.thumb(s.url).path) {
                        Image(uiImage: img).resizable().scaledToFill()
                    } else {
                        Image(systemName: s.finished ? "cube" : "exclamationmark.triangle")
                            .font(.system(size: 30, weight: .light))
                            .foregroundStyle(.secondary)
                    }
                    if zipping == s.url { Color.black.opacity(0.4); ProgressView().tint(.white) }
                }
                .aspectRatio(3.0 / 4.0, contentMode: .fit)
                .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                Text(ScanInfo.title(s.name)).font(.subheadline.weight(.semibold)).foregroundStyle(.primary)
                Text(subtitle(s)).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            }
        }
        .buttonStyle(.plain)
        .disabled(!s.finished)
        .contextMenu {
            if s.hasModel {
                Button { shareSTL(s) } label: { Label("Share Model (.stl)", systemImage: "square.and.arrow.up") }
            }
            Button { share(s) } label: { Label("Share Scan Data (.zip)", systemImage: "doc.zipper") }
            if s.finished {
                Button { view3D(s) } label: { Label("View One Depth Frame", systemImage: "camera.metering.center.weighted") }
            }
            Divider()
            Button(role: .destructive) { toDelete = s } label: { Label("Delete", systemImage: "trash") }
        }
    }

    private func subtitle(_ s: ScanInfo) -> String {
        guard s.finished else { return "Interrupted" }
        return String(format: "%.0f s · %.0f MB", s.seconds, Double(s.bytes) / 1e6)
    }

    private func shareSTL(_ s: ScanInfo) {
        if let url = ModelStore.shareableSTL(s.url) { sharing = ShareItem(url: url) } else { error = "Couldn't read the model." }
    }

    @State private var thumbsVersion = 0

    private func reload() async {
        loading = scans.isEmpty
        scans = await Task.detached { ScanInfo.loadAll() }.value
        loading = false
        let missing = scans.filter { $0.hasModel && !FileManager.default.fileExists(atPath: ModelStore.thumb($0.url).path) }
        for s in missing {
            if await Task.detached(priority: .utility, operation: { ModelStore.ensureThumbnail(s.url) }).value { thumbsVersion += 1 }
        }
    }

    private func share(_ s: ScanInfo) {
        zipping = s.url
        Task {
            let r = await Task.detached { Result { try s.zipped() } }.value
            zipping = nil
            switch r {
            case .success(let url): sharing = ShareItem(url: url)
            case .failure(let e): error = e.localizedDescription
            }
        }
    }

    /// Show the middle frame of a scan in 3D: a quick look at what the depth camera saw.
    private func view3D(_ s: ScanInfo) {
        Task {
            if let snap = await Task.detached(operation: { DepthSnapshot.load(session: s.url) }).value {
                viewing = SelfieItem(snapshot: snap, title: "One frame of \(ScanInfo.title(s.name))")
            } else {
                error = "Couldn't read a frame from \(s.name)."
            }
        }
    }

    private func delete(_ s: ScanInfo) {
        try? FileManager.default.removeItem(at: s.url)
        scans.removeAll { $0.url == s.url }
    }
}

struct ShareItem: Identifiable {
    let url: URL
    var id: URL { url }
}

struct ActivityView: UIViewControllerRepresentable {
    let items: [Any]
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }
    func updateUIViewController(_ vc: UIActivityViewController, context: Context) {}
}
