// The saved scans. Tap one to build (or open) its 3D model on the phone; the menu shares the
// raw scan as a .zip (AirDrop to the Mac: python3 scripts/reconstruct.py ~/Downloads/<name>.zip)
// or the model as an STL.

import SwiftUI
import UIKit

struct ScanInfo: Identifiable, Hashable {
    var id: URL { url }
    var url: URL
    var name: String
    var frames: Int
    var seconds: Double
    var mode: String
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
        var info = ScanInfo(url: url, name: url.lastPathComponent, frames: 0, seconds: 0, mode: "", bytes: 0, finished: false)
        info.hasModel = ModelStore.exists(url)
        if let data = try? Data(contentsOf: url.appendingPathComponent("session.json")),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            info.finished = true
            info.mode = obj["scan_mode"] as? String ?? ""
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

    var body: some View {
        NavigationStack {
            List {
                if scans.isEmpty && !loading {
                    ContentUnavailableView("No scans yet", systemImage: "person.crop.circle.badge.questionmark",
                                           description: Text("Record one with Start scan."))
                }
                ForEach(scans) { s in
                    HStack(spacing: 14) {
                        Button { model = ModelItem(scan: s.url) } label: {
                            HStack(spacing: 14) {
                                Image(systemName: s.hasModel ? "cube.fill" : "cube")
                                    .font(.title2)
                                    .foregroundStyle(s.hasModel ? Color.cyan : Color.secondary)
                                    .frame(width: 32)
                                VStack(alignment: .leading, spacing: 3) {
                                    Text(title(s)).font(.headline)
                                    Text(detail(s)).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                                    Text(s.hasModel ? "3D model ready" : (s.finished ? "Tap to build the 3D model" : "Interrupted scan"))
                                        .font(.caption)
                                        .foregroundStyle(s.hasModel ? Color.cyan : Color.secondary)
                                }
                                Spacer(minLength: 0)
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .disabled(!s.finished)
                        if zipping == s.url {
                            ProgressView()
                        } else {
                            menu(s)
                        }
                    }
                    .padding(.vertical, 4)
                    .swipeActions {
                        Button(role: .destructive) { toDelete = s } label: { Label("Delete", systemImage: "trash") }
                    }
                }
            }
            .navigationTitle("Scans")
            .toolbar { ToolbarItem(placement: .topBarTrailing) { Button("Done") { dismiss() } } }
            .overlay { if loading { ProgressView() } }
            .safeAreaInset(edge: .bottom) {
                Text("Models are built on the phone. For the Mac pipeline, share the scan (.zip) by AirDrop and run scripts/reconstruct.py on it.")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .padding(10)
                    .frame(maxWidth: .infinity)
                    .background(.ultraThinMaterial)
            }
            .confirmationDialog("Delete \(toDelete?.name ?? "")?", isPresented: Binding(
                get: { toDelete != nil }, set: { if !$0 { toDelete = nil } }), titleVisibility: .visible) {
                Button("Delete scan", role: .destructive) { if let s = toDelete { delete(s) } }
            } message: {
                Text("This removes the scan and its model from the phone. It can't be undone.")
            }
            .alert("Something went wrong", isPresented: Binding(get: { error != nil }, set: { if !$0 { error = nil } })) {
                Button("OK") {}
            } message: { Text(error ?? "") }
            .sheet(item: $sharing) { item in ActivityView(items: [item.url]) }
            .fullScreenCover(item: $viewing) { item in SelfieView(snapshot: item.snapshot, title: item.title) }
            .fullScreenCover(item: $model, onDismiss: { Task { await reload() } }) { item in ModelView(scan: item.scan) }
        }
        .task { await reload() }
    }

    private func menu(_ s: ScanInfo) -> some View {
        Menu {
            if s.hasModel {
                Button { shareSTL(s) } label: { Label("Share 3D model (.stl)", systemImage: "printer") }
            }
            Button { share(s) } label: { Label("Share scan data (.zip)", systemImage: "doc.zipper") }
            if s.finished {
                Button { view3D(s) } label: { Label("View one depth frame", systemImage: "camera.metering.center.weighted") }
            }
            Divider()
            Button(role: .destructive) { toDelete = s } label: { Label("Delete", systemImage: "trash") }
        } label: {
            Image(systemName: "ellipsis.circle").font(.title3).frame(width: 36, height: 36)
        }
    }

    private func title(_ s: ScanInfo) -> String { ScanInfo.title(s.name) }

    private func shareSTL(_ s: ScanInfo) {
        if let url = ModelStore.shareableSTL(s.url) { sharing = ShareItem(url: url) } else { error = "Couldn't read the model." }
    }

    private func detail(_ s: ScanInfo) -> String {
        guard s.finished else { return String(format: "unfinished • %.0f MB", Double(s.bytes) / 1e6) }
        let mode = s.mode == "swivel" ? "swivel" : "walk-around"
        return String(format: "%d frames • %.0f s • %@ • %.0f MB", s.frames, s.seconds, mode, Double(s.bytes) / 1e6)
    }

    private func reload() async {
        loading = true
        scans = await Task.detached { ScanInfo.loadAll() }.value
        loading = false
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
                viewing = SelfieItem(snapshot: snap, title: "One frame of \(title(s))")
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
