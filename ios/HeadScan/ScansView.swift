// The saved scans: size, length, and a share button that zips a scan folder so it can be
// AirDropped to the Mac (then: python3 scripts/reconstruct.py ~/Downloads/<name>.zip).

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

    var body: some View {
        NavigationStack {
            List {
                if scans.isEmpty && !loading {
                    Text("No scans yet.").foregroundStyle(.secondary)
                }
                ForEach(scans) { s in
                    HStack {
                        Button { view3D(s) } label: {
                            Image(systemName: "rotate.3d").font(.title3)
                        }
                        .buttonStyle(.borderless)
                        .disabled(!s.finished)
                        VStack(alignment: .leading, spacing: 4) {
                            Text(s.name).font(.headline.monospacedDigit())
                            Text(detail(s)).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                        }
                        Spacer()
                        if zipping == s.url {
                            ProgressView()
                        } else {
                            Button { share(s) } label: { Image(systemName: "square.and.arrow.up") }
                                .buttonStyle(.borderless)
                        }
                    }
                    .swipeActions {
                        Button(role: .destructive) { toDelete = s } label: { Label("Delete", systemImage: "trash") }
                    }
                }
            }
            .navigationTitle("Scans")
            .toolbar { ToolbarItem(placement: .topBarTrailing) { Button("Done") { dismiss() } } }
            .overlay { if loading { ProgressView() } }
            .safeAreaInset(edge: .bottom) {
                Text("Share › AirDrop sends a .zip to your Mac's Downloads. Then:\npython3 scripts/reconstruct.py ~/Downloads/NAME.zip")
                    .font(.caption2.monospaced())
                    .foregroundStyle(.secondary)
                    .padding(10)
                    .frame(maxWidth: .infinity)
                    .background(.ultraThinMaterial)
            }
            .confirmationDialog("Delete \(toDelete?.name ?? "")?", isPresented: Binding(
                get: { toDelete != nil }, set: { if !$0 { toDelete = nil } }), titleVisibility: .visible) {
                Button("Delete scan", role: .destructive) { if let s = toDelete { delete(s) } }
            } message: {
                Text("This removes it from the phone. It can't be undone.")
            }
            .alert("Something went wrong", isPresented: Binding(get: { error != nil }, set: { if !$0 { error = nil } })) {
                Button("OK") {}
            } message: { Text(error ?? "") }
            .sheet(item: $sharing) { item in ActivityView(items: [item.url]) }
            .fullScreenCover(item: $viewing) { item in SelfieView(snapshot: item.snapshot, title: item.title) }
        }
        .task { await reload() }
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
                viewing = SelfieItem(snapshot: snap, title: "Middle frame of \(s.name)")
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
