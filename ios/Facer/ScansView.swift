import SwiftUI
import UniformTypeIdentifiers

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

struct ScansView: View {
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var phase
    @AppStorage(AppSettings.keepRawKey) private var keepRaw = false
    @AppStorage("scanList") private var list = false
    @AppStorage("paintedThumbs") private var painted = false
    @AppStorage("scanSort") private var sort = ScanSort.newest
    @ObservedObject private var favorites = ScanFavorites.shared
    @ObservedObject private var names = ScanNames.shared
    @State private var starsOnly = false
    @State private var selecting = false
    @State private var selected = Set<String>()
    @State private var scans: [ScanInfo] = []
    @State private var loading = true
    @State private var sharing: ShareItem?
    @State private var viewing: SelfieItem?
    @State private var model: ModelItem?
    @State private var error: String?
    @State private var confirmation: ScanBatch?
    @State private var pendingUpload: ScanBatch?
    @State private var picking = false
    @State private var explainFolder = false
    @State private var work: String?
    @State private var fraction = 0.0
    @State private var generation = UUID()
    @State private var exportFolder: URL?

    private var visible: [ScanInfo] {
        scans.filter { !starsOnly || favorites.names.contains($0.name) }.sorted(by: sort.before)
    }
    private var selection: [ScanInfo] { visible.filter { selected.contains($0.name) } }
    private var busy: Bool { work != nil }

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                summary
                if loading { Spacer(); ProgressView(); Spacer() }
                else if visible.isEmpty {
                    ContentUnavailableView(starsOnly ? "No favorites" : "No scans yet",
                                           systemImage: starsOnly ? "star" : "viewfinder",
                                           description: Text(starsOnly ? "Star a scan to see it here." : "Your saved models will appear here."))
                } else { collection }
            }
            .background(Color.fog.ignoresSafeArea())
            .navigationTitle(selecting ? "\(selection.count) selected" : starsOnly ? "Favorites" : "Scans")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { toolbar }
            .safeAreaInset(edge: .bottom) { if selecting { selectionBar } }
            .disabled(busy)
            .overlay {
                if let work {
                    ZStack {
                        Color.black.opacity(0.5).ignoresSafeArea()
                        VStack(spacing: 14) {
                            ProgressView()
                            Text(work).font(.headline)
                            if fraction > 0 { ProgressView(value: fraction) }
                        }.padding(24).frame(maxWidth: 310).background(.regularMaterial, in: RoundedRectangle(cornerRadius: 22))
                    }
                }
            }
            .confirmationDialog("\(confirmation?.action.rawValue ?? "Delete")?", isPresented: Binding(
                get: { confirmation != nil }, set: { if !$0 { confirmation = nil } }),
                titleVisibility: .visible, presenting: confirmation) { batch in
                Button(batch.action == .compact ? "Delete Raw Scan" : "Delete \(batch.scans.count) \(batch.scans.count == 1 ? "Scan" : "Scans")", role: .destructive) { run(batch) }
            } message: { batch in Text(batch.warning(stars: favorites.names)) }
            .alert("Scan Library", isPresented: Binding(get: { error != nil }, set: { if !$0 { error = nil } })) {
                Button("OK") {}
            } message: { Text(error ?? "") }
            .alert("Choose an iCloud Drive folder", isPresented: $explainFolder) {
                Button("Choose Folder") { picking = true }
                Button("Cancel", role: .cancel) { pendingUpload = nil }
            } message: {
                Text("In Files, browse to iCloud Drive and select or create a Facer folder. Each ZIP includes the model and any retained raw photos and depth data. Choose a private folder.")
            }
            .fileImporter(isPresented: $picking, allowedContentTypes: [.folder]) { result in
                defer { pendingUpload = nil }
                do {
                    try ScanArchive.remember(result.get())
                    if let batch = pendingUpload { run(batch) } else { Task { await reload() } }
                } catch { self.error = error.localizedDescription }
            }
            .sheet(item: $sharing, onDismiss: cleanExport) { ActivityView(items: [$0.url]) }
            .fullScreenCover(item: $viewing) { SelfieView(snapshot: $0.snapshot, title: $0.title) }
            .fullScreenCover(item: $model, onDismiss: { Task { await reload() } }) { ModelView(scan: $0.scan, regenerate: $0.regenerate) }
        }
        .interactiveDismissDisabled(busy)
        .tint(.ink)
        .preferredColorScheme(.light)
        .task {
            await reload()
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(6))
                guard !Task.isCancelled, phase == .active, !busy, model == nil else { continue }
                if scans.contains(where: { $0.cloud != .none }) {
                    let snapshot = scans, token = generation
                    let updated = await Task.detached { ScanArchive.refreshed(snapshot) }.value
                    if generation == token && !busy && updated != scans { scans = updated }
                }
            }
        }
        .onChange(of: phase) { _, new in
            if new == .active && !busy && model == nil { Task { await reload() } }
        }
    }

    private var summary: some View {
        HStack {
            Text(selecting ? "\(selection.storage) selected" : "\(scans.count) \(scans.count == 1 ? "scan" : "scans")")
            Spacer()
            Label("\(scans.filter(\.local).storage) on iPhone", systemImage: "iphone")
        }
        .font(.caption.monospacedDigit()).foregroundStyle(Color.ink.opacity(0.72))
        .padding(.horizontal, 16).padding(.vertical, 10)
    }

    @ToolbarContentBuilder private var toolbar: some ToolbarContent {
        ToolbarItem(placement: .topBarLeading) {
            if selecting {
                Button(selection.count == visible.count ? "Deselect All" : "Select All") {
                    selected = selection.count == visible.count ? [] : Set(visible.map(\.id))
                }
            } else {
                Menu {
                    Picker("Layout", selection: $list) {
                        Label("Grid", systemImage: "square.grid.2x2").tag(false)
                        Label("List", systemImage: "list.bullet").tag(true)
                    }.pickerStyle(.inline)
                    Picker("Previews", selection: $painted) {
                        Text("Clay").tag(false)
                        Text("Painted").tag(true)
                    }
                    Picker("Sort by", selection: $sort) {
                        ForEach(ScanSort.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                    }
                    Toggle(isOn: $starsOnly) { Label("Favorites only", systemImage: "star") }
                    Divider()
                    Toggle("Keep Raw Scans", isOn: $keepRaw)
                    Button { pendingUpload = nil; picking = true } label: {
                        Label("Choose iCloud Drive Folder", systemImage: "folder")
                    }
                } label: { Image(systemName: "slider.horizontal.3") }.accessibilityLabel("Scan Settings")
            }
        }
        ToolbarItemGroup(placement: .topBarTrailing) {
            if !selecting && !visible.isEmpty { Button("Select") { selecting = true } }
            Button(selecting ? "Cancel" : "Done") { if selecting { endSelection() } else { dismiss() } }
        }
    }

    @ViewBuilder private var collection: some View {
        if list {
            List(visible) { s in
                row(s)
                    .listRowInsets(EdgeInsets(top: 6, leading: 16, bottom: 6, trailing: 8))
                    .listRowBackground(favorites.names.contains(s.name) ? Color.white.opacity(0.35) : Color.clear)
                    .swipeActions(edge: .leading, allowsFullSwipe: false) {
                        if !selecting { favoriteButton(s).tint(.yellow) }
                    }
                    .swipeActions(allowsFullSwipe: false) {
                        if !selecting {
                            action(s.local ? .removeLocal : .removeCloud, [s], "trash")
                            if s.local { action(.export, [s], "square.and.arrow.up").tint(.blue) }
                            else { action(.download, [s], "icloud.and.arrow.down").tint(.blue) }
                        }
                    }
            }
            .listStyle(.plain).scrollContentBackground(.hidden).refreshable { await reload() }
        } else {
            ScrollView {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 150, maximum: 225), spacing: 10)], spacing: 16) {
                    ForEach(visible) { row($0) }
                }.padding(.horizontal, 12).padding(.bottom)
            }.refreshable { await reload() }
        }
    }

    private func row(_ s: ScanInfo) -> some View {
        let layout = list ? AnyLayout(HStackLayout(spacing: 12)) : AnyLayout(VStackLayout(alignment: .leading, spacing: 6))
        let starred = favorites.names.contains(s.name)
        return Button { open(s) } label: {
            layout {
                ScanPreview(scan: s, painted: painted, paused: busy || model != nil)
                    .aspectRatio(list ? 0.85 : 1, contentMode: .fit)
                    .frame(width: list ? 58 : nil)
                    .clipShape(RoundedRectangle(cornerRadius: 12))
                    .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(starred ? Color.ink : .clear, lineWidth: 1.5))
                    .overlay(alignment: .topLeading) {
                        if starred {
                            Image(systemName: "star.fill").font(.caption).foregroundStyle(.yellow)
                                .padding(5).background(.black.opacity(0.7), in: Circle()).padding(3).accessibilityLabel("Favorite")
                        }
                    }
                VStack(alignment: .leading, spacing: 3) {
                    if list { Text(names[s.name] ?? s.name).font(.subheadline.bold()).lineLimit(1) }
                    Text(list ? ScanInfo.title(s.name) : names.title(s.name)).font(list ? .caption : .subheadline.weight(.semibold)).lineLimit(1)
                    HStack(spacing: 4) {
                        Text(s.size)
                        if s.cloud != .none || list {
                            Text("·")
                            Text(s.location).foregroundStyle(s.cloud == .unavailable ? Color.signal : Color.ink)
                        }
                    }.font(.caption.monospacedDigit()).foregroundStyle(Color.ink.opacity(0.72))
                    if list && !s.local { Text("0 bytes on iPhone").font(.caption2).foregroundStyle(Color.ink.opacity(0.72)) }
                    if s.compact { Text("Compact").font(.caption).foregroundStyle(Color.ink.opacity(0.72)) }
                    if !s.finished { Text("Interrupted").font(.caption).foregroundStyle(Color.signal) }
                }.minimumScaleFactor(0.77)
                if list { Spacer(minLength: 40) }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .contextMenu { if !selecting { actions(s) } }
        .overlay(alignment: list ? .trailing : .topTrailing) {
            if selecting {
                let checked = selected.contains(s.id)
                Image(systemName: checked ? "checkmark.circle.fill" : "circle")
                    .font(.title2).foregroundStyle(.white, checked ? Color.signal : Color.ink.opacity(0.35)).padding(10)
                    .allowsHitTesting(false)
            } else {
                Menu { actions(s) } label: {
                    Image(systemName: "ellipsis").font(.subheadline.bold()).foregroundStyle(.white)
                        .frame(width: 30, height: 30).background(.black.opacity(0.65), in: Circle())
                        .frame(width: 44, height: 44)
                }.accessibilityLabel("Scan actions")
            }
        }
        .accessibilityAddTraits(selected.contains(s.id) ? .isSelected : [])
    }

    private func open(_ s: ScanInfo) {
        if selecting {
            if !selected.insert(s.id).inserted { selected.remove(s.id) }
        } else if s.cloud == .unavailable && !s.local {
            error = "Check that the ZIP is still in your original iCloud Drive folder, then choose that folder in Scan Settings."
        } else if !s.local { run(ScanBatch(action: .download, scans: [s])) }
        else if s.finished { model = ModelItem(scan: s.url) }
        else { error = "This scan was interrupted. You can still export its data." }
    }

    private func favoriteButton(_ s: ScanInfo) -> some View {
        let starred = favorites.names.contains(s.name)
        return Button { favorites.toggle(s.name) } label: {
            Label(starred ? "Remove Favorite" : "Favorite", systemImage: starred ? "star.slash" : "star")
        }
    }

    @ViewBuilder private func actions(_ s: ScanInfo) -> some View {
        favoriteButton(s)
        if s.local && s.finished && !s.compact {
            Button { model = ModelItem(scan: s.url, regenerate: true) } label: { Label("Regenerate Model", systemImage: "arrow.clockwise") }
            Button { view3D(s) } label: { Label("View One Depth Frame", systemImage: "camera.metering.center.weighted") }
        }
        if s.hasModel {
            Button {
                work = "Preparing STL"
                Task {
                    defer { work = nil }
                    do {
                        let url = try await Task.detached { try ModelStore.shareableSTL(s.url) }.value
                        exportFolder = url.deletingLastPathComponent()
                        sharing = ShareItem(url: url)
                    } catch { self.error = error.localizedDescription }
                }
            } label: { Label("Share Model (.stl)", systemImage: "square.and.arrow.up") }
        }
        action(.compact, [s], "cube")
        if s.local { action(.export, [s], "doc.zipper") }
        Divider()
        if s.cloud == .unavailable || s.cloud == .pending {
            Button("Check iCloud Status") { Task { await reload() } }
        }
        storageActions([s])
        deleteActions([s])
    }

    private var selectionBar: some View {
        HStack {
            Button { run(ScanBatch(action: .export, scans: selection)) } label: {
                Label("Export ZIP", systemImage: "square.and.arrow.up")
            }.disabled(selection.contains { !$0.local })
            Spacer()
            Menu { storageActions(selection) } label: { Label("iCloud", systemImage: "icloud") }
                .disabled(!selection.contains(where: ScanAction.upload.accepts) && !selection.contains(where: ScanAction.download.accepts))
            Spacer()
            if selection.count == 1, let scan = selection.first, ScanAction.compact.accepts(scan) {
                Button("Compact") { confirmation = ScanBatch(action: .compact, scans: [scan]) }
                Spacer()
            }
            Menu { deleteActions(selection) } label: { Image(systemName: "trash").foregroundStyle(.red).frame(width: 44, height: 44) }
                .accessibilityLabel("Delete copies")
                .disabled(!selection.contains(where: ScanAction.removeLocal.accepts) && !selection.contains(where: ScanAction.removeCloud.accepts))
        }
        .font(.subheadline.weight(.semibold)).padding(.horizontal, 20).padding(.vertical, 6)
        .background(.regularMaterial).disabled(selection.isEmpty)
    }

    @ViewBuilder private func storageActions(_ items: [ScanInfo]) -> some View {
        action(.upload, items, "icloud.and.arrow.up")
        action(.download, items, "icloud.and.arrow.down")
    }

    @ViewBuilder private func deleteActions(_ items: [ScanInfo]) -> some View {
        let backedUp = items.filter { $0.local && $0.cloud == .verified }
        if !backedUp.isEmpty && items.contains(where: { $0.cloud == .none }) {
            Button(role: .destructive) {
                confirmation = ScanBatch(action: .removeLocal, scans: backedUp)
            } label: {
                Label("Remove Only Backed-Up Downloads (\(backedUp.count))", systemImage: "icloud")
            }
        }
        action(.removeLocal, items, "iphone")
        action(.removeCloud, items, "icloud.slash")
    }

    @ViewBuilder private func action(_ kind: ScanAction, _ items: [ScanInfo], _ icon: String) -> some View {
        let matching = items.filter(kind.accepts)
        let deletion = kind == .removeLocal || kind == .removeCloud || kind == .compact
        if !matching.isEmpty {
            Button(role: deletion ? .destructive : nil) {
                let batch = ScanBatch(action: kind, scans: matching)
                if deletion { confirmation = batch }
                else if kind == .upload && !ScanArchive.configured { pendingUpload = batch; explainFolder = true }
                else { run(batch) }
            } label: {
                Label(kind.rawValue + (items.count > 1 ? " (\(matching.count))" : ""), systemImage: icon)
            }
        }
    }

    private func endSelection() { selecting = false; selected.removeAll() }

    private func reload() async {
        let token = UUID()
        generation = token
        let items = await Task.detached { ScanArchive.library() }.value
        guard token == generation else { return }
        scans = items
        selected.formIntersection(items.map(\.id))
        loading = false
    }

    private func cleanExport() {
        if let exportFolder { try? FileManager.default.removeItem(at: exportFolder) }
        exportFolder = nil
    }

    private func run(_ batch: ScanBatch) {
        guard !busy else { return }
        let kind = batch.action, items = batch.scans
        let ids = Set(items.map(\.id))
        let title: String
        switch kind {
        case .upload: title = "Preparing iCloud archive"
        case .download: title = "Downloading and restoring"
        case .removeLocal: title = "Checking and removing scans"
        case .removeCloud: title = "Removing iCloud archives"
        case .compact: title = "Saving editable color model"
        case .export: title = "Creating ZIP"
        }
        work = title
        fraction = 0
        generation = UUID()
        Task {
            var failures = [String]()
            var exported: URL?
            for (i, s) in items.enumerated() {
                let count = kind == .export ? 1 : items.count
                fraction = Double(i) / Double(count)
                work = count > 1 ? "\(title) · \(i + 1) of \(count)" : title
                let progress: @Sendable (Double) -> Void = { value in
                    Task { @MainActor in fraction = max(fraction, (Double(i) + value) / Double(count)) }
                }
                let result = await Task.detached { () -> Result<URL?, Error> in
                    Result {
                        switch kind {
                        case .compact: try CompactScan.convert(s.url)
                        case .upload: try ScanArchive.upload(s, progress: progress)
                        case .download: try ScanArchive.download(s, progress: progress)
                        case .removeLocal: try ScanArchive.removeLocal(s)
                        case .removeCloud: try ScanArchive.removeCloud(s)
                        case .export: return try ScanArchive.export(items, progress: progress)
                        }
                        return nil
                    }
                }.value
                switch result {
                case .success(let url):
                    exported = url
                    if kind.lastCopy(s) { favorites.remove([s.name]); names.remove([s.name]) }
                case .failure(let e): failures.append("\(s.name) — \(e.localizedDescription)")
                }
                if kind == .export { break }
            }
            await reload()
            endSelection()
            work = nil
            if let exported {
                exportFolder = exported.deletingLastPathComponent()
                sharing = ShareItem(url: exported)
            }
            if !failures.isEmpty { error = failures.joined(separator: "\n") }
            else if kind == .upload && scans.contains(where: { ids.contains($0.id) && $0.cloud != .verified }) {
                error = "ZIPs saved to the selected folder. Facer will keep your iPhone copies until iCloud confirms the uploads. If confirmation is unavailable, check the archives in Files."
            }
        }
    }

    private func view3D(_ s: ScanInfo) {
        Task {
            if let snap = await Task.detached(operation: { DepthSnapshot.load(session: s.url) }).value {
                viewing = SelfieItem(snapshot: snap, title: "One frame of \(ScanInfo.title(s.name))")
            } else { error = "Couldn’t read a frame from \(s.name)." }
        }
    }
}

private struct ScanPreview: View {
    let scan: ScanInfo
    let painted: Bool
    let paused: Bool
    @State private var image: UIImage?

    var body: some View {
        Color.shelfFloor.overlay {
            if let image { Image(uiImage: image).resizable().scaledToFill() }
            else { Image(systemName: scan.finished ? "cube" : "exclamationmark.triangle").font(.title2).foregroundStyle(Color.ink.opacity(0.72)) }
        }
        .overlay(alignment: .bottomTrailing) {
            if !scan.local { Image(systemName: "icloud.and.arrow.down.fill").padding(6).background(.black.opacity(0.65), in: Circle()).padding(3) }
        }
        .task(id: "\(scan.name)-\(painted)-\(paused)-\(scan.local)-\(scan.hasModel)") {
            guard !paused else { return }
            image = UIImage(contentsOfFile: scan.thumbnail(painted).path)
            await ThumbnailWorker.shared.render(scan, painted: painted)
            if !Task.isCancelled { image = UIImage(contentsOfFile: scan.thumbnail(painted).path) }
        }
    }
}
