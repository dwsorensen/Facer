import SwiftUI

let mint = Color(red: 0.36, green: 0.89, blue: 0.78)
let panel = Color(red: 0.094, green: 0.102, blue: 0.118)

@main
struct FacerApp: App {
    @StateObject var library = Library()

    init() { WalkCheck.runIfRequested(); MouthCheck.runIfRequested() }

    var body: some Scene {
        Window("Facer", id: "library") {
            Workspace(library: library)
                .frame(minWidth: 960, minHeight: 610)
                .preferredColorScheme(.dark)
                .tint(mint)
                .onAppear { library.restore(); WalkCheck.appCheck(library) }
                .onOpenURL { library.open($0) }
                .dropDestination(for: URL.self) { items, _ in
                    guard let url = items.first else { return false }
                    library.open(url)
                    return true
                }
                .alert("Couldn’t open scans", isPresented: Binding(get: { library.error != nil },
                    set: { if !$0 { library.error = nil } })) { Button("OK") {} }
                    message: { Text(library.error ?? "") }
        }
        .defaultSize(width: 1320, height: 850)
        .windowStyle(.hiddenTitleBar)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open Scan Folder…") { library.choose() }.keyboardShortcut("o")
                Button("Reload Scans") { if let url = library.folder { library.open(url) } }
                    .keyboardShortcut("r").disabled(library.folder == nil)
            }
        }
    }
}

struct SectionTitle: View {
    let text: String
    init(_ text: String) { self.text = text }
    var body: some View {
        Text(text.uppercased()).font(.system(size: 10, weight: .bold)).tracking(1.5)
            .foregroundStyle(.secondary)
    }
}

struct Workspace: View {
    @ObservedObject var library: Library
    @State private var sidebar = true
    @State private var inspector = true

    var body: some View {
        HStack(spacing: 0) {
            if sidebar {
                LibraryView(library: library)
                    .frame(width: 248)
                Divider()
            }
            VStack(spacing: 0) {
                HStack(spacing: 16) {
                    Button { sidebar.toggle() } label: { Image(systemName: "sidebar.left") }
                        .help("Toggle library").keyboardShortcut("s", modifiers: [.control, .command])
                    if let scan = library.scans.first(where: { $0.id == library.selected }) {
                        Text(scan.title).font(.headline)
                        Text(scan.detail).foregroundStyle(.secondary).monospacedDigit()
                        Button { library.toggle(scan) } label: {
                            Image(systemName: library.starred(scan) ? "star.fill" : "star")
                                .foregroundStyle(library.starred(scan) ? Color.yellow : .secondary)
                        }.help("Favorite")
                    }
                    Spacer()
                    if library.loading { ProgressView().controlSize(.small) }
                    Button { library.choose() } label: { Image(systemName: "folder") }.help("Open folder  ⌘O")
                    Button { inspector.toggle() } label: { Image(systemName: "sidebar.right") }
                        .help("Toggle inspector").keyboardShortcut("i")
                }
                .font(.system(size: 15)).buttonStyle(.plain).padding(.horizontal, 20).frame(height: 50)
                Divider()
                if let scan = library.scans.first(where: { $0.id == library.selected }) {
                    Studio(scan: scan, inspector: inspector)
                        .id(scan.id.path + library.revision.uuidString)
                } else {
                    VStack(spacing: 16) {
                        Image(systemName: "viewfinder.circle").font(.system(size: 64, weight: .light)).foregroundStyle(mint)
                        Text("Explore your scans").font(.title.bold())
                        Text("Drop a scan folder here, or open a library of scans.").foregroundStyle(.secondary)
                        Button("Open Folder…") { library.choose() }.buttonStyle(.borderedProminent).controlSize(.large)
                    }.frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }
        }.background(panel.ignoresSafeArea())
    }
}

struct LibraryView: View {
    @ObservedObject var library: Library
    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 9) {
                Image(systemName: "faceid").foregroundStyle(mint).font(.title2.bold())
                Text("Facer").font(.system(size: 20, weight: .semibold, design: .rounded))
                Spacer()
                Text("\(library.visible.count)").monospacedDigit().foregroundStyle(.secondary)
            }.frame(height: 50).padding(.horizontal, 18)
            HStack {
                Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                TextField("Search scans", text: $library.search).textFieldStyle(.plain)
                if !library.search.isEmpty {
                    Button { library.search = "" } label: { Image(systemName: "xmark.circle.fill") }.buttonStyle(.plain)
                }
            }.padding(9).background(.white.opacity(0.055), in: RoundedRectangle(cornerRadius: 8)).padding(.horizontal, 14)
            Picker("Filter", selection: $library.favoritesOnly) {
                Text("All scans").tag(false)
                Text("Favorites").tag(true)
            }.labelsHidden().pickerStyle(.segmented).padding(14)
            Divider()
            let items = library.visible
            List(selection: $library.selected) {
                ForEach(items) { scan in
                    HStack(spacing: 12) {
                        Thumbnail(url: scan.thumbnail)
                        VStack(alignment: .leading, spacing: 5) {
                            Text(scan.title).fontWeight(.medium).foregroundStyle(.white).lineLimit(1)
                            Text(scan.detail).font(.caption).monospacedDigit().foregroundStyle(.secondary)
                        }
                        Spacer()
                        if library.starred(scan) { Image(systemName: "star.fill").foregroundStyle(.yellow).font(.caption) }
                    }
                    .padding(.vertical, 4).tag(scan.id)
                    .listRowSeparator(.hidden)
                    .listRowBackground(library.selected == scan.id ? mint.opacity(0.13) : .clear)
                    .contextMenu {
                        Button(library.starred(scan) ? "Remove Favorite" : "Favorite") { library.toggle(scan) }
                        Button("Reveal in Finder") { NSWorkspace.shared.activateFileViewerSelecting([scan.id]) }
                    }
                }
            }.listStyle(.plain).scrollContentBackground(.hidden)
                .overlay { if items.isEmpty && !library.scans.isEmpty { Text("No matching scans").foregroundStyle(.secondary) } }
            Divider()
            Button { library.choose() } label: {
                HStack {
                    Image(systemName: "folder").foregroundStyle(mint)
                    Text(library.folder?.lastPathComponent ?? "Open Folder…").lineLimit(1)
                    Spacer()
                    Image(systemName: "chevron.up.chevron.down").foregroundStyle(.secondary)
                }.contentShape(Rectangle())
            }.buttonStyle(.plain).padding(16)
        }.background(Color.black.opacity(0.15).ignoresSafeArea())
    }
}

struct Thumbnail: View {
    let url: URL
    @State private var image: NSImage?
    var body: some View {
        Group {
            if let image { Image(nsImage: image).resizable().scaledToFill() }
            else { Image(systemName: "square.stack.3d.up").foregroundStyle(.secondary) }
        }.frame(width: 46, height: 54).background(.black).clipShape(RoundedRectangle(cornerRadius: 7))
            .task(id: url) { image = NSImage(contentsOf: url) }
    }
}
