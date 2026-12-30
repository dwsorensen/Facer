// Your heads, as busts on plinths. Swipe along the shelf; tap one to open it. The busts are
// pictures made once per model (Bust.swift), so nothing here loads a mesh. Storage, iCloud and
// bulk actions live in ScansView, one tap away.

import SwiftUI

/// Names people give their heads. Kept beside the scans, not in them, so a scan stays identical
/// to its archive.
@MainActor
final class ScanNames: ObservableObject {
    static let shared = ScanNames()
    private let store: UserDefaults
    private static let key = "scanNames"
    @Published private(set) var names: [String: String]

    init(store: UserDefaults = .standard) {
        self.store = store
        names = store.dictionary(forKey: Self.key) as? [String: String] ?? [:]
    }
    subscript(scan: String) -> String? { names[scan] }
    func title(_ scan: String) -> String { names[scan] ?? ScanInfo.title(scan) }
    func set(_ name: String, for scan: String) {
        let clean = name.trimmingCharacters(in: .whitespacesAndNewlines)
        names[scan] = clean.isEmpty ? nil : String(clean.prefix(40))
        store.set(names, forKey: Self.key)
    }
    func remove(_ scans: Set<String>) {
        names = names.filter { !scans.contains($0.key) }
        store.set(names, forKey: Self.key)
    }
}

/// Asks for a name.
struct RenameAlert: ViewModifier {
    let scan: String
    @Binding var shown: Bool
    @State private var text = ""
    func body(content: Content) -> some View {
        content
            .onChange(of: shown) { _, on in if on { text = ScanNames.shared[scan] ?? "" } }
            .alert("Whose head is this?", isPresented: $shown) {
                TextField("Name", text: $text).textInputAutocapitalization(.words)
                Button("Save") { ScanNames.shared.set(text, for: scan) }
                Button("Cancel", role: .cancel) {}
            }
    }
}

struct ShelfView: View {
    @Environment(\.dismiss) private var dismiss
    @ObservedObject private var names = ScanNames.shared
    @ObservedObject private var favorites = ScanFavorites.shared
    @State private var heads: [URL]?
    @State private var notes: [String: String] = [:]
    @State private var shown: String?
    @State private var model: ModelItem?
    @State private var managing = false
    @State private var renaming = false

    private var current: URL? { heads?.first { $0.lastPathComponent == shown } ?? heads?.first }

    var body: some View {
        ZStack {
            PlinthRoom()
            VStack(spacing: 0) {
                header
                if let heads {
                    if heads.isEmpty { empty } else { shelf(heads); caption }
                } else { Spacer() }
                Button { dismiss() } label: { Text("Scan someone").font(.title3.weight(.semibold)).frame(maxWidth: .infinity) }
                    .buttonStyle(PillStyle(height: 62))
                    .padding(.horizontal, 24)
                    .padding(.top, 24)
                    .padding(.bottom, 10)
            }
        }
        .foregroundStyle(Color.ink)
        .tint(.ink)
        .preferredColorScheme(.light)
        .task { await reload() }
        .fullScreenCover(item: $model, onDismiss: { Task { await reload() } }) { ModelView(scan: $0.scan) }
        .fullScreenCover(isPresented: $managing, onDismiss: { Task { await reload() } }) { ScansView() }
        .modifier(RenameAlert(scan: current?.lastPathComponent ?? "", shown: $renaming))
    }

    private var header: some View {
        HStack {
            Text(count).font(.headline).accessibilityAddTraits(.isHeader)
            Spacer()
            IconButton(icon: "square.grid.2x2", label: "All scans") { managing = true }
        }
        .padding(.leading, 24).padding(.trailing, 12).padding(.top, 8)
    }

    private var count: String {
        guard let n = heads?.count, n > 0 else { return " " }
        let words = ["", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"]
        return (n < words.count ? words[n] : "\(n)") + (n == 1 ? " head" : " heads")
    }

    // MARK: the shelf

    private func shelf(_ heads: [URL]) -> some View {
        GeometryReader { g in
            // the bust in front fills the width; its neighbours stand further back
            let width = min(g.size.width * 0.94, g.size.height * Bust.size.width / Bust.size.height)
            let step = g.size.width * 0.46
            ScrollView(.horizontal, showsIndicators: false) {
                LazyHStack(spacing: 0) {
                    ForEach(heads, id: \.lastPathComponent) { scan in
                        let name = scan.lastPathComponent
                        Button { tap(name, scan) } label: {
                            BustImage(scan: scan) { notes[name] = $0 }
                                .frame(width: width, height: width * Bust.size.height / Bust.size.width)
                                // the picture's empty sides must not cover the neighbours
                                .contentShape(Rectangle().size(width: step, height: width * 1.3).offset(x: (width - step) / 2))
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(names.title(name))
                        .accessibilityHint(name == shown ? "Opens the model" : "Brings it forward")
                        .frame(width: step, height: g.size.height, alignment: .bottom)
                        .visualEffect { view, p in
                            let d = (p.frame(in: .named("shelf")).midX - g.size.width / 2) / step, a = min(abs(d), 2)
                            return view
                                .scaleEffect(1 - 0.56 * min(a, 1) - 0.1 * max(0, a - 1), anchor: UnitPoint(x: 0.5, y: 0.97))
                                .offset(x: -d * 14, y: -g.size.height * 0.085 * min(a, 1.3))
                                .opacity(1 - max(0, a - 1.1))
                        }
                        .zIndex(name == shown ? 1 : 0)
                    }
                }
                .scrollTargetLayout()
                .padding(.horizontal, (g.size.width - step) / 2)
            }
            .coordinateSpace(.named("shelf"))
            .scrollTargetBehavior(Stops(step: step))
            .scrollPosition(id: $shown, anchor: .center)
            .scrollClipDisabled()
            .sensoryFeedback(.selection, trigger: shown) { old, new in old != nil && new != nil }
        }
        .padding(.top, 12)
    }

    private func tap(_ name: String, _ scan: URL) {
        if name == current?.lastPathComponent { model = ModelItem(scan: scan) }
        else { withAnimation(.spring(response: 0.45, dampingFraction: 0.85)) { shown = name } }
    }

    private var caption: some View {
        let name = current?.lastPathComponent ?? "", named = names[name] != nil
        return HStack(alignment: .bottom, spacing: 16) {
            Button { renaming = true } label: {
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 8) {
                        Text(names.title(name))
                            .font(.system(size: named ? 46 : 30, weight: .semibold)).tracking(named ? -1.2 : -0.5)
                            .lineLimit(1).minimumScaleFactor(0.55)
                        if favorites.names.contains(name) {
                            Image(systemName: "star.fill").font(.subheadline).accessibilityLabel("Favorite")
                        }
                    }
                    Text(notes[name] ?? (named ? ScanInfo.title(name) : "Tap to name")).font(.body)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityHint("Changes the name")
            Spacer(minLength: 0)
            Button("Open") { if let current { model = ModelItem(scan: current) } }
                .buttonStyle(PillStyle(kind: .white, height: 48))
                .fixedSize()
        }
        .padding(.horizontal, 24)
        .padding(.top, 18)
        .frame(minHeight: 96, alignment: .bottom)
        .animation(.easeOut(duration: 0.15), value: shown)
    }

    private var empty: some View {
        VStack(spacing: 0) {
            Spacer()
            EmptyPlinth().frame(width: 190, height: 96)
            Text("Nobody here yet").font(.title2.weight(.semibold)).padding(.top, 44)
            Spacer()
        }
    }

    private func reload() async {
        let found = await Task.detached { ScanInfo.directories().filter(ModelStore.exists) }.value
        heads = found
        if shown == nil || !found.contains(where: { $0.lastPathComponent == shown }) { shown = found.first?.lastPathComponent }
    }
}

/// Comes to rest with a head in the middle.
private struct Stops: ScrollTargetBehavior {
    let step: CGFloat
    func updateTarget(_ target: inout ScrollTarget, context: TargetContext) {
        guard target.anchor == nil else { return }       // scrolling to a tapped head: already exact
        target.rect.origin.x = (target.rect.origin.x / step).rounded() * step
    }
}

/// The plinth before anyone has been scanned.
private struct EmptyPlinth: View {
    var body: some View {
        Canvas { c, s in
            let e = s.height * 0.36, side = CGRect(x: 0, y: e / 2, width: s.width, height: s.height - e)
            var body = Path(side)
            body.addEllipse(in: CGRect(x: 0, y: s.height - e, width: s.width, height: e))
            c.fill(body, with: .linearGradient(Gradient(colors: [Color(white: 0.90), Color(white: 0.84), Color(white: 0.60)]),
                                               startPoint: .zero, endPoint: CGPoint(x: s.width, y: 0)))
            c.fill(Path(ellipseIn: CGRect(x: 0, y: 0, width: s.width, height: e)), with: .color(Color(white: 0.95)))
        }
        .accessibilityHidden(true)
    }
}

/// One bust, decoded off the main thread; made first if this model has no picture yet.
struct BustImage: View {
    let scan: URL
    var note: (String) -> Void = { _ in }
    @State private var image: UIImage?

    var body: some View {
        ZStack {
            if let image { Image(uiImage: image).resizable().transition(.opacity) }
            else { ProgressView() }
        }
        .animation(.easeOut(duration: 0.2), value: image == nil)
        .task(id: scan) {
            let r = await BustShelf.shared.picture(scan)
            guard !Task.isCancelled else { return }
            image = r.image
            if let n = r.note { note(n) }
        }
    }
}

/// Makes and decodes busts one at a time, and keeps the last few.
actor BustShelf {
    static let shared = BustShelf()
    private let cache: NSCache<NSString, UIImage> = {
        let c = NSCache<NSString, UIImage>()
        c.countLimit = 12
        return c
    }()

    func picture(_ scan: URL) async -> (image: UIImage?, note: String?) {
        guard !Task.isCancelled else { return (nil, nil) }
        if !PendingModels.shared.isPending(scan) { autoreleasepool { _ = Bust.ensure(scan) } }
        let file = Bust.url(scan)
        let date = (try? FileManager.default.attributesOfItem(atPath: file.path))?[.modificationDate] as? Date
        let key = "\(file.lastPathComponent) \(date?.timeIntervalSince1970 ?? 0)" as NSString
        var image = cache.object(forKey: key)
        if image == nil, let raw = UIImage(contentsOfFile: file.path) {
            image = raw.preparingForDisplay() ?? raw
            image.map { cache.setObject($0, forKey: key) }
        }
        return (image, Bust.coverage(scan)?.note)
    }
}
