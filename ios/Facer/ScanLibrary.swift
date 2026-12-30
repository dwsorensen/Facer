import ImageIO
import SwiftUI
import UIKit

struct ScanInfo: Identifiable, Hashable {
    var id: String { name }
    var local = true
    var cloud: CloudState = .none
    var size: String { ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file) }
    var localBytes: Int64 { local ? bytes : 0 }
    var location: String {
        switch cloud {
        case .none: return "On iPhone"
        case .verified: return local ? "iPhone + iCloud" : "iCloud only"
        case .pending: return "Upload unconfirmed"
        case .unavailable: return "Check archive"
        }
    }
    func thumbnail(_ painted: Bool) -> URL {
        let root = local ? url : ScanArchive.cache(name)
        let color = ModelStore.paintedThumb(root)
        return painted && FileManager.default.fileExists(atPath: color.path) ? color : ModelStore.thumb(root)
    }

    var url: URL
    var name: String
    var frames: Int
    var seconds: Double
    var bytes: Int64
    var finished: Bool
    var compact = false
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
        #if DEBUG && targetEnvironment(simulator)
        if ProcessInfo.processInfo.arguments.contains("-sampleLibrary") { return samples }
        #endif
        return FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("Scans")
    }

    static func directories() -> [URL] {
        let fm = FileManager.default
        guard let dirs = try? fm.contentsOfDirectory(at: scansFolder(), includingPropertiesForKeys: [.isDirectoryKey]) else { return [] }
        return dirs.filter { url in
            guard !url.lastPathComponent.hasPrefix("."),
                  let values = try? url.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey]) else { return false }
            return values.isDirectory == true && values.isSymbolicLink == false
        }.sorted { $0.lastPathComponent > $1.lastPathComponent }
    }

    static func loadAll() -> [ScanInfo] {
        directories().map { url in autoreleasepool { load(url) } }
    }

    static func load(_ url: URL) -> ScanInfo {
        var info = ScanInfo(url: url, name: url.lastPathComponent, frames: 0, seconds: 0, bytes: 0, finished: false)
        info.hasModel = ModelStore.exists(url)
        if let summary = try? CompactScan.read(url) {
            info.compact = true
            info.finished = true
            info.frames = summary.frames
            info.seconds = summary.seconds
        } else if let data = try? Data(contentsOf: url.appendingPathComponent("session.json")),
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

}

extension ScanInfo {
    /// The newest head, small, for the main screen's button.
    static func latestBust() -> UIImage? {
        let all = directories()
        guard let newest = all.first(where: ModelStore.exists) else { return nil }
        Bust.prune(keeping: Set(all.map(\.lastPathComponent)))
        Bust.ensure(newest)
        guard let src = CGImageSourceCreateWithURL(Bust.url(newest) as CFURL, nil),
              let small = CGImageSourceCreateThumbnailAtIndex(src, 0, [
                kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: 260,
                kCGImageSourceShouldCacheImmediately: true] as CFDictionary) else { return nil }
        return UIImage(cgImage: small)
    }
}

@MainActor
final class ScanFavorites: ObservableObject {
    static let shared = ScanFavorites()
    @Published private(set) var names = Set(UserDefaults.standard.stringArray(forKey: "starredScans") ?? []) {
        didSet { UserDefaults.standard.set(Array(names), forKey: "starredScans") }
    }
    func toggle(_ name: String) {
        if !names.insert(name).inserted { names.remove(name) }
    }
    func remove(_ names: Set<String>) { self.names.subtract(names) }
}

enum ScanSort: String, CaseIterable {
    case newest = "Newest first", oldest = "Oldest first", largest = "Largest on iPhone", smallest = "Smallest on iPhone"
    func before(_ a: ScanInfo, _ b: ScanInfo) -> Bool {
        if a.localBytes != b.localBytes {
            if self == .largest { return a.localBytes > b.localBytes }
            if self == .smallest { return a.localBytes < b.localBytes }
        }
        return self == .oldest ? a.name < b.name : a.name > b.name
    }
}

enum ScanAction: String {
    case upload = "Send to iCloud Drive", download = "Download to iPhone"
    case removeLocal = "Delete from iPhone", removeCloud = "Delete from iCloud Drive"
    case export = "Export ZIP"
    case compact = "Save Model & Delete Raw Scan"

    func accepts(_ s: ScanInfo) -> Bool {
        switch self {
        case .upload: return s.local && s.cloud == .none
        case .download: return !s.local && s.cloud != .unavailable
        case .removeLocal: return s.local && (s.cloud == .none || s.cloud == .verified)
        case .removeCloud: return s.cloud == .verified
        case .compact: return s.local && s.hasModel && s.finished && !s.compact && !PendingModels.shared.isPending(s.url)
        case .export: return s.local
        }
    }
    func lastCopy(_ s: ScanInfo) -> Bool {
        self == .removeLocal && s.cloud == .none || self == .removeCloud && !s.local
    }
}

struct ScanBatch: Identifiable {
    let id = UUID()
    let action: ScanAction
    let scans: [ScanInfo]

    func warning(stars: Set<String>) -> String {
        if action == .compact { return CompactScan.warning }
        let last = scans.filter(action.lastCopy).count
        let favorites = scans.filter { stars.contains($0.name) }.count
        var lines = [action == .removeLocal
            ? "Remove \(scans.storage) of scan data from this iPhone. iCloud archives will remain."
            : "Remove these archives from iCloud Drive on all devices. Local Facer copies will remain."]
        if last > 0 { lines.append("This deletes the last copy of \(last) \(last == 1 ? "scan" : "scans").") }
        if favorites > 0 { lines.append("Includes \(favorites) \(favorites == 1 ? "favorite" : "favorites").") }
        return lines.joined(separator: "\n")
    }
}

extension Array where Element == ScanInfo {
    var storage: String { ByteCountFormatter.string(fromByteCount: reduce(0) { $0 + $1.bytes }, countStyle: .file) }
}

// Serialize thumbnail rendering to limit peak memory on photo-heavy scans.
actor ThumbnailWorker {
    static let shared = ThumbnailWorker()
    func render(_ scan: ScanInfo, painted: Bool) {
        guard scan.local, scan.hasModel, !PendingModels.shared.isPending(scan.url), !Task.isCancelled else { return }
        ModelStore.ensureThumbnail(scan.url)
        let out = ModelStore.paintedThumb(scan.url)
        guard painted, !FileManager.default.fileExists(atPath: out.path),
              let (mesh, _) = ModelStore.load(scan.url),
              let colors = try? PhotoPaint.surface(mesh, scan: scan.url, progress: { _ in }),
              !Task.isCancelled else { return }
        ModelStore.writeThumbnail(mesh, to: out, colors: colors)
    }
}

#if DEBUG && targetEnvironment(simulator)
extension ScanInfo {
    // Keep UI test data out of the actual simulator library.
    private static let samples: URL = {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        for i in 1...6 {
            let dir = root.appendingPathComponent("2026120\(i)-130000")
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try? Data(#"{"frames":[]}"#.utf8).write(to: dir.appendingPathComponent("session.json"))
            try? Data(repeating: 0, count: 100000 * i).write(to: dir.appendingPathComponent("sample"))
        }
        return root
    }()
}
#endif
