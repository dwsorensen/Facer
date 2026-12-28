import Foundation
import CryptoKit
import ZIPFoundation

enum CloudState { case none, pending, verified, unavailable }

struct LibraryError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

/// A receipt belongs to one specific ZIP in the user-picked directory. Keep it
/// outside Documents/Scans so removing a local scan never removes its index.
struct Receipt: Codable {
    let name: String
    let file: String
    let digest: Data
    let bytes: Int64
    let finished: Bool
    let seconds: Double
    let frames: Int

    func entry(_ state: CloudState) -> ScanInfo {
        ScanInfo(local: false, cloud: state, url: ScanInfo.scansFolder().appendingPathComponent(name),
                 name: name, frames: frames, seconds: seconds, bytes: bytes, finished: finished)
    }
}

enum ScanArchive {
    static let fm = FileManager.default
    static let root = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("ScanArchives")
    static func cache(_ name: String) -> URL { root.appendingPathComponent(name) }
    static func index(_ name: String) -> URL { cache(name).appendingPathComponent("receipt.json") }
    static let bookmark = "scanDriveFolder"
    static var configured: Bool { UserDefaults.standard.data(forKey: bookmark) != nil }

    static func remember(_ url: URL) throws {
        guard url.startAccessingSecurityScopedResource() else { throw CocoaError(.fileReadNoPermission) }
        defer { url.stopAccessingSecurityScopedResource() }
        let values = try url.resourceValues(forKeys: [.isDirectoryKey, .isUbiquitousItemKey])
        guard values.isDirectory == true, values.isUbiquitousItem == true else {
            throw LibraryError("Choose a folder inside iCloud Drive, such as iCloud Drive/Facer.")
        }
        let data = try url.bookmarkData(options: .minimalBookmark, includingResourceValuesForKeys: nil, relativeTo: nil)
        UserDefaults.standard.set(data, forKey: bookmark)
    }

    static func withFolder<T>(_ action: (URL) throws -> T) throws -> T {
        var stale = false
        guard let data = UserDefaults.standard.data(forKey: bookmark),
              let url = try? URL(resolvingBookmarkData: data, options: .withoutUI, relativeTo: nil, bookmarkDataIsStale: &stale),
              url.startAccessingSecurityScopedResource() else {
            throw LibraryError("Choose your original iCloud Drive folder again in Scan Settings.")
        }
        defer { url.stopAccessingSecurityScopedResource() }
        if stale { try remember(url) }
        return try action(url)
    }

    static func status(_ url: URL) -> CloudState {
        guard let v = try? url.resourceValues(forKeys: [.isUbiquitousItemKey, .ubiquitousItemIsUploadedKey,
            .ubiquitousItemUploadingErrorKey, .ubiquitousItemHasUnresolvedConflictsKey, .ubiquitousItemIsUploadingKey]),
            v.isUbiquitousItem == true, v.ubiquitousItemUploadingError == nil,
            v.ubiquitousItemHasUnresolvedConflicts != true else { return .unavailable }
        return v.ubiquitousItemIsUploaded == true && v.ubiquitousItemIsUploading != true ? .verified : .pending
    }

    static func receipt(_ name: String) throws -> Receipt {
        let r = try JSONDecoder().decode(Receipt.self, from: Data(contentsOf: index(name)))
        guard r.name == name, r.file == (r.file as NSString).lastPathComponent,
              r.file.hasSuffix(".zip") else { throw CocoaError(.fileReadCorruptFile) }
        return r
    }

    static func refreshed(_ scans: [ScanInfo]) -> [ScanInfo] {
        scans.map { scan in
            guard scan.cloud != .none, let r = try? receipt(scan.name) else { return scan }
            var updated = scan
            updated.cloud = (try? withFolder { status($0.appendingPathComponent(r.file)) }) ?? .unavailable
            return updated
        }
    }

    static func library() -> [ScanInfo] {
        var scans = Dictionary(uniqueKeysWithValues: ScanInfo.loadAll().map { ($0.name, $0) })
        #if DEBUG && targetEnvironment(simulator)
        if ProcessInfo.processInfo.arguments.contains("-sampleLibrary") { return Array(scans.values) }
        #endif
        let names = (try? fm.contentsOfDirectory(atPath: root.path)) ?? []
        for name in names {
            guard let r = try? receipt(name) else {
                if fm.fileExists(atPath: index(name).path) { scans[name]?.cloud = .unavailable }
                continue
            }
            if scans[name] == nil { scans[name] = r.entry(.unavailable) }
            scans[name]?.cloud = .unavailable
        }
        return refreshed(Array(scans.values))
    }

    static func hash(_ url: URL) throws -> Data {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hash = SHA256()
        while let block = try handle.read(upToCount: 1024 * 1024), !block.isEmpty {
            hash.update(data: block)
        }
        return Data(hash.finalize())
    }

    // Enumerate explicitly. A read failure must never produce a silently partial backup.
    static func files(_ folder: URL, prefix: String = "") throws -> [String] {
        var paths = [String]()
        for url in try fm.contentsOfDirectory(at: folder, includingPropertiesForKeys: [.isDirectoryKey, .isRegularFileKey, .isSymbolicLinkKey]) {
            let values = try url.resourceValues(forKeys: [.isDirectoryKey, .isRegularFileKey, .isSymbolicLinkKey])
            let path = prefix + url.lastPathComponent
            if values.isSymbolicLink == true { throw CocoaError(.fileReadUnsupportedScheme) }
            if values.isDirectory == true {
                paths += try files(url, prefix: path + "/")
            } else if values.isRegularFile == true {
                paths.append(path)
            } else { throw CocoaError(.fileReadUnknown) }
        }
        return paths
    }

    static func zip(_ scans: [ScanInfo], to url: URL, progress: (Double) -> Void) throws {
        let archive = try Archive(url: url, accessMode: .create)
        for (i, s) in scans.enumerated() {
            guard s.local, !PendingModels.shared.isPending(s.url) else { throw LibraryError("Wait for the scan to finish or download it first.") }
            let paths = try files(s.url)
            guard !paths.isEmpty else { throw LibraryError("The scan folder is empty.") }
            for (j, path) in paths.enumerated() {
                try archive.addEntry(with: s.name + "/" + path, fileURL: s.url.appendingPathComponent(path),
                                     compressionMethod: path.hasSuffix(".jpg") ? .none : .deflate, bufferSize: 256 * 1024)
                if j % 10 == 0 { progress((Double(i) + Double(j)/Double(paths.count))/Double(scans.count)) }
            }
        }
        progress(1)
    }

    static func export(_ scans: [ScanInfo], progress: (Double) -> Void) throws -> URL {
        let dir = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let dest = dir.appendingPathComponent(scans.count == 1 ? "\(scans[0].name).zip" : "Facer Scans.zip")
        do { try zip(scans, to: dest, progress: progress); return dest }
        catch { try? fm.removeItem(at: dir); throw error }
    }

    static func coordinated(_ url: URL, writing: NSFileCoordinator.WritingOptions? = nil,
                            action: (URL) throws -> Void) throws {
        var error: NSError?
        var result: Result<Void, Error> = .failure(CocoaError(.fileReadUnknown))
        let c = NSFileCoordinator()
        if let writing {
            c.coordinate(writingItemAt: url, options: writing, error: &error) { u in result = Result { try action(u) } }
        } else {
            c.coordinate(readingItemAt: url, options: [], error: &error) { u in result = Result { try action(u) } }
        }
        if let error { throw error }
        try result.get()
    }

    static func upload(_ s: ScanInfo, progress: (Double) -> Void) throws {
        guard !fm.fileExists(atPath: index(s.name).path) else { throw LibraryError("This scan already has an archive.") }
        let temp = try export([s]) { progress($0 * 0.8) }
        defer { try? fm.removeItem(at: temp.deletingLastPathComponent()) }
        let receipt = Receipt(name: s.name, file: "Facer-\(s.name)-\(UUID().uuidString.prefix(8)).zip",
                              digest: try hash(temp), bytes: s.bytes, finished: s.finished, seconds: s.seconds, frames: s.frames)
        try fm.createDirectory(at: cache(s.name), withIntermediateDirectories: true)
        try withFolder { folder in
            try coordinated(folder.appendingPathComponent(receipt.file), writing: []) { dest in
                try fm.copyItem(at: temp, to: dest)
            }
        }
        try JSONEncoder().encode(receipt).write(to: index(s.name), options: .atomic)
        progress(1)
    }

    static func check(_ url: URL, _ r: Receipt) throws {
        guard try hash(url) == r.digest else {
            throw LibraryError("The archive has changed. Check the ZIP in Files before continuing.")
        }
    }

    // Before discarding local data, compare the actual contents, including edits
    // made after upload. Only disposable render caches may differ.
    static func compare(_ url: URL, local: URL) throws {
        let archive = try Archive(url: url, accessMode: .read)
        let prefix = local.lastPathComponent + "/"
        let caches: Set<String> = ["model/thumb.jpg", "model/painted.jpg", "model/photo-v1.bin"]
        var remaining = Set(try files(local)).subtracting(caches)
        let changed = LibraryError("The iPhone copy differs from the archive. Keep it, remove the old iCloud ZIP and send the updated scan again.")
        for entry in archive {
            guard entry.path.hasPrefix(prefix), entry.type == .file else { throw changed }
            let path = String(entry.path.dropFirst(prefix.count))
            if caches.contains(path) { continue }
            guard remaining.remove(path) != nil else { throw changed }
            var digest = SHA256()
            let crc = try archive.extract(entry) { digest.update(data: $0) }
            guard crc == entry.checksum, try hash(local.appendingPathComponent(path)) == Data(digest.finalize()) else { throw changed }
        }
        guard remaining.isEmpty else { throw changed }
    }

    static func removeLocal(_ s: ScanInfo) throws {
        guard !PendingModels.shared.isPending(s.url) else { throw LibraryError("This model is still being saved.") }
        if s.cloud == .none && !fm.fileExists(atPath: index(s.name).path) {
            try fm.removeItem(at: s.url)
            return
        }
        let r = try receipt(s.name)
        try withFolder { folder in
            let archive = folder.appendingPathComponent(r.file)
            guard status(archive) == .verified else { throw LibraryError("iCloud hasn’t confirmed this upload. Your local scan is safe.") }
            try coordinated(archive) { file in
                try check(file, r)
                try compare(file, local: s.url)
                let target = cache(s.name)
                try fm.createDirectory(at: ModelStore.folder(target), withIntermediateDirectories: true)
                for thumb in [ModelStore.thumb, ModelStore.paintedThumb] {
                    if fm.fileExists(atPath: thumb(s.url).path) {
                        try Data(contentsOf: thumb(s.url)).write(to: thumb(target), options: .atomic)
                    }
                }
                try fm.removeItem(at: s.url)
            }
        }
    }

    static func removeCloud(_ s: ScanInfo) throws {
        let r = try receipt(s.name)
        try withFolder { folder in
            let archive = folder.appendingPathComponent(r.file)
            guard status(archive) == .verified else { throw LibraryError("Check the iCloud archive and try again.") }
            try coordinated(archive, writing: .forDeleting) { file in
                if s.local && !fm.fileExists(atPath: s.url.path) { throw LibraryError("Local copy missing. Refresh the library first.") }
                try check(file, r)
                try fm.removeItem(at: file)
            }
        }
        try fm.removeItem(at: cache(s.name))
    }

    static func restore(_ file: URL, receipt r: Receipt, destination: URL, progress: (Double) -> Void) throws {
        try check(file, r)
        let parent = destination.deletingLastPathComponent()
        try fm.createDirectory(at: parent, withIntermediateDirectories: true)
        let stage = parent.appendingPathComponent(".restore-" + UUID().uuidString)
        try fm.createDirectory(at: stage, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: stage) }
        let archive = try Archive(url: file, accessMode: .read)
        var bytes: UInt64 = 0
        for e in archive {
            let parts = e.path.components(separatedBy: "/")
            guard e.type == .file, parts.count > 1, parts.first == r.name,
                  !parts.contains(where: { ["", ".", ".."].contains($0) }) else { throw CocoaError(.fileReadCorruptFile) }
            let out = stage.appendingPathComponent(e.path)
            try fm.createDirectory(at: out.deletingLastPathComponent(), withIntermediateDirectories: true)
            guard try archive.extract(e, to: out, bufferSize: 256 * 1024) == e.checksum else { throw CocoaError(.fileReadCorruptFile) }
            bytes += e.uncompressedSize
            progress(min(1, Double(bytes)/Double(max(1, r.bytes))))
        }
        try fm.moveItem(at: stage.appendingPathComponent(r.name), to: destination)
    }

    static func download(_ s: ScanInfo, progress: (Double) -> Void) throws {
        let r = try receipt(s.name)
        try withFolder { folder in
            let file = folder.appendingPathComponent(r.file)
            try? fm.startDownloadingUbiquitousItem(at: file)
            try coordinated(file) { try restore($0, receipt: r, destination: s.url, progress: progress) }
        }
    }
}
