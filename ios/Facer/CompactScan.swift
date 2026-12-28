import Foundation

/// No per-frame metadata or source files are required by a compact model.
struct CompactScan: Codable {
    static let warning = "Keep the editable model and color. Permanently remove the original photos and depth frames from this iPhone. You won’t be able to regenerate from these frames. Existing iCloud archives stay unchanged."

    static func convert(_ scan: URL) throws {
        let pending = PendingModels.shared
        guard pending.begin(scan) else { throw LibraryError("This model is still being saved.") }
        defer { pending.end(scan) }
        try finish(scan, keepRaw: false) { pending.update(scan, $0) }
    }

    let frames: Int
    let seconds: Double

    static func read(_ scan: URL) throws -> CompactScan {
        try JSONDecoder().decode(Self.self, from: Data(contentsOf: scan.appendingPathComponent("compact.json")))
    }

    /// Used both at the end of capture and when converting a selected raw scan.
    static func finish(_ scan: URL, keepRaw: Bool, progress: (String) -> Void) throws {
        guard !ModelStore.isCompact(scan), let (mesh, info) = ModelStore.load(scan),
              info.triangles == mesh.faces.count else { throw LibraryError("Couldn’t verify the saved geometry.") }
        if !keepRaw {
            progress("Checking editable model…")
            // Avoid allocating another pair of GPU buffers during verification.
            do {
                try autoreleasepool { _ = try StoredVolume.unpack(Data(contentsOf: ModelStore.volume(scan))) }
            } catch {
                throw LibraryError("The editable volume is missing or unreadable. Keep this scan or regenerate the model before converting.")
            }
        }
        progress("Preparing color…")
        let surface = try PhotoPaint.surface(mesh, scan: scan, saving: true, progress: progress)
        try Task.checkCancellation()
        progress("Saving color…")
        let saved = try SavedSurface(surface, mesh: mesh)
        if keepRaw {
            try saved.write(to: scan)
            ModelStore.writeThumbnail(mesh, to: ModelStore.paintedThumb(scan), colors: surface)
            return
        }
        try compact(scan, mesh: mesh, saved: saved, progress: progress)
    }

    private static func compact(_ scan: URL, mesh: FusedMesh, saved: SavedSurface, progress: (String) -> Void) throws {
        let fm = FileManager.default
        let summary = ScanInfo.load(scan)
        guard summary.finished, summary.frames > 0, !summary.compact else {
            throw LibraryError("The scan hasn’t finished saving.")
        }
        let session = try FusionSession(root: scan)
        guard session.frames.count == summary.frames else { throw LibraryError("Incomplete frame list.") }
        let rawFiles = Set(session.frames.flatMap { [$0.depthFile, $0.colorFile].compactMap { $0 } })
        let staging = try fm.url(for: .itemReplacementDirectory, in: .userDomainMask,
                                 appropriateFor: scan, create: true)
        defer { try? fm.removeItem(at: staging) }
        // Copy the model and preserve unrelated user files. Never follow symlinks.
        let omit: Set<String> = ["session.json", "model/head.stl", "model/cameras.json",
                                 "model/photo-v1.bin", "model/surface-v1.plist", "model/painted.jpg"]
        for path in try ScanArchive.files(scan) where !omit.contains(path) {
            if rawFiles.contains(path), path.hasPrefix("depth/") || path.hasPrefix("color/") { continue }
            let dest = staging.appendingPathComponent(path)
            try fm.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.copyItem(at: scan.appendingPathComponent(path), to: dest)
        }
        let compact = CompactScan(frames: summary.frames, seconds: summary.seconds)
        try JSONEncoder().encode(compact).write(to: staging.appendingPathComponent("compact.json"))
        try saved.write(to: staging)
        progress("Verifying saved color…")
        guard let (check, _) = ModelStore.load(staging), check.vertices == mesh.vertices, check.faces == mesh.faces,
              try SavedSurface.read(staging) == saved,
              let surface = try saved.surface(for: check, transfer: false),
              try Self.read(staging).frames == summary.frames,
              try ScanArchive.hash(ModelStore.volume(scan)) == ScanArchive.hash(ModelStore.volume(staging))
        else { throw LibraryError("Couldn’t verify the compact model.") }
        ModelStore.writeThumbnail(check, to: ModelStore.paintedThumb(staging), colors: surface)
        try Task.checkCancellation()
        // Atomic swap on the same filesystem. The original stays intact until
        // publication succeeds, then the replacement directory holds the raw scan.
        guard renamex_np(scan.path, staging.path, UInt32(RENAME_SWAP)) == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
    }
}
