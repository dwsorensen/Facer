import Foundation
import ImageIO
import simd
import UniformTypeIdentifiers

/// Permanent color samples in world coordinates. Keep the original samples across
/// edits so repeated cuts and smoothing never resample an already resampled mesh.
struct SavedSurface: Codable, Equatable {
    let positions: Data
    let rgba: Data
    let uv: Data
    let texture: Data?

    static func file(_ scan: URL) -> URL { scan.appendingPathComponent("model/surface-v1.plist") }

    init(_ surface: PhotoPaint.Surface, mesh: FusedMesh) throws {
        guard surface.colors.count == mesh.vertices.count,
              surface.uv.count == (surface.texture == nil ? 0 : mesh.vertices.count)
        else { throw CocoaError(.fileWriteUnknown) }
        positions = mesh.vertices.withUnsafeBytes { Data($0) }
        rgba = surface.colors.withUnsafeBytes { Data($0) }
        uv = surface.uv.withUnsafeBytes { Data($0) }
        texture = try surface.texture.map { try Self.textureData($0, surface) }
    }

    // Retain the projected face with a filtering margin, without saving the
    // original camera frame, its metadata or the surrounding background.
    private static func textureData(_ image: CGImage, _ surface: PhotoPaint.Surface) throws -> Data {
        let w = image.width, h = image.height, tile = 16
        let cols = (w + tile - 1) / tile, rows = (h + tile - 1) / tile
        var used = [Bool](repeating: false, count: cols * rows)
        for i in surface.uv.indices where surface.colors[i].w > 0 {
            let p = surface.uv[i]
            guard p.x >= 0, p.x < 1, p.y >= 0, p.y < 1 else { continue }
            used[Int(p.y * Float(h)) / tile * cols + Int(p.x * Float(w)) / tile] = true
        }
        guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 4*w,
                                  space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { throw CocoaError(.fileWriteUnknown) }
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        for y in 0..<rows {
            for x in 0..<cols {
                let near = max(0,y-1)...min(rows-1,y+1)
                if near.contains(where: { row in
                    used[(row*cols+max(0,x-1))...(row*cols+min(cols-1,x+1))].contains(true)
                }) { continue }
                ctx.clear(CGRect(x: x*tile, y: h-(y+1)*tile, width: tile, height: tile))
            }
        }
        let data = NSMutableData()
        guard let masked = ctx.makeImage(),
              let dest = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil)
        else { throw CocoaError(.fileWriteUnknown) }
        CGImageDestinationAddImage(dest, masked, nil)
        guard CGImageDestinationFinalize(dest) else { throw CocoaError(.fileWriteUnknown) }
        return data as Data
    }

    func write(to scan: URL) throws {
        let encoder = PropertyListEncoder()
        encoder.outputFormat = .binary
        try encoder.encode(self).write(to: Self.file(scan), options: .atomic)
    }

    static func read(_ scan: URL) throws -> Self {
        try PropertyListDecoder().decode(Self.self, from: Data(contentsOf: file(scan), options: .mappedIfSafe))
    }

    func surface(for mesh: FusedMesh, transfer: Bool) throws -> PhotoPaint.Surface? {
        let n = rgba.count / 4
        guard n > 0, rgba.count == 4*n, positions.count == 16*n,
              uv.count == (texture == nil ? 0 : 8*n) else { throw CocoaError(.fileReadCorruptFile) }
        let exact = mesh.vertices.withUnsafeBytes { positions.elementsEqual($0) }
        guard exact || transfer else { return nil }
        var result = PhotoPaint.Surface(colors: rgba.withUnsafeBytes { Array($0.bindMemory(to: PhotoPaint.RGBA.self)) })
        if let texture {
            guard let src = CGImageSourceCreateWithData(texture as CFData, nil),
                  let image = CGImageSourceCreateImageAtIndex(src, 0, [kCGImageSourceShouldCacheImmediately: true] as CFDictionary),
                  CGImageSourceGetStatusAtIndex(src, 0) == .statusComplete
            else { throw CocoaError(.fileReadCorruptFile) }
            result.texture = image
            result.uv = uv.withUnsafeBytes { Array($0.bindMemory(to: SIMD2<Float>.self)) }
        }
        if exact { return result }
        let points = positions.withUnsafeBytes { Array($0.bindMemory(to: SIMD3<Float>.self)) }
        return try Self.transfer(result, points: points, mesh: mesh)
    }

    /// Search neighboring 2 mm cells for a nearby measured surface. New areas
    /// such as the flat base have no photo samples and use a neutral fill.
    private static func transfer(_ source: PhotoPaint.Surface, points: [SIMD3<Float>], mesh: FusedMesh) throws -> PhotoPaint.Surface {
        typealias Cell = SIMD3<Int32>
        func cell(_ p: SIMD3<Float>) -> Cell { Cell((p * 500).rounded(.down)) }
        var heads = [Cell: Int]()
        var next = [Int](repeating: -1, count: points.count)
        for (i, p) in points.enumerated() {
            guard p.x.isFinite && p.y.isFinite && p.z.isFinite && simd_abs(p).max() < 100 else { throw CocoaError(.fileReadCorruptFile) }
            next[i] = heads.updateValue(i, forKey: cell(p)) ?? -1
        }
        var out = PhotoPaint.Surface(colors: [], texture: source.texture)
        out.colors.reserveCapacity(mesh.vertices.count)
        if source.texture != nil { out.uv.reserveCapacity(mesh.vertices.count) }
        for (i, p) in mesh.vertices.enumerated() {
            if i % 4096 == 0 { try Task.checkCancellation() }
            let c = cell(p)
            var best = -1, distance: Float = 0.004 * 0.004
            for x: Int32 in -1...1 { for y: Int32 in -1...1 { for z: Int32 in -1...1 {
                var j = heads[c &+ Cell(x,y,z)] ?? -1
                while j >= 0 {
                    let d = simd_distance_squared(p, points[j])
                    if d < distance { distance = d; best = j }
                    j = next[j]
                }
            } } }
            out.colors.append(best < 0 ? PhotoPaint.RGBA(98,94,91,0) : source.colors[best])
            if source.texture != nil { out.uv.append(best < 0 ? .zero : source.uv[best]) }
        }
        return out
    }
}
