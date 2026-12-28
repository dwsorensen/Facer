import Foundation
import ImageIO
import simd
import CryptoKit

struct PhotoCamera: Codable {
    let index: Int
    let columns: [SIMD4<Float>]

    static func valid(_ ids: [Int], _ poses: [simd_double4x4], _ ok: [Bool]) -> [PhotoCamera] {
        guard ids.count == poses.count, ok.count == ids.count else { return [] }
        return ids.indices.compactMap { i in
            guard ok[i] else { return nil }
            return PhotoCamera(index: ids[i], columns: (0..<4).map { SIMD4<Float>(poses[i][$0]) })
        }
    }

    static func tracked(_ engine: FusionEngine, _ ids: [Int]) -> [PhotoCamera] {
        valid(ids, engine.poses, engine.infos.map { engine.params.trackingMode == .gpt ? $0.fused : $0.ok })
    }

    static func save(_ cameras: [PhotoCamera], in folder: URL) throws {
        try JSONEncoder().encode(cameras).write(to: folder.appendingPathComponent("cameras.json"), options: .atomic)
    }

    // Legacy models predate pose storage. Track without publishing a new mesh or volume.
    static func load(_ s: FusionSession, folder: URL, progress: (String) -> Void) throws -> [PhotoCamera] {
        if let data = try? Data(contentsOf: folder.appendingPathComponent("cameras.json")),
           let saved = try? JSONDecoder().decode([PhotoCamera].self, from: data), !saved.isEmpty,
           saved.allSatisfy({ $0.columns.count == 4 && s.frames.indices.contains($0.index) }) {
            return saved
        }
        var params = FusionParams()
        params.trackingMode = s.trackingMode
        if let z = s.maxDepth { params.zMax = z }
        let engine = try FusionEngine(intrinsics: s.intrinsics, remap: s.remap, params: params)
        var ids = [Int]()
        for i in s.frames.indices {
            try Task.checkCancellation()
            if i % 10 == 0 { progress("Aligning photos · \(i + 1)/\(s.frames.count)") }
            let depth = try s.readDepth(i)
            if ids.isEmpty {
                do { try engine.begin(depth: depth, gravityCamera: s.gravityCamera(i), gyro: s.gyro(i), time: s.frames[i].t) }
                catch FusionError.emptyFirstFrame { continue }
            } else {
                _ = engine.add(depth: depth, gyro: s.gyro(i), time: s.frames[i].t)
            }
            ids.append(i)
        }
        let cameras = tracked(engine, ids)
        try Task.checkCancellation()
        #if !FACER_VIEWER
        if !cameras.isEmpty { try? save(cameras, in: folder) }
        #endif
        return cameras
    }
}

// Keep the fractional lens correction for color. Rounding to depth pixels first
// would discard almost all of the extra spatial detail in HD photographs.
struct PhotoLens {
    let center: SIMD2<Float>
    let lut: [Float]
    let scale: Float

    init(center: SIMD2<Float> = .zero, lut: [Float] = [], width: Int = 1, height: Int = 1) {
        self.center = center
        self.lut = lut
        let corner = simd_max(center, SIMD2(Float(width),Float(height))-center)
        scale = Float(lut.count-1)/max(1,simd_length(corner))
    }

    func distorted(_ uv: SIMD2<Float>) -> SIMD2<Float> {
        guard lut.count >= 2 else { return uv }
        let delta = uv-center
        let t = min(Float(lut.count-1),simd_length(delta)*scale)
        let i = min(Int(t),lut.count-2)
        return uv + delta * (lut[i] + (lut[i+1]-lut[i])*(t-Float(i)))
    }
}

enum PhotoPaint {
    struct Photo {
        let pixels: [RGBA]
        let width: Int
        let height: Int
        func sample(_ uv: SIMD2<Float>) -> SIMD4<Float> {
            let x = min(Float(width-1),max(0,uv.x*Float(width)-0.5))
            let y = min(Float(height-1),max(0,uv.y*Float(height)-0.5))
            let i = min(Int(x),width-2), j = min(Int(y),height-2)
            let k = j*width+i
            let a = SIMD4<Float>(pixels[k]), b = SIMD4<Float>(pixels[k+1])
            let c = SIMD4<Float>(pixels[k+width]), d = SIMD4<Float>(pixels[k+width+1])
            let top = a + (b-a)*(x-Float(i))
            let bottom = c + (d-c)*(x-Float(i))
            return top + (bottom-top)*(y-Float(j))
        }
    }

    struct Surface {
        var colors: [RGBA]
        var uv: [SIMD2<Float>] = []
        var texture: CGImage?
    }

    typealias RGBA = SIMD4<UInt8>

    // Use the full frontal photo as a projected texture where depth and angle
    // agree. At grazing angles blend back to the multiview vertex colors.
    static func surface(_ mesh: FusedMesh, scan: URL, saving: Bool = false, progress: (String) -> Void) throws -> Surface {
        let compact = FileManager.default.fileExists(atPath: scan.appendingPathComponent("compact.json").path)
        if compact || FileManager.default.fileExists(atPath: SavedSurface.file(scan).path) {
            progress("Loading saved color…")
            do {
                if let saved = try SavedSurface.read(scan).surface(for: mesh, transfer: compact) { return saved }
            } catch {
                if compact { throw error } // Raw scans can still be painted from the original frames.
            }
        }
        var result = Surface(colors: try paint(mesh, scan: scan, progress: progress))
        let s = try FusionSession(root: scan)
        guard let grid = s.targetGridMM, grid < 1.5 else { return result }
        let cameras = try PhotoCamera.load(s, folder: scan.appendingPathComponent("model"), progress: progress)
        guard let camera = cameras.first(where: { $0.columns[2].z > 0.97 && s.frames[$0.index].colorFile != nil }),
              let file = s.frames[camera.index].colorFile else { return result }
        guard let source = CGImageSourceCreateWithURL(scan.appendingPathComponent(file) as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil),
              let depth = try? s.readDepth(camera.index) else {
            if saving { throw FusionError.message("Couldn’t load the front texture and depth.") }
            return result
        }
        try Task.checkCancellation()
        let k = s.intrinsics
        let axes = camera.columns.map { SIMD3($0.x,$0.y,$0.z) }
        let normals = mesh.shadingNormals()
        let size = SIMD2(Float(k.width),Float(k.height))
        let focal = SIMD2(Float(k.fx),Float(k.fy)), center = SIMD2(Float(k.cx),Float(k.cy))
        result.texture = image
        result.uv = Array(repeating: .zero, count: mesh.vertices.count)
        for i in mesh.vertices.indices {
            let p = mesh.vertices[i]-axes[3]
            let z = simd_dot(p,axes[2])
            result.colors[i].w = 0
            guard z > 0.08 else { continue }
            let xy = SIMD2(simd_dot(p,axes[0]),simd_dot(p,axes[1]))
            let u = s.photoLens.distorted(center + focal*xy/z)
            result.uv[i] = (u+0.5)/size
            guard u.x > 2, u.y > 2, u.x < size.x-3, u.y < size.y-3 else { continue }
            let j = Int(u.y+0.5)*k.width+Int(u.x+0.5)
            let facing = -simd_dot(normals[i],simd_normalize(p))
            let confidence = min(1,max(0,(facing-0.48)/0.32))
            let agreement = min(1,max(0,(0.014-abs(depth[j]-z))/0.009))
            result.colors[i].w = UInt8(255*confidence*agreement)
        }
        return result
    }

    static func paint(_ mesh: FusedMesh, scan: URL, progress: (String) -> Void) throws -> [RGBA] {
        let folder = scan.appendingPathComponent("model")
        let cache = folder.appendingPathComponent("photo-v1.bin")
        let key = mesh.vertices.withUnsafeBytes { Data(SHA256.hash(data: $0)) }
        let n = mesh.vertices.count
        if let data = try? Data(contentsOf: cache), data.count == key.count + n * 4, data.starts(with: key) {
            return data.dropFirst(key.count).withUnsafeBytes { Array($0.bindMemory(to: RGBA.self)) }
        }
        let s = try FusionSession(root: scan)
        guard s.frames.contains(where: { $0.colorFile != nil }) else {
            throw FusionError.message("This scan has no saved color photos.")
        }
        let all = try PhotoCamera.load(s, folder: folder, progress: progress)
            .filter { s.frames[$0.index].colorFile != nil }
        // Bound on-device work, but sample the full orbit including the final view.
        let count = min(all.count, max(32, min(128, 52_000_000 / max(1,n))))
        let views = (0..<count).map { all[$0 * (all.count-1) / max(1,count-1)] }
        let normals = mesh.shadingNormals()
        var sums = [SIMD4<Float>](repeating: .zero, count: n)
        var anchored = false
        for (i, camera) in views.enumerated() {
            try Task.checkCancellation()
            progress("Painting · \(i+1)/\(count)")
            autoreleasepool {
                guard let file = s.frames[camera.index].colorFile,
                      let rgb = decode(scan.appendingPathComponent(file), s.intrinsics),
                      let depth = try? s.readDepth(camera.index) else { return }
                let frontal = camera.columns[2].z > 0.97 && !anchored
                accumulate(mesh.vertices, normals, camera, s.intrinsics, s.photoLens, depth, rgb,
                           frontal ? max(8,Float(count)*1.6) : 1, &sums)
                anchored = anchored || frontal
            }
        }
        try Task.checkCancellation()
        guard sums.contains(where: { $0.w > 0 }) else {
            throw FusionError.message("No matching photos found. Check that the original scan files are available.")
        }
        progress("Filling gaps…")
        let result = try finish(&sums, mesh.faces)
        try Task.checkCancellation()
        #if !FACER_VIEWER
        var data = key
        result.withUnsafeBytes { data.append(contentsOf: $0) }
        try? data.write(to: cache, options: .atomic)
        #endif
        return result
    }

    private static func decode(_ url: URL, _ k: FusionIntrinsics) -> Photo? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(src, 0, nil),
              image.width >= 2, image.height >= 2,
              image.width*k.height == image.height*k.width else { return nil }
        let w = image.width, h = image.height
        var bytes = [RGBA](repeating: .zero, count: w*h)
        let ok = bytes.withUnsafeMutableBytes { p -> Bool in
            guard let ctx = CGContext(data: p.baseAddress, width: w, height: h,
                                      bitsPerComponent: 8, bytesPerRow: 4*w,
                                      space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)
            else { return false }
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        return ok ? Photo(pixels: bytes, width: w, height: h) : nil
    }

    static func accumulate(_ points: [SIMD3<Float>], _ normals: [SIMD3<Float>], _ camera: PhotoCamera,
                           _ k: FusionIntrinsics, _ lens: PhotoLens, _ depth: [Float], _ rgb: Photo,
                           _ gain: Float, _ sums: inout [SIMD4<Float>]) {
        let axes = camera.columns.map { SIMD3($0.x,$0.y,$0.z) }
        let w = k.width, h = k.height
        for i in points.indices {
            let p = points[i] - axes[3]
            let z = simd_dot(p, axes[2])
            let facing = -simd_dot(normals[i],p) / max(0.0001,simd_length(p))
            guard z > 0.08, facing > 0.13 else { continue }
            let u = Float(k.fx)*simd_dot(p,axes[0])/z + Float(k.cx)
            let v = Float(k.fy)*simd_dot(p,axes[1])/z + Float(k.cy)
            guard u >= 1, v >= 1, u < Float(w-2), v < Float(h-2) else { continue }
            let pixel = lens.distorted(SIMD2(u,v))
            guard pixel.x >= 0, pixel.y >= 0, pixel.x < Float(w-1), pixel.y < Float(h-1) else { continue }
            let j = Int(pixel.y+0.5)*w+Int(pixel.x+0.5)
            let delta = abs(depth[j]-z)
            guard delta < 0.012 + 0.012*(1-facing) else { continue }
            let edge = min(j%w,w-1-j%w,j/w,h-1-j/w)
            guard edge >= 3 else { continue }
            var margin = min(1,Float(edge)/18)
            for offset in [-3,3,-3*w,3*w] where abs(depth[j+offset]-z) > 0.035 { margin *= 0.15 }
            let front = min(1,max(0,(facing-0.45)/0.35))
            let a = facing*facing
            let err = delta/0.006
            let weight = margin * a*a * (1+(gain-1)*front*front) / (z*z*(1+err*err))
            let uv = (pixel+0.5)/SIMD2(Float(w),Float(h))
            var c = rgb.sample(uv)
            c.w = 1
            sums[i] += c*weight
        }
    }

    // Propagate only into unobserved vertices. Keep observed eyes and lips sharp.
    static func finish(_ sums: inout [SIMD4<Float>], _ faces: [SIMD3<UInt32>]) throws -> [RGBA] {
        for i in sums.indices where sums[i].w > 0 { sums[i] /= sums[i].w }
        var next = [SIMD4<Float>](repeating: .zero, count: sums.count)
        for _ in 0..<24 {
            try Task.checkCancellation()
            for f in faces {
                let a = Int(f.x), b = Int(f.y), c = Int(f.z)
                if sums[a].w == 0 { next[a] += sums[b]+sums[c] }
                if sums[b].w == 0 { next[b] += sums[a]+sums[c] }
                if sums[c].w == 0 { next[c] += sums[a]+sums[b] }
            }
            var changed = false
            for i in sums.indices where sums[i].w == 0 && next[i].w > 0 {
                sums[i] = next[i]/next[i].w
                changed = true
            }
            if !changed { break }
        }
        return sums.map { v in
            guard v.w > 0 else { return RGBA(98,94,91,255) }
            return RGBA(UInt8(clamping: Int(v.x.rounded())), UInt8(clamping: Int(v.y.rounded())),
                        UInt8(clamping: Int(v.z.rounded())),255)
        }
    }
}
