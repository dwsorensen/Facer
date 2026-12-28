import SceneKit
import Vision

/// An orthographic front view of part of the face in the rig's frame: pixels map linearly to
/// face millimetres, for finding features in the photo at sub-millimetre resolution.
struct Closeup {
    let image: CGImage
    let center: SIMD2<Float>
    let half: Float
    let size: Int
    private let pixels: [UInt8]

    /// `origin`, `axes` and `scale` define the face frame, as in FaceRig.
    init?(_ scene: ModelScene, origin: SIMD3<Float>, axes: simd_float3x3, scale: Float,
          center: SIMD2<Float>, half: Float, size: Int = 1024) {
        let cam = scene.cameraNode
        cam.simdPosition = origin + axes * SIMD3(center.x, center.y, 400) * scale
        cam.simdOrientation = simd_quatf(axes)
        cam.camera?.usesOrthographicProjection = true
        cam.camera?.orthographicScale = Double(half * scale)
        guard let img = scene.snapshot(width: size, height: size) else { return nil }
        var px = [UInt8](repeating: 0, count: size * size * 4)
        let ok = px.withUnsafeMutableBytes { p -> Bool in
            guard let c = CGContext(data: p.baseAddress, width: size, height: size, bitsPerComponent: 8,
                                    bytesPerRow: size * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
            c.draw(img, in: CGRect(x: 0, y: 0, width: size, height: size))
            return true
        }
        guard ok else { return nil }
        image = img
        pixels = px
        self.center = center
        self.half = half
        self.size = size
    }

    /// Face millimetres to pixel coordinates (y down).
    func pixel(_ p: SIMD2<Float>) -> SIMD2<Float> {
        let q = (p - center) / half * 0.5
        return SIMD2(q.x + 0.5, 0.5 - q.y) * Float(size)
    }

    /// sRGB, 0...1.
    func color(_ p: SIMD2<Float>) -> SIMD3<Float> {
        let q = pixel(p) - 0.5
        let x = min(max(q.x, 0), Float(size) - 1.001), y = min(max(q.y, 0), Float(size) - 1.001)
        let i = Int(x), j = Int(y), fx = x - Float(i), fy = y - Float(j)
        func at(_ i: Int, _ j: Int) -> SIMD3<Float> {
            let k = (j * size + i) * 4
            return SIMD3(Float(pixels[k]), Float(pixels[k + 1]), Float(pixels[k + 2])) / 255
        }
        return (at(i, j) * (1 - fx) + at(i + 1, j) * fx) * (1 - fy) + (at(i, j + 1) * (1 - fx) + at(i + 1, j + 1) * fx) * fy
    }
    func luma(_ p: SIMD2<Float>) -> Float { simd_dot(color(p), SIMD3(0.3, 0.59, 0.11)) }

    /// Landmarks found in this view, in face millimetres.
    func landmarks() -> [String: [SIMD2<Float>]] {
        let found = (try? Self.detect(image, .constellation76Points)) ?? [:]
        return found.mapValues { $0.map { ($0 - 0.5) * 2 * half + center } }
    }

    /// The features of the largest face in a picture, in fractions of its size from the lower left.
    /// Empty when there is no face.
    static func detect(_ image: CGImage, _ constellation: VNRequestFaceLandmarksConstellation) throws -> [String: [SIMD2<Float>]] {
        let r = VNDetectFaceLandmarksRequest()
        r.constellation = constellation
        try VNImageRequestHandler(cgImage: image).perform([r])
        guard let f = r.results?.max(by: { $0.boundingBox.width < $1.boundingBox.width })?.landmarks else { return [:] }
        func pts(_ g: VNFaceLandmarkRegion2D?) -> [SIMD2<Float>] {
            g?.pointsInImage(imageSize: CGSize(width: 1, height: 1)).map { SIMD2(Float($0.x), Float($0.y)) } ?? []
        }
        return ["leftEye": pts(f.leftEye), "rightEye": pts(f.rightEye), "outer": pts(f.outerLips), "inner": pts(f.innerLips),
                "leftPupil": pts(f.leftPupil), "rightPupil": pts(f.rightPupil),
                "leftBrow": pts(f.leftEyebrow), "rightBrow": pts(f.rightEyebrow)]
    }
}
