// False-colour rendering of a depth map for the live "depth view": near = red/yellow,
// far = blue, no data = black. Display only; nothing here touches what gets saved.

import CoreGraphics
import CoreVideo
import Foundation

enum DepthColormap {
    /// Depth range mapped onto the colour scale, metres.
    static var near: Float = 0.20
    static var far: Float = 0.70

    /// 256-entry "turbo" colour map (Mikhailov 2019, polynomial approximation), RGBA.
    static let lut: [UInt32] = (0..<256).map { i in
        let x = Double(i) / 255
        func poly(_ c: [Double]) -> Double {
            c.reversed().reduce(0) { $0 * x + $1 }
        }
        let r = poly([0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943])
        let g = poly([0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604])
        let b = poly([0.10667330, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973])
        func byte(_ v: Double) -> UInt32 { UInt32(max(0, min(255, (v * 255).rounded()))) }
        return byte(r) | byte(g) << 8 | byte(b) << 16 | 255 << 24   // RGBA in memory, little-endian
    }

    /// Renders `buf` (DepthFloat32) rotated clockwise by `display.angle` and then mirrored
    /// horizontally if `display.mirrored`, i.e. the same way the camera preview is drawn.
    static func image(_ buf: CVPixelBuffer, display: DepthDisplay) -> CGImage? {
        CVPixelBufferLockBaseAddress(buf, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buf, .readOnly) }
        let w = CVPixelBufferGetWidth(buf), h = CVPixelBufferGetHeight(buf)
        let stride = CVPixelBufferGetBytesPerRow(buf) / MemoryLayout<Float32>.size
        guard let base = CVPixelBufferGetBaseAddress(buf)?.assumingMemoryBound(to: Float32.self) else { return nil }
        let angle = ((display.angle % 360) + 360) % 360
        let swap = angle == 90 || angle == 270
        let W = swap ? h : w, H = swap ? w : h
        var out = [UInt32](repeating: 0xFF00_0000, count: W * H)
        let scale = 255 / (far - near)
        let lut = self.lut
        for y in 0..<h {
            let row = base + y * stride
            for x in 0..<w {
                let d = row[x]
                guard d.isFinite, d > 0 else { continue }
                var X: Int, Y: Int
                switch angle {
                case 90: X = h - 1 - y; Y = x
                case 180: X = w - 1 - x; Y = h - 1 - y
                case 270: X = y; Y = w - 1 - x
                default: X = x; Y = y
                }
                if display.mirrored { X = W - 1 - X }
                let k = Int(max(0, min(255, (far - d) * scale)))   // near -> 255 (red), far -> 0 (blue)
                out[Y * W + X] = lut[k]
            }
        }
        let data = out.withUnsafeBytes { Data($0) }
        guard let provider = CGDataProvider(data: data as CFData) else { return nil }
        return CGImage(width: W, height: H, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: W * 4,
                       space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}
