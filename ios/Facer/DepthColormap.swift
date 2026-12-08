// False-colour rendering of a depth map for the live depth view. Near is always the "hot" end of
// the scale, no data is black. Display only; nothing here touches what gets saved.

import CoreGraphics
import CoreVideo
import Foundation
import SwiftUI

enum DepthStyle: String, CaseIterable, Identifiable {
    case turbo, viridis, magma, grey, contours
    var id: String { rawValue }

    var name: String {
        switch self {
        case .turbo: return "Turbo"
        case .viridis: return "Viridis"
        case .magma: return "Magma"
        case .grey: return "Greyscale"
        case .contours: return "Contours"
        }
    }

    var lut: [UInt32] {
        switch self {
        case .turbo: return DepthColormap.turbo
        case .viridis: return DepthColormap.viridis
        case .magma: return DepthColormap.magma
        case .grey: return DepthColormap.grey
        case .contours: return DepthColormap.contourBase
        }
    }

    /// Colour stops for a legend bar, far (left) to near (right).
    var stops: [Color] {
        let l = lut
        return stride(from: 0, through: 255, by: 17).map { i in
            let c = l[i]
            return Color(red: Double(c & 255) / 255, green: Double((c >> 8) & 255) / 255, blue: Double((c >> 16) & 255) / 255)
        }
    }
}

enum DepthColormap {
    /// Depth range mapped onto the colour scale, metres.
    static var near: Float = 0.20
    static var far: Float = 0.70
    /// Contours mode: a line every `contourStep`, every 5th one brighter.
    static let contourStep: Float = 0.005

    private static func make(_ f: (Double) -> (Double, Double, Double)) -> [UInt32] {
        (0..<256).map { i in
            let (r, g, b) = f(Double(i) / 255)
            func byte(_ v: Double) -> UInt32 { UInt32(max(0, min(255, (v * 255).rounded()))) }
            return byte(r) | byte(g) << 8 | byte(b) << 16 | 255 << 24   // RGBA in memory, little-endian
        }
    }

    private static func poly(_ x: Double, _ c: [Double]) -> Double { c.reversed().reduce(0) { $0 * x + $1 } }

    /// "Turbo" (Mikhailov 2019), polynomial approximation.
    static let turbo = make { x in
        (poly(x, [0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943]),
         poly(x, [0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604]),
         poly(x, [0.10667330, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973]))
    }

    /// matplotlib's viridis and magma, 6th-order polynomial fits.
    static let viridis = make { x in
        (poly(x, [0.2777273272234177, 0.1050930431085774, -0.3308618287255563, -4.634230498983486, 6.228269936347081, 4.776384997670288, -5.435455855934631]),
         poly(x, [0.005407344544966578, 1.404613529898575, 0.214847559468213, -5.799100973351585, 14.17993336680509, -13.74514537774601, 4.645852612178535]),
         poly(x, [0.3340998053353061, 1.384590162594685, 0.09509516302823659, -19.33244095627987, 56.69055260068105, -65.35303263337234, 26.3124352495832]))
    }

    static let magma = make { x in
        (poly(x, [-0.002136485053939582, 0.2516605407371642, 8.353717279216625, -27.66873308576866, 52.17613981234068, -50.76852536473588, 18.65570506591883]),
         poly(x, [-0.000749655052795221, 0.6775232436837668, -3.577719514958484, 14.26473078096533, -27.94360607168351, 29.04658282127291, -11.48977351997711]),
         poly(x, [-0.005386127855323933, 2.494026599312351, 0.3144679030132573, -13.64921318813922, 12.94416944238394, 4.23415299384598, -5.601961508734096]))
    }

    static let grey = make { x in let v = 0.08 + 0.92 * x; return (v, v, v) }

    /// Dim blue-grey under the contour lines, brighter when near.
    static let contourBase = make { x in (0.05 + 0.20 * x, 0.08 + 0.25 * x, 0.14 + 0.30 * x) }
    private static let lineMinor: UInt32 = 0xFF_C8_B4_3C     // RGBA bytes 3C B4 C8 FF: teal
    private static let lineMajor: UInt32 = 0xFF_A0_F0_FF     // RGBA bytes FF F0 A0 FF: pale yellow

    /// Renders `buf` (DepthFloat32) rotated clockwise by `display.angle` and then mirrored
    /// horizontally if `display.mirrored`, i.e. the same way the camera preview is drawn.
    static func image(_ buf: CVPixelBuffer, display: DepthDisplay, style: DepthStyle = .turbo) -> CGImage? {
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
        let lut = style.lut
        let contours = style == .contours
        let inv = 1 / contourStep
        @inline(__always) func level(_ d: Float) -> Int { d.isFinite && d > 0 ? Int(d * inv) : Int.min }
        for y in 0..<h {
            let row = base + y * stride
            let below = y + 1 < h ? row + stride : nil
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
                let k = Int(max(0, min(255, (far - d) * scale)))   // near -> 255 (hot end), far -> 0
                var c = lut[k]
                if contours {
                    // a line where this pixel and its right or lower neighbour are on different levels
                    // (skipped across silhouettes, where the jump is more than a few levels)
                    let l = level(d)
                    let lr = x + 1 < w ? level(row[x + 1]) : l
                    let lb = below.map { level($0[x]) } ?? l
                    for n in [lr, lb] where n != Int.min && n != l && abs(n - l) <= 3 {
                        c = max(n, l) % 5 == 0 ? lineMajor : lineMinor
                    }
                }
                out[Y * W + X] = c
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
