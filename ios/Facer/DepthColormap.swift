// False-colour rendering of a depth map for the live depth view. Near is always the "hot" end of
// the scale, no data is black. Display only; nothing here touches what gets saved.

import CoreGraphics
import CoreVideo
import Foundation
import SwiftUI

enum DepthStyle: String, CaseIterable, Identifiable {
    // plain colour scales
    case turbo, viridis, magma, grey
    // contour themes ("contours" is the original teal-and-yellow one, kept for saved settings)
    case tide, iris, dune
    case contours, topo, heat, arctic, ember, miami, paper
    var id: String { rawValue }

    static let colourScales: [DepthStyle] = [.turbo, .viridis, .magma, .grey]
    static let contourThemes: [DepthStyle] = [.tide, .iris, .dune, .contours, .topo, .heat, .arctic, .ember, .miami, .paper]

    var isContour: Bool { !DepthStyle.colourScales.contains(self) }

    var name: String {
        switch self {
        case .tide: return "Tide"
        case .iris: return "Iris"
        case .dune: return "Dune"
        case .turbo: return "Turbo"
        case .viridis: return "Viridis"
        case .magma: return "Magma"
        case .grey: return "Mono"
        case .contours: return "Night"
        case .topo: return "Topo"
        case .heat: return "Heat"
        case .arctic: return "Arctic"
        case .ember: return "Ember"
        case .miami: return "Miami"
        case .paper: return "Paper"
        }
    }

    var palette: DepthColormap.Palette { DepthColormap.palette(self) }
}

/// Contours mode: line spacing and how much the depth is smoothed before drawing them.
struct ContourSettings: Equatable {
    var stepMM: Double = 5          // a line every stepMM, every 5th one brighter
    var smoothPx: Int = 2           // radius of the edge-preserving blur, depth pixels (0 = off)

    static let stepKey = "contourStepMM", smoothKey = "contourSmoothPx"
    static func load() -> ContourSettings {
        let d = UserDefaults.standard
        var c = ContourSettings()
        if d.object(forKey: stepKey) != nil { c.stepMM = d.double(forKey: stepKey) }
        if d.object(forKey: smoothKey) != nil { c.smoothPx = d.integer(forKey: smoothKey) }
        return c
    }
}

enum DepthColormap {
    /// Nearest depth on the colour scale, metres. The far end is the "exclude beyond" distance.
    static let near: Float = 0.20
    /// Neighbours further than this in depth are not averaged together and get no contour line
    /// between them (silhouettes).
    static let edgeJump: Float = 0.015

    /// Colours by depth index (0 = far, 255 = near), RGBA bytes in memory.
    struct Palette {
        var base: [UInt32]
        var minor: [UInt32]?          // contour line colours; nil = plain colour scale
        var major: [UInt32]?
        var background: UInt32 = 0xFF00_0000   // no data, or beyond the exclusion distance
        /// If set, line colours cycle with the contour level instead of following depth
        /// (minor, major), so a gradient shows across one face.
        var cycle: (minor: [UInt32], major: [UInt32])?
    }

    typealias RGB = (Double, Double, Double)
    private static func mix(_ a: RGB, _ b: RGB, _ t: Double) -> RGB {
        (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t, a.2 + (b.2 - a.2) * t)
    }
    private static func rgb(_ hex: Int) -> RGB {
        (Double((hex >> 16) & 255) / 255, Double((hex >> 8) & 255) / 255, Double(hex & 255) / 255)
    }
    private static func pack(_ c: RGB) -> UInt32 {
        func byte(_ v: Double) -> UInt32 { UInt32(max(0, min(255, (v * 255).rounded()))) }
        return byte(c.0) | byte(c.1) << 8 | byte(c.2) << 16 | 255 << 24
    }
    /// Piecewise-linear ramp through evenly spaced stops.
    private static func ramp(_ stops: [RGB], _ x: Double) -> RGB {
        let t = max(0, min(1, x)) * Double(stops.count - 1)
        let i = min(Int(t), stops.count - 2)
        return mix(stops[i], stops[i + 1], t - Double(i))
    }
    /// MATLAB's "hot": black, red, yellow, white.
    private static func hot(_ x: Double) -> RGB {
        (max(0, min(1, 3 * x)), max(0, min(1, 3 * x - 1)), max(0, min(1, 3 * x - 2)))
    }

    private static func theme(base: (Double) -> RGB, minor: (Double) -> RGB, major: (Double) -> RGB,
                              background: RGB = (0, 0, 0)) -> Palette {
        Palette(base: make(base), minor: make(minor), major: make(major), background: pack(background))
    }

    private static let palettes: [DepthStyle: Palette] = {
        var p: [DepthStyle: Palette] = [
            .turbo: Palette(base: turbo), .viridis: Palette(base: viridis),
            .magma: Palette(base: magma), .grey: Palette(base: grey),
        ]
        // Muted relief with a bright index line every fifth interval.
        let tide = [0x081419, 0x103039, 0x155653, 0x388475].map(rgb)
        p[.tide] = theme(base: { ramp(tide, $0) },
                         minor: { mix(rgb(0x26717A), rgb(0x84E5C4), $0) },
                         major: { mix(rgb(0x74DBD9), rgb(0xE0FFDF), $0) }, background: rgb(0x060E10))
        let iris = [0x10102A, 0x292451, 0x54417C, 0x946EA4].map(rgb)
        p[.iris] = theme(base: { ramp(iris, $0) },
                         minor: { mix(rgb(0x6466AD), rgb(0xDEADF4), $0) },
                         major: { mix(rgb(0x89CAFF), rgb(0xFFF2EE), $0) }, background: rgb(0x090919))
        let dune = [0x754542, 0xBB7656, 0xE9B880, 0xFFE9BD].map(rgb)
        p[.dune] = theme(base: { ramp(dune, $0) },
                         minor: { mix(ramp(dune, $0), rgb(0x672E22), 0.48) },
                         major: { _ in rgb(0x49222C) }, background: rgb(0x24171A))
        // Night: dim blue-grey, teal lines, pale yellow every fifth
        p[.contours] = theme(base: { x in (0.05 + 0.20 * x, 0.08 + 0.25 * x, 0.14 + 0.30 * x) },
                             minor: { _ in rgb(0x3CB4C8) }, major: { _ in rgb(0xFFF0A0) })
        // Topo: hypsometric tints (near = high ground), brown contour lines like a survey map
        let land = [rgb(0x4F7A55), rgb(0x8FAE6A), rgb(0xD9CF92), rgb(0xC49A6C), rgb(0x9C7458), rgb(0xF2EEE8)]
        p[.topo] = theme(base: { ramp(land, $0) },
                         minor: { x in mix(ramp(land, x), rgb(0x6B4426), 0.55) },
                         major: { x in mix(ramp(land, x), rgb(0x3E2412), 0.85) })
        // Heat: MATLAB "hot" -- dim body, lines a step hotter, white-hot index lines
        p[.heat] = theme(base: { x in let c = hot(0.15 + 0.6 * x); return (c.0 * 0.55, c.1 * 0.55, c.2 * 0.55) },
                         minor: { x in hot(0.45 + 0.45 * x) }, major: { _ in (1, 1, 0.9) })
        // Arctic (cool): deep navy to steel blue, ice-blue lines, white index lines
        p[.arctic] = theme(base: { x in mix(rgb(0x050B1C), rgb(0x1D4A6E), x) },
                           minor: { x in mix(rgb(0x5FB8E8), rgb(0x9EE6FF), x) }, major: { _ in rgb(0xF2FAFF) })
        // Ember (warm): charcoal to oxblood, orange lines, gold index lines
        p[.ember] = theme(base: { x in mix(rgb(0x140806), rgb(0x5A1A0C), x) },
                          minor: { x in mix(rgb(0xE0541C), rgb(0xFF9A3C), x) }, major: { _ in rgb(0xFFD98A) })
        // Miami: indigo night, lines running hot pink (far) to cyan (near)
        let pink = rgb(0xFF2D95), cyan = rgb(0x00E5FF)
        p[.miami] = theme(base: { x in mix(rgb(0x120622), rgb(0x2A0E4A), x) },
                          minor: { x in mix(pink, cyan, x) },
                          major: { x in mix(mix(pink, cyan, x), (1, 1, 1), 0.45) })
        // ... and every 16 lines the colour runs pink -> cyan -> pink
        let wave = (0..<16).map { i -> RGB in mix(pink, cyan, 1 - abs(Double(i) / 8 - 1)) }
        p[.miami]!.cycle = (wave.map(pack), wave.map { pack(mix($0, (1, 1, 1), 0.45)) })
        // Paper: graphite on warm paper
        p[.paper] = theme(base: { x in mix(rgb(0xE4DED2), rgb(0xFAF7F0), x) },
                          minor: { x in mix(mix(rgb(0xE4DED2), rgb(0xFAF7F0), x), rgb(0x55565C), 0.55) },
                          major: { _ in rgb(0x1E1F24) }, background: rgb(0xFAF7F0))
        return p
    }()

    static func palette(_ s: DepthStyle) -> Palette { palettes[s]! }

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

    /// Renders `buf` (DepthFloat32) rotated clockwise by `display.angle` and then mirrored
    /// horizontally if `display.mirrored`, i.e. the same way the camera preview is drawn.
    /// Depth beyond `maxDepth` is treated as background.
    static func image(_ buf: CVPixelBuffer, display: DepthDisplay, style: DepthStyle = .turbo,
                      contour: ContourSettings = ContourSettings(), maxDepth: Float = 0.8) -> CGImage? {
        CVPixelBufferLockBaseAddress(buf, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buf, .readOnly) }
        let w = CVPixelBufferGetWidth(buf), h = CVPixelBufferGetHeight(buf)
        let stride = CVPixelBufferGetBytesPerRow(buf) / MemoryLayout<Float32>.size
        guard let raw = CVPixelBufferGetBaseAddress(buf)?.assumingMemoryBound(to: Float32.self) else { return nil }
        return render(raw, w: w, h: h, stride: stride, display: display, style: style, contour: contour, maxDepth: maxDepth)
    }

    /// The same rendering for a depth array (swatch previews, tests).
    static func image(_ depth: [Float], w: Int, h: Int, display: DepthDisplay = DepthDisplay(angle: 0, mirrored: false),
                      style: DepthStyle, contour: ContourSettings = ContourSettings(), maxDepth: Float = 0.8) -> CGImage? {
        depth.withUnsafeBufferPointer {
            render($0.baseAddress!, w: w, h: h, stride: w, display: display, style: style, contour: contour, maxDepth: maxDepth)
        }
    }

    static func render(_ raw: UnsafePointer<Float>, w: Int, h: Int, stride: Int, display: DepthDisplay,
                       style: DepthStyle, contour: ContourSettings, maxDepth: Float) -> CGImage? {
        let pal = style.palette
        let far = max(maxDepth, near + 0.1)
        @inline(__always) func valid(_ d: Float) -> Bool { d.isFinite && d > 0 && d <= maxDepth }
        // contours: copy the depth (dense rows) and smooth it, so the lines are not just noise
        var work: [Float] = []
        let contours = pal.minor != nil
        if contours {
            work = [Float](repeating: 0, count: w * h)
            for y in 0..<h { for x in 0..<w { let d = raw[y * stride + x]; work[y * w + x] = valid(d) ? d : 0 } }
            if contour.smoothPx > 0 { smooth(&work, w: w, h: h, radius: min(contour.smoothPx, 12)) }
        }
        let angle = ((display.angle % 360) + 360) % 360
        let swap = angle == 90 || angle == 270
        let W = swap ? h : w, H = swap ? w : h
        var out = [UInt32](repeating: pal.background, count: W * H)
        let scale = 255 / (far - near)
        let base = pal.base, minor = pal.minor ?? base, major = pal.major ?? base
        let cycle = pal.cycle
        let inv = Float(1000 / max(contour.stepMM, 0.2))
        @inline(__always) func level(_ d: Float) -> Int { Int(d * inv) }
        for y in 0..<h {
            let row = raw + y * stride
            for x in 0..<w {
                let d = row[x]
                guard valid(d) else { continue }
                var X: Int, Y: Int
                switch angle {
                case 90: X = h - 1 - y; Y = x
                case 180: X = w - 1 - x; Y = h - 1 - y
                case 270: X = y; Y = w - 1 - x
                default: X = x; Y = y
                }
                if display.mirrored { X = W - 1 - X }
                let k = Int(max(0, min(255, (far - d) * scale)))   // near -> 255 (hot end), far -> 0
                var c = base[k]
                if contours {
                    // a line where this pixel and its right or lower neighbour are on different
                    // levels (not across silhouettes)
                    let ds = work[y * w + x]
                    if ds > 0 {
                        let l = level(ds)
                        @inline(__always) func check(_ dn: Float) {
                            guard dn > 0, abs(dn - ds) < edgeJump else { return }
                            let n = level(dn)
                            guard n != l else { return }
                            let m = max(n, l)
                            if let cyc = cycle {
                                let i = ((m % 16) + 16) % 16
                                c = m % 5 == 0 ? cyc.major[i] : cyc.minor[i]
                            } else {
                                c = m % 5 == 0 ? major[k] : minor[k]
                            }
                        }
                        if x + 1 < w { check(work[y * w + x + 1]) }
                        if y + 1 < h { check(work[(y + 1) * w + x]) }
                    }
                }
                out[Y * W + X] = c
            }
        }
        let data = out.withUnsafeBytes { Data($0) }
        return makeImage(data, W, H)
    }

    /// RGBA pixels in the raw buffer's orientation, drawn like the camera preview (live model view).
    static func oriented(_ px: [UInt32], w: Int, h: Int, display: DepthDisplay) -> CGImage? {
        let angle = ((display.angle % 360) + 360) % 360
        let swap = angle == 90 || angle == 270
        let W = swap ? h : w, H = swap ? w : h
        var out = [UInt32](repeating: 0xFF00_0000, count: W * H)
        for y in 0..<h {
            for x in 0..<w {
                var X: Int, Y: Int
                switch angle {
                case 90: X = h - 1 - y; Y = x
                case 180: X = w - 1 - x; Y = h - 1 - y
                case 270: X = y; Y = w - 1 - x
                default: X = x; Y = y
                }
                if display.mirrored { X = W - 1 - X }
                out[Y * W + X] = px[y * w + x]
            }
        }
        return makeImage(out.withUnsafeBytes { Data($0) }, W, H)
    }

    /// A small synthetic "face" (a dome with a nose) for the settings swatches, metres.
    static func sampleDepth(w: Int, h: Int) -> [Float] {
        var d = [Float](repeating: 0, count: w * h)
        let cx = Float(w) / 2, cy = Float(h) / 2
        let r = Float(min(w, h)) * 0.62
        for y in 0..<h {
            for x in 0..<w {
                let u = (Float(x) - cx) / r, v = (Float(y) - cy) / (r * 1.15)
                let q = u * u + v * v
                guard q < 1 else { continue }
                let nose = 0.012 * exp(-(u * u + v * v) * 18)
                d[y * w + x] = 0.42 - 0.07 * (1 - q).squareRoot() - nose
            }
        }
        return d
    }

    /// Edge-preserving box blur (rows, then columns): averages valid neighbours within
    /// `edgeJump` of the centre pixel, so the face is smoothed but not blended into the background.
    static func smooth(_ d: inout [Float], w: Int, h: Int, radius r: Int) {
        var tmp = d
        for pass in 0..<2 {
            let src = pass == 0 ? d : tmp
            var dst = src
            src.withUnsafeBufferPointer { s in
                for y in 0..<h {
                    for x in 0..<w {
                        let c = s[y * w + x]
                        guard c > 0 else { continue }
                        var sum: Float = 0, n: Float = 0
                        for t in -r...r {
                            let (xx, yy) = pass == 0 ? (x + t, y) : (x, y + t)
                            guard xx >= 0, xx < w, yy >= 0, yy < h else { continue }
                            let v = s[yy * w + xx]
                            if v > 0 && abs(v - c) < edgeJump { sum += v; n += 1 }
                        }
                        dst[y * w + x] = sum / n
                    }
                }
            }
            if pass == 0 { tmp = dst } else { d = dst }
        }
    }

    private static func makeImage(_ data: Data, _ W: Int, _ H: Int) -> CGImage? {
        guard let provider = CGDataProvider(data: data as CFData) else { return nil }
        return CGImage(width: W, height: H, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: W * 4,
                       space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}
