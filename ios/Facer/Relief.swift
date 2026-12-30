// The camera screen's picture: the live depth frame as a relief. Everything per pixel runs on the
// GPU. No UIKit here, so the same code can be run on the Mac against saved scans.
//
//   depth frame -> clean (fill pinholes, smooth within a surface and over time)
//               -> pins (one spring-loaded pin per grid point) or a full-screen look
//               -> while scanning: the model so far, as solid clay over the relief
//
// Display only. Nothing here touches what is saved or fused.

import CoreVideo
import Foundation
import Metal
import simd

/// How the live depth is drawn.
enum ReliefLook: Int, CaseIterable, Identifiable {
    case pins, layers, plaster, map
    var id: Int { rawValue }
    var name: String {
        switch self { case .pins: return "Pins"; case .layers: return "Layers"; case .plaster: return "Plaster"; case .map: return "Map" }
    }
    static let key = "reliefLook"
}

/// Everything a frame of the picture depends on, apart from the depth and the model.
struct ReliefScene {
    var size = SIMD2<Float>(393, 852)       // points
    var display = DepthDisplay(angle: 90, mirrored: true)
    var limit: Float = 0.8                  // depth limit setting, metres
    var time: Float = 0
    var dt: Float = 1 / 60
    var from = ReliefLook.pins, to = ReliefLook.pins
    var wave: Float = 1                     // 0...1, how far the change of look has swept
    var scanning: Float = 0                 // 0...1, camera view -> scan view
    var pulse: Float = -1                   // seconds since a scan started, < 0: none
    var pulseOrigin = SIMD2<Float>(0, 0)
    var touch = SIMD3<Float>(0, 0, 0)       // point, strength
    var contourMM: Float = 5
}

final class ReliefRenderer {
    static let pitch: Float = 6.3           // pin spacing, points
    static let rowHeight: Float = 6.3 * 0.866
    static let lift: Float = 46             // how far the nearest pins stand up the screen, points
    static let origin: Float = 0.35         // depth is stored relative to this (half floats are finer near 0)
    static let overscan: Float = 0.95
    static let near: Float = 0.22, far: Float = 0.62

    let device: MTLDevice
    let queue: MTLCommandQueue
    private let clean, soften, bake, spring: MTLComputePipelineState
    private let backdrop, pin, clay: MTLRenderPipelineState
    private var textures: CVMetalTextureCache?
    private let empty: MTLTexture

    // newest camera frame, from any thread
    private let lock = NSLock()
    private var incoming: Frame?
    private var incomingModel: (pixels: [UInt32], width: Int, height: Int)?
    private var clearModel = false
    private struct Frame { let texture: MTLTexture; let owner: AnyObject? }

    // render thread
    private var smooth: [MTLTexture] = []
    private var current = 0
    private var soft: [MTLTexture] = []      // smooth, with the noise that steps and lines would show removed
    private var softIsCurrent = false
    private(set) var hasDepth = false
    private var model: MTLTexture?
    private var modelPixels: [MTLBuffer] = []
    private var modelSlot = 0
    private var pinState: MTLBuffer?
    private var grid = SIMD2<Int32>(0, 0)
    private var resetPins = true
    private var palette: MTLTexture?
    private var mapBackground = SIMD4<Float>(0, 0, 0, 1)
    private var mapCycles = false
    private var uploads: [MTLTexture] = []
    private var uploadSlot = 0

    init(device: MTLDevice, pixelFormat: MTLPixelFormat = .bgra8Unorm) throws {
        self.device = device
        guard let q = device.makeCommandQueue() else { throw ReliefError.noQueue }
        queue = q
        let options = MTLCompileOptions()
        options.fastMathEnabled = false       // missing depth is NaN
        let library = try device.makeLibrary(source: ReliefRenderer.source, options: options)
        func compute(_ name: String) throws -> MTLComputePipelineState {
            guard let f = library.makeFunction(name: name) else { throw ReliefError.missing(name) }
            return try device.makeComputePipelineState(function: f)
        }
        func render(_ vertex: String, _ fragment: String, blend: Bool) throws -> MTLRenderPipelineState {
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = library.makeFunction(name: vertex)
            d.fragmentFunction = library.makeFunction(name: fragment)
            let c = d.colorAttachments[0]!
            c.pixelFormat = pixelFormat
            if blend {                        // premultiplied
                c.isBlendingEnabled = true
                c.sourceRGBBlendFactor = .one; c.sourceAlphaBlendFactor = .one
                c.destinationRGBBlendFactor = .oneMinusSourceAlpha; c.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            }
            return try device.makeRenderPipelineState(descriptor: d)
        }
        clean = try compute("relief_clean")
        soften = try compute("relief_soften")
        bake = try compute("relief_bake")
        spring = try compute("relief_spring")
        backdrop = try render("relief_screen", "relief_backdrop", blend: false)
        pin = try render("relief_pin_vertex", "relief_pin_fragment", blend: true)
        clay = try render("relief_screen", "relief_clay", blend: true)
        CVMetalTextureCacheCreate(nil, nil, device, nil, &textures)
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: 1, height: 1, mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]
        guard let e = device.makeTexture(descriptor: d) else { throw ReliefError.noQueue }
        var zero = SIMD4<UInt16>(repeating: 0)
        #if os(iOS) || arch(arm64)
        e.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &zero, bytesPerRow: 8)
        #endif
        empty = e
    }

    enum ReliefError: Error { case noQueue, missing(String) }

    // MARK: input (any thread)

    /// A camera frame, DepthFloat32 in sensor orientation. Not copied when the buffer can be shared.
    func push(_ buffer: CVPixelBuffer) {
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
        if let textures, CVPixelBufferGetIOSurface(buffer) != nil {
            var shared: CVMetalTexture?
            CVMetalTextureCacheCreateTextureFromImage(nil, textures, buffer, nil, .r32Float, w, h, 0, &shared)
            if let shared, let t = CVMetalTextureGetTexture(shared) {
                lock.withLock { incoming = Frame(texture: t, owner: shared) }
                return
            }
        }
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let p = CVPixelBufferGetBaseAddress(buffer) else { return }
        push(p, width: w, height: h, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer))
    }

    /// The same from memory (saved scans, tests).
    func push(_ bytes: UnsafeRawPointer, width: Int, height: Int, bytesPerRow: Int) {
        lock.lock(); defer { lock.unlock() }
        if uploads.first?.width != width || uploads.first?.height != height {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: width, height: height, mipmapped: false)
            d.usage = .shaderRead
            uploads = (0..<4).compactMap { _ in device.makeTexture(descriptor: d) }
        }
        guard uploads.count == 4 else { return }
        uploadSlot = (uploadSlot + 1) % 4
        uploads[uploadSlot].replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0, withBytes: bytes, bytesPerRow: bytesPerRow)
        incoming = Frame(texture: uploads[uploadSlot], owner: nil)
    }

    /// The model so far (FusionEngine.renderPreview); nil removes it.
    func push(model pixels: [UInt32]?, width: Int = 0, height: Int = 0) {
        lock.withLock {
            incomingModel = pixels.map { ($0, width, height) }
            clearModel = pixels == nil
        }
    }

    var hasNews: Bool { lock.withLock { incoming != nil || incomingModel != nil || clearModel } }

    /// Colours of the map look: 256 x (fill, line, every fifth line), far to near.
    func setPalette(_ p: DepthColormap.Palette) {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 256, height: 3, mipmapped: false)
        d.usage = .shaderRead
        guard let t = device.makeTexture(descriptor: d) else { return }
        func spread(_ c: [UInt32]) -> [UInt32] { (0..<256).map { c[$0 % 16] } }
        let rows = [p.base, p.cycle.map { spread($0.minor) } ?? p.minor ?? p.base, p.cycle.map { spread($0.major) } ?? p.major ?? p.base]
        for (y, row) in rows.enumerated() {
            t.replace(region: MTLRegionMake2D(0, y, 256, 1), mipmapLevel: 0, withBytes: row, bytesPerRow: 1024)
        }
        let b = p.background
        mapBackground = SIMD4(Float(b & 255), Float(b >> 8 & 255), Float(b >> 16 & 255), 255) / 255
        mapBackground.w = p.minor == nil ? 0 : 1      // contour lines or a plain colour scale
        mapCycles = p.cycle != nil
        palette = t
    }

    // MARK: drawing

    /// Matches `Uniforms` in the shader.
    struct Uniforms {
        var ux, uy: SIMD4<Float>
        var size: SIMD2<Float>, grid: SIMD2<Int32>
        var near, far, limit, time: Float
        var dt, wave, scanning, pulse: Float
        var pulseOrigin: SIMD2<Float>, from, to: Int32
        var touch: SIMD4<Float>
        var map: SIMD4<Float>
        var contour, lift, pitch, row: Float
        var fresh, reset, cycles, pad: Int32
    }

    /// Where a point of the screen (0...1, y down) falls in the sensor's buffer (0...1): the buffer
    /// turned clockwise by display.angle, then mirrored, then scaled to fill the screen.
    static func mapping(_ display: DepthDisplay, buffer: SIMD2<Float>, screen: SIMD2<Float>) -> (SIMD4<Float>, SIMD4<Float>) {
        let angle = ((display.angle % 360) + 360) % 360
        let turned = angle == 90 || angle == 270
        let image = turned ? buffer.y / buffer.x : buffer.x / buffer.y
        let view = screen.x / screen.y
        // a little closer than filling: the sensor has no depth along its edges
        let fx = min(1, view / image) * overscan * (display.mirrored ? -1 : 1), fy = min(1, image / view) * overscan
        // upright image coordinates U = X·s + c
        let U = SIMD4<Float>(fx, 0, 0.5 - fx / 2, 0), V = SIMD4<Float>(0, fy, 0.5 - fy / 2, 0), one = SIMD4<Float>(0, 0, 1, 0)
        switch angle {
        case 90: return (V, one - U)
        case 180: return (one - U, one - V)
        case 270: return (one - V, U)
        default: return (U, V)
        }
    }

    /// Encode one picture. Returns false if there is nothing to show yet.
    @discardableResult
    func encode(_ cb: MTLCommandBuffer, into pass: MTLRenderPassDescriptor, scene s: ReliefScene) -> Bool {
        let (frame, news, clear) = lock.withLock { () -> (Frame?, (pixels: [UInt32], width: Int, height: Int)?, Bool) in
            defer { incoming = nil; incomingModel = nil; clearModel = false }
            return (incoming, incomingModel, clearModel)
        }
        if clear { model = nil }
        if let frame, smooth.first?.width != frame.texture.width || smooth.first?.height != frame.texture.height {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg16Float, width: frame.texture.width,
                                                             height: frame.texture.height, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            smooth = (0..<2).compactMap { _ in device.makeTexture(descriptor: d) }
            soft = (0..<2).compactMap { _ in device.makeTexture(descriptor: d) }
            softIsCurrent = false
            hasDepth = false
        }
        guard smooth.count == 2, soft.count == 2, frame != nil || hasDepth else { return false }

        let cols = Int32(s.size.x / Self.pitch) + 3
        let rows = Int32((s.size.y + Self.lift) / Self.rowHeight) + 3
        if grid != SIMD2(cols, rows) || pinState == nil {
            grid = SIMD2(cols, rows)
            pinState = device.makeBuffer(length: Int(cols * rows) * 16, options: .storageModePrivate)
            resetPins = true
        }
        let (ux, uy) = Self.mapping(s.display, buffer: SIMD2(Float(smooth[0].width), Float(smooth[0].height)), screen: s.size)
        let far = min(Self.far, max(s.limit, Self.near + 0.05))
        var u = Uniforms(ux: ux, uy: uy, size: s.size, grid: grid, near: Self.near, far: far, limit: max(s.limit, far + 0.001), time: s.time,
                         dt: s.dt, wave: s.wave, scanning: s.scanning, pulse: s.pulse,
                         pulseOrigin: s.pulseOrigin, from: Int32(s.from.rawValue), to: Int32(s.to.rawValue),
                         touch: SIMD4(s.touch, 0), map: mapBackground, contour: max(s.contourMM, 0.5),
                         lift: Self.lift * (1 - s.scanning), pitch: Self.pitch, row: Self.rowHeight,
                         fresh: hasDepth ? 0 : 1, reset: resetPins ? 1 : 0, cycles: mapCycles ? 1 : 0, pad: 0)
        let usesPins = s.from == .pins && s.wave < 1 || s.to == .pins
        let wantsSoft = s.to != .pins || s.wave < 1 && s.from != .pins

        if let enc = cb.makeComputeCommandEncoder() {
            func run(_ p: MTLComputePipelineState, _ w: Int, _ h: Int) {
                let tw = p.threadExecutionWidth
                enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: tw, height: min(8, p.maxTotalThreadsPerThreadgroup / tw), depth: 1))
            }
            enc.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
            if let frame {
                enc.setComputePipelineState(clean)
                enc.setTexture(frame.texture, index: 0)
                enc.setTexture(smooth[current], index: 1)
                current = 1 - current
                enc.setTexture(smooth[current], index: 2)
                run(clean, frame.texture.width, frame.texture.height)
                hasDepth = true
                softIsCurrent = false
                cb.addCompletedHandler { _ in _ = frame.owner }     // the camera's buffer, until the GPU is done
            }
            if wantsSoft, !softIsCurrent {
                enc.setComputePipelineState(soften)
                for (i, spread) in [Int32(2), 4].enumerated() {
                    var spread = spread
                    enc.setTexture(i == 0 ? smooth[current] : soft[1], index: 0)
                    enc.setTexture(i == 0 ? soft[1] : soft[0], index: 1)
                    enc.setBytes(&spread, length: 4, index: 0)
                    run(soften, smooth[0].width, smooth[0].height)
                }
                enc.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
                softIsCurrent = true
            }
            if let news, let (buffer, texture) = modelTarget(news.width, news.height) {
                news.pixels.withUnsafeBytes { buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: min($0.count, buffer.length)) }
                enc.setComputePipelineState(bake)
                enc.setBuffer(buffer, offset: 0, index: 1)
                enc.setTexture(texture, index: 0)
                run(bake, news.width, news.height)
                model = texture
            }
            if usesPins, let pinState {
                enc.setComputePipelineState(spring)
                enc.setBuffer(pinState, offset: 0, index: 1)
                enc.setTexture(smooth[current], index: 0)
                run(spring, Int(cols), Int(rows))
                resetPins = false
            } else {
                resetPins = true
            }
            enc.endEncoding()
        }

        guard let enc = cb.makeRenderCommandEncoder(descriptor: pass) else { return false }
        enc.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
        enc.setFragmentBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
        enc.setFragmentTexture(wantsSoft ? soft[0] : smooth[current], index: 0)
        enc.setFragmentTexture(palette ?? empty, index: 1)
        enc.setRenderPipelineState(backdrop)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        if usesPins, let pinState {
            enc.setRenderPipelineState(pin)
            enc.setVertexBuffer(pinState, offset: 0, index: 1)
            // far rows first: a raised pin covers the ones behind it
            enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: Int(cols * rows))
        }
        if let model, s.scanning > 0 {
            enc.setRenderPipelineState(clay)
            enc.setFragmentTexture(model, index: 0)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        }
        enc.endEncoding()
        return true
    }

    private var modelTextures: [MTLTexture] = []
    private func modelTarget(_ w: Int, _ h: Int) -> (MTLBuffer, MTLTexture)? {
        guard w > 0, h > 0 else { return nil }
        if modelTextures.first?.width != w || modelTextures.first?.height != h {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: w, height: h, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            modelTextures = (0..<4).compactMap { _ in device.makeTexture(descriptor: d) }
            modelPixels = (0..<4).compactMap { _ in device.makeBuffer(length: w * h * 4, options: .storageModeShared) }
        }
        guard modelTextures.count == 4, modelPixels.count == 4 else { return nil }
        modelSlot = (modelSlot + 1) % 4
        return (modelPixels[modelSlot], modelTextures[modelSlot])
    }
}
