// The live picture on screen. Camera frames arrive on the capture queue and go straight to the
// GPU; SwiftUI only sets what kind of picture to draw. Runs at the display's 60 Hz with Pins
// (30 Hz while scanning, when the GPU is needed for the fusion), and otherwise only when a new
// frame arrives. When the camera stops, so does this.

import MetalKit
import SwiftUI

/// Hands frames from the capture and fusion queues to the renderer.
final class ReliefFeed {
    private let lock = NSLock()
    private var made: ReliefRenderer?
    private var shownDisplay = DepthDisplay(angle: 90, mirrored: true)
    private var shownLimit = Float(AppSettings.maxDepth)

    var renderer: ReliefRenderer? { lock.withLock { made } }
    var display: DepthDisplay {
        get { lock.withLock { shownDisplay } }
        set { lock.withLock { shownDisplay = newValue } }
    }
    /// Depth limit setting, metres.
    var limit: Float {
        get { lock.withLock { shownLimit } }
        set { lock.withLock { shownLimit = newValue } }
    }

    /// Compiles the shaders off the main thread, while the camera starts.
    init(device: MTLDevice? = MTLCreateSystemDefaultDevice()) {
        guard let device else { return }
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            do {
                let r = try ReliefRenderer(device: device)
                self?.lock.withLock { self?.made = r }
            } catch { NSLog("live picture: %@", "\(error)") }
        }
    }

    func push(_ depth: CVPixelBuffer) { renderer?.push(depth) }
    func push(model: [UInt32]?, width: Int = 0, height: Int = 0) { renderer?.push(model: model, width: width, height: height) }
}

struct ReliefView: UIViewRepresentable {
    let feed: ReliefFeed
    var look: ReliefLook
    var mapStyle: DepthStyle
    var contourMM: Double
    var scanning: Bool
    var reduceMotion = false

    func makeCoordinator() -> Painter { Painter(feed: feed, look: look) }

    func makeUIView(context: Context) -> TouchableMetalView {
        let v = TouchableMetalView(frame: .zero, device: MTLCreateSystemDefaultDevice())
        v.colorPixelFormat = .bgra8Unorm
        v.framebufferOnly = true
        v.autoResizeDrawable = false           // Painter picks the size: 2 pixels per point is plenty
        v.isOpaque = true
        v.clearColor = MTLClearColor(red: 0.24, green: 0.275, blue: 0.30, alpha: 1)
        v.backgroundColor = UIColor(red: 0.24, green: 0.275, blue: 0.30, alpha: 1)
        v.delegate = context.coordinator
        v.touched = { [weak p = context.coordinator] in p?.finger = $0 }
        v.isAccessibilityElement = true
        v.accessibilityLabel = "Live depth view"
        v.accessibilityTraits = .image
        return v
    }

    func updateUIView(_ v: TouchableMetalView, context: Context) {
        let p = context.coordinator
        p.reduceMotion = reduceMotion
        p.show(look)
        p.contourMM = Float(contourMM)
        p.mapStyle = mapStyle
        if p.scanning != scanning {
            p.scanning = scanning
            if scanning { p.pulseStart = CACurrentMediaTime() }
            v.preferredFramesPerSecond = scanning ? 30 : 60
        }
    }

    static func dismantleUIView(_ v: TouchableMetalView, coordinator: Painter) {
        v.isPaused = true
        v.delegate = nil
    }

    final class TouchableMetalView: MTKView {
        var touched: (CGPoint?) -> Void = { _ in }
        override func touchesBegan(_ t: Set<UITouch>, with e: UIEvent?) { touched(t.first?.location(in: self)) }
        override func touchesMoved(_ t: Set<UITouch>, with e: UIEvent?) { touched(t.first?.location(in: self)) }
        override func touchesEnded(_ t: Set<UITouch>, with e: UIEvent?) { touched(nil) }
        override func touchesCancelled(_ t: Set<UITouch>, with e: UIEvent?) { touched(nil) }
    }

    /// Main thread: animates the scene's few numbers and draws when there is something new.
    final class Painter: NSObject, MTKViewDelegate {
        private let feed: ReliefFeed
        private var scene = ReliefScene()
        private let inFlight = DispatchSemaphore(value: 2)
        private var lastDraw = 0.0, lastNews = 0.0
        private let start = CACurrentMediaTime()
        private var paletteStyle: DepthStyle?
        private var changed = true
        var reduceMotion = false
        var scanning = false { didSet { changed = true } }
        var pulseStart: Double?
        var finger: CGPoint?
        var contourMM: Float = 5 { didSet { if contourMM != oldValue { changed = true } } }
        var mapStyle = DepthStyle.tide { didSet { if mapStyle != oldValue { changed = true } } }

        init(feed: ReliefFeed, look: ReliefLook) {
            self.feed = feed
            scene.from = look
            scene.to = look
        }

        func show(_ look: ReliefLook) {
            guard look != scene.to else { return }
            scene.from = scene.to
            scene.to = look
            scene.wave = reduceMotion ? 1 : 0
            changed = true
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) { changed = true }

        func draw(in view: MTKView) {
            guard let r = feed.renderer, view.bounds.width > 0 else { return }
            let now = CACurrentMediaTime()
            if r.hasNews { lastNews = now }
            // pins settle for a moment after the last frame; everything else needs a reason
            let pins = scene.to == .pins && now - lastNews < 0.6
            let moving = scene.wave < 1 || pulseStart != nil || finger != nil || scene.touch.z > 0.01
                || abs(scene.scanning - (scanning ? 1 : 0)) > 0.001
            guard changed || moving || pins || lastNews == now else { return }

            let scale = min(view.traitCollection.displayScale, 2)
            let want = CGSize(width: (view.bounds.width * scale).rounded(), height: (view.bounds.height * scale).rounded())
            if view.drawableSize != want { view.drawableSize = want }
            // never wait for the GPU on the main thread: skip this refresh instead
            guard inFlight.wait(timeout: .now()) == .success else { return }
            let dt = Float(min(0.1, now - lastDraw))
            scene.size = SIMD2(Float(view.bounds.width), Float(view.bounds.height))
            scene.display = feed.display
            scene.limit = feed.limit
            scene.time = Float(now - start)
            scene.dt = dt
            scene.contourMM = contourMM
            scene.wave = min(1, scene.wave + dt / 0.9)
            if scene.wave >= 1 { scene.from = scene.to }
            scene.scanning += ((scanning ? 1 : 0) - scene.scanning) * (1 - exp(-dt * 7))
            if abs(scene.scanning - (scanning ? 1 : 0)) < 0.002 { scene.scanning = scanning ? 1 : 0 }
            scene.pulse = -1
            if let p = pulseStart {
                if now - p > 1.3 || reduceMotion { pulseStart = nil } else { scene.pulse = Float(now - p) }
            }
            scene.pulseOrigin = SIMD2(scene.size.x / 2, scene.size.y - 90)
            if let finger { scene.touch = SIMD3(Float(finger.x), Float(finger.y), min(1, scene.touch.z + dt * 8)) }
            else { scene.touch.z *= exp(-dt * 7) }
            if paletteStyle != mapStyle { paletteStyle = mapStyle; r.setPalette(mapStyle.palette) }

            guard let pass = view.currentRenderPassDescriptor, let drawable = view.currentDrawable,
                  let cb = r.queue.makeCommandBuffer() else { inFlight.signal(); return }
            pass.colorAttachments[0].loadAction = .dontCare
            guard r.encode(cb, into: pass, scene: scene) else { inFlight.signal(); return }
            cb.addCompletedHandler { [inFlight] _ in inFlight.signal() }
            cb.present(drawable)
            cb.commit()
            lastDraw = now
            changed = false
        }
    }
}
