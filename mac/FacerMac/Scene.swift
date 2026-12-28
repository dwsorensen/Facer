import SwiftUI
import SceneKit
import simd

// Rotate the camera around the scan's measured vertical axis, keeping pan in screen space.
final class OrbitView: SCNView {
    var portrait: Portrait?
    /// While the character walks, the camera follows it.
    var stage: Stage?
    private var yaw: Float = 0
    private var pitch: Float = 0
    private var zoom: Float = 1
    private var pan = SIMD2<Float>.zero
    private var timer: Timer?

    static var backdropImage: CGImage? { backdrop.cgImage(forProposedRect: nil, context: nil, hints: nil) }
    private static let backdrop = NSImage(size: NSSize(width: 768, height: 768), flipped: false) { rect in
        NSGradient(starting: NSColor(srgbRed: 0.20, green: 0.22, blue: 0.25, alpha: 1),
                   ending: NSColor(srgbRed: 0.036, green: 0.041, blue: 0.054, alpha: 1))?
            .draw(in: rect, relativeCenterPosition: NSPoint(x: 0, y: 0.12))
        return true
    }

    func install(_ p: Portrait, reset: Bool) {
        portrait = p
        p.scene.background.contents = Self.backdrop.cgImage(forProposedRect: nil, context: nil, hints: nil)
        scene = p.scene
        pointOfView = p.camera
        if reset { preset(0) } else { positionCamera() }
    }

    func preset(_ degrees: Float) {
        if let stage { stage.face(degrees); needsDisplay = true; return }
        yaw = degrees * .pi / 180
        pitch = 0
        zoom = 1
        pan = .zero
        positionCamera()
    }

    private func positionCamera() {
        guard stage == nil, let p = portrait else { return }
        let horizontal = simd_quatf(angle: yaw, axis: p.up).act(p.front)
        let right = simd_cross(p.up, horizontal)
        let back = cos(pitch) * horizontal + sin(pitch) * p.up
        let vertical = simd_cross(back, right)
        let focus = p.center + right * pan.x + vertical * pan.y
        p.camera.simdPosition = focus + back * p.distance
        p.camera.simdOrientation = simd_quatf(simd_float3x3(columns: (right, vertical, back)))
        p.camera.camera?.fieldOfView = CGFloat(min(110, p.fieldOfView / zoom))
        needsDisplay = true
    }

    func spin(_ enabled: Bool) {
        timer?.invalidate()
        timer = nil
        if enabled {
            timer = Timer.scheduledTimer(withTimeInterval: 1/60, repeats: true) { [weak self] _ in
                self?.yaw += 0.006
                self?.stage?.yaw += 0.006
                self?.positionCamera()
            }
        }
    }

    // Expression handles: hover highlights one, dragging moves it in the plane facing the camera.
    var handles: HandleOverlay?
    var onHandle: ((HandleEvent) -> Void)?
    private var grabbed: (index: Int, plane: SIMD3<Float>, normal: SIMD3<Float>, start: SIMD3<Float>)?

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if !trackingAreas.contains(where: { $0.owner === self && $0.userInfo?["handles"] != nil }) {
            addTrackingArea(NSTrackingArea(rect: .zero, options: [.mouseMoved, .mouseEnteredAndExited, .activeInKeyWindow, .inVisibleRect],
                                           owner: self, userInfo: ["handles": true]))
        }
    }

    private func point(_ event: NSEvent) -> CGPoint { convert(event.locationInWindow, from: nil) }

    override func mouseMoved(with event: NSEvent) {
        guard handles?.root.isHidden == false else { return }
        let k = pick(handles, point(event), reach: 12, occlusion: false)
        onHandle?(.hover(k))
        (k == nil ? NSCursor.arrow : NSCursor.openHand).set()
    }
    override func mouseExited(with event: NSEvent) {
        guard grabbed == nil, handles != nil else { return }
        onHandle?(.hover(nil))
        NSCursor.arrow.set()
    }

    override func mouseDown(with event: NSEvent) {
        let at = point(event)
        if let k = pick(handles, at, reach: 12, occlusion: true), let h = handles, let cam = pointOfView {
            if event.clickCount == 2 { onHandle?(.reset(k)); return }
            let normal = cam.simdWorldFront
            let plane = h.positions[k]
            if let start = intersect(at, plane, normal) {
                grabbed = (k, plane, normal, start)
                onHandle?(.begin(k))
                NSCursor.closedHand.set()
            }
            return
        }
        if event.clickCount == 2 { preset(0) }
    }
    override func mouseUp(with event: NSEvent) {
        guard let g = grabbed else { return }
        grabbed = nil
        onHandle?(.end(g.index))
        (pick(handles, point(event), reach: 12, occlusion: false) == nil ? NSCursor.arrow : NSCursor.openHand).set()
    }
    override func mouseDragged(with event: NSEvent) {
        if let g = grabbed {
            if let hit = intersect(point(event), g.plane, g.normal) { onHandle?(.drag(g.index, hit - g.start)) }
            return
        }
        if let stage { stage.orbit(Float(event.deltaX), Float(event.deltaY)); return }
        if event.modifierFlags.contains(.shift) { move(event); return }
        yaw -= Float(event.deltaX) * 0.009
        pitch = min(1.54, max(-1.54, pitch + Float(event.deltaY) * 0.009))
        positionCamera()
    }
    override func rightMouseDown(with event: NSEvent) {}
    override func rightMouseDragged(with event: NSEvent) { move(event) }
    private func move(_ event: NSEvent) {
        pan += SIMD2<Float>(-Float(event.deltaX), Float(event.deltaY)) * (0.00055 / zoom)
        positionCamera()
    }
    override func magnify(with event: NSEvent) { scale(by: Float(1 + event.magnification)) }
    override func scrollWheel(with event: NSEvent) {
        scale(by: exp(Float(event.scrollingDeltaY) * (event.hasPreciseScrollingDeltas ? 0.007 : 0.08)))
    }
    func scale(by amount: Float) {
        if let stage { stage.distance = max(1.1, min(9, stage.distance / amount)); return }
        zoom = max(0.45, min(8, zoom * amount))
        positionCamera()
    }
}

struct CanvasView: NSViewRepresentable {
    let view: OrbitView
    let portrait: Portrait
    let mode: Surface
    let spinning: Bool

    func makeNSView(context: Context) -> OrbitView {
        view.backgroundColor = .clear
        view.antialiasingMode = .multisampling4X
        return view
    }
    func updateNSView(_ view: OrbitView, context: Context) {
        if view.portrait !== portrait {
            let reset = view.portrait == nil || (view.portrait?.model == nil) != (portrait.model == nil)
            view.install(portrait, reset: reset)
        }
        portrait.display(mode)
        view.needsDisplay = true
        if context.coordinator.spinning != spinning {
            view.spin(spinning)
            context.coordinator.spinning = spinning
        }
    }
    class Coordinator { var spinning = false }
    func makeCoordinator() -> Coordinator { Coordinator() }
    static func dismantleNSView(_ view: OrbitView, coordinator: Coordinator) {
        view.spin(false)
        view.scene = nil
        view.portrait = nil
    }
}
