// The model page's camera: which way the head faces, the dial that shows and turns it, and how
// the head is framed on the page and above the sheets.

import SceneKit
import SwiftUI

final class Turntable: NSObject, ObservableObject, SCNSceneRendererDelegate {
    enum Framing { case page, whole, face }

    weak var view: SCNView?
    private var portrait: Portrait?
    private var framing = Framing.page
    /// Main thread: degrees from the face, positive to the subject's left.
    private(set) var azimuth: Float = 0
    var moved: (Float) -> Void = { _ in }
    private var entered = false

    /// Show a new portrait, turning in from the side.
    func enter(_ p: Portrait, reduceMotion: Bool) {
        portrait = p
        guard !entered else { return }
        entered = true
        p.camera.camera?.fieldOfView = 30
        p.camera.camera?.projectionDirection = .vertical
        let end = pose(.page, azimuth: 0, elevation: 6)
        if reduceMotion { set(end); return }
        var start = end
        start.azimuth = -70
        glide(from: start, to: end, seconds: 1.1)
    }

    func frame(_ f: Framing) {
        framing = f
        guard let now = current() else { return }
        glide(from: now, to: pose(f, azimuth: f == .face ? 0 : now.azimuth, elevation: f == .face ? 4 : now.elevation), seconds: 0.45)
    }

    func turn(to azimuth: Float) {
        guard let now = current() else { return }
        glide(from: now, to: pose(framing, azimuth: azimuth, elevation: 8), seconds: 0.7)
    }

    /// The dial was dragged.
    func turn(by degrees: Float) {
        portrait?.camera.removeAction(forKey: "glide")
        guard var p = current() else { return }
        p.azimuth += degrees
        set(p)
    }

    // MARK: camera

    private struct Pose { var target: SIMD3<Float>; var azimuth, elevation, distance: Float }

    private func pose(_ f: Framing, azimuth: Float, elevation: Float) -> Pose {
        guard let p = portrait, let mesh = p.mesh else { return Pose(target: .zero, azimuth: 0, elevation: 0, distance: 1) }
        let b = frameOf(mesh)
        let foot = b.bottom - PlinthStand.height, top = b.crown + 0.01
        let middle: Float, tall: Float          // height at the view's centre, and height the view covers
        switch f {
        case .page:
            // stands between 15% and 64% of the way down the screen, above the dial
            tall = max((top - foot) / 0.49, 0.62)
            middle = (top + foot) / 2 - tall * 0.105
        case .whole: tall = (top - foot) * 1.45; middle = (top + foot) / 2 + tall * 0.03       // clear of the title
        case .face: tall = 0.48; middle = b.crown - 0.13
        }
        let fov = Float(p.camera.camera?.fieldOfView ?? 30) * .pi / 180
        return Pose(target: b.axis + b.up * middle, azimuth: azimuth, elevation: elevation, distance: tall / 2 / tan(fov / 2))
    }

    private var framed: (count: Int, frame: BustFrame)?
    private func frameOf(_ m: FusedMesh) -> BustFrame {
        if let framed, framed.count == m.vertices.count { return framed.frame }
        let f = BustFrame(m)
        framed = (m.vertices.count, f)
        return f
    }

    private func current() -> Pose? {
        guard let p = portrait, let view else { return nil }
        let node = p.camera.presentation, back = -node.simdWorldFront
        let target = SIMD3<Float>(view.defaultCameraController.target)
        return Pose(target: target, azimuth: Self.azimuth(back, up: p.up, front: p.front),
                    elevation: asin(min(1, max(-1, simd_dot(back, p.up)))) * 180 / .pi,
                    distance: simd_distance(node.simdWorldPosition, target))
    }

    static func azimuth(_ back: SIMD3<Float>, up: SIMD3<Float>, front: SIMD3<Float>) -> Float {
        atan2(simd_dot(back, simd_cross(up, front)), simd_dot(back, front)) * 180 / .pi
    }

    private func set(_ q: Pose) {
        portrait?.model?.setView(azimuth: q.azimuth, elevation: q.elevation, target: q.target, distance: q.distance)
        view?.defaultCameraController.target = SCNVector3(q.target)
        report(q.azimuth)
    }

    private func glide(from a: Pose, to b: Pose, seconds: Double) {
        guard let camera = portrait?.camera, let model = portrait?.model else { return }
        view?.defaultCameraController.stopInertia()
        view?.defaultCameraController.target = SCNVector3(b.target)
        var turn = (b.azimuth - a.azimuth).truncatingRemainder(dividingBy: 360)
        if turn > 180 { turn -= 360 } else if turn < -180 { turn += 360 }
        camera.runAction(.customAction(duration: seconds) { _, t in
            let x = min(1, Float(t) / Float(seconds)), k = 1 - pow(1 - x, 3)
            model.setView(azimuth: a.azimuth + turn * k, elevation: a.elevation + (b.elevation - a.elevation) * k,
                          target: a.target + (b.target - a.target) * k, distance: a.distance + (b.distance - a.distance) * k)
        }, forKey: "glide")
    }

    // Render thread, once per drawn frame: gestures and glides both end up here.
    func renderer(_ renderer: SCNSceneRenderer, didRenderScene scene: SCNScene, atTime time: TimeInterval) {
        guard let node = renderer.pointOfView?.presentation else { return }
        let back = -node.simdWorldFront
        DispatchQueue.main.async { [weak self] in
            guard let self, let p = self.portrait else { return }
            self.report(Self.azimuth(back, up: p.up, front: p.front))
        }
    }

    private func report(_ a: Float) {
        guard abs(a - azimuth) > 0.05 else { return }
        azimuth = a
        moved(a)
    }
}

/// A tape of ticks round the head, 5 degrees apart; the openings are orange. Drag it to turn.
struct TurnDial: UIViewRepresentable {
    let turntable: Turntable
    let coverage: HeadCoverage?

    func makeUIView(context: Context) -> Tape {
        let t = Tape()
        t.turntable = turntable
        turntable.moved = { [weak t] in t?.show($0) }
        return t
    }
    func updateUIView(_ t: Tape, context: Context) { t.coverage = coverage; t.show(turntable.azimuth) }

    final class Tape: UIView {
        weak var turntable: Turntable?
        private let tape = CALayer(), fade = CAGradientLayer(), pointer = CAShapeLayer(), clip = CALayer()
        private let points: CGFloat = 1.8          // per degree
        private var built = false
        private var last: Float = 0
        private let click = UISelectionFeedbackGenerator()
        var coverage: HeadCoverage? { didSet { if coverage != oldValue || !built { build() } } }

        override init(frame: CGRect) {
            super.init(frame: frame)
            layer.addSublayer(clip)
            clip.addSublayer(tape)
            fade.startPoint = CGPoint(x: 0, y: 0.5)
            fade.endPoint = CGPoint(x: 1, y: 0.5)
            fade.colors = [0, 1, 1, 0].map { UIColor(white: 0, alpha: $0).cgColor }
            fade.locations = [0, 0.32, 0.68, 1]
            clip.mask = fade
            let p = UIBezierPath()
            p.move(to: CGPoint(x: 0, y: 36)); p.addLine(to: CGPoint(x: 6, y: 45)); p.addLine(to: CGPoint(x: -6, y: 45)); p.close()
            pointer.path = p.cgPath
            pointer.fillColor = UIColor(Color.ink).cgColor
            layer.addSublayer(pointer)
            addGestureRecognizer(UIPanGestureRecognizer(target: self, action: #selector(pan)))
            isAccessibilityElement = true
            accessibilityLabel = "Turn the head"
            accessibilityTraits = .adjustable
        }
        required init?(coder: NSCoder) { fatalError() }

        /// Ticks from -240 to 600 degrees, so any direction has a full screen of them on both sides.
        private func build() {
            built = true
            tape.sublayers?.forEach { $0.removeFromSuperlayer() }
            var paths = [UIBezierPath(), UIBezierPath(), UIBezierPath(), UIBezierPath()]
            for a in stride(from: -240, through: 600, by: 5) {
                let around = ((a % 360) + 360) % 360, big = around % 45 == 0
                let n = coverage?.open.count ?? 0, isOpen = n > 0 && coverage!.open[around * n / 360]
                let p = paths[(isOpen ? 2 : 0) + (big ? 1 : 0)]
                p.move(to: CGPoint(x: CGFloat(a) * points, y: big ? 6 : 16))
                p.addLine(to: CGPoint(x: CGFloat(a) * points, y: 30))
            }
            for (i, p) in paths.enumerated() {
                let l = CAShapeLayer()
                l.path = p.cgPath
                l.lineCap = .round
                l.lineWidth = i % 2 == 1 ? 2.6 : 1.8
                l.strokeColor = UIColor(i >= 2 ? Color.signal : Color.ink).cgColor
                tape.addSublayer(l)
            }
            paths.removeAll()
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            clip.frame = bounds
            fade.frame = bounds
            pointer.position = CGPoint(x: bounds.midX, y: 0)
            CATransaction.commit()
            show(last)
        }

        func show(_ azimuth: Float) {
            last = azimuth
            let a = CGFloat(azimuth < 0 ? azimuth + 360 : azimuth)
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            tape.position = CGPoint(x: bounds.midX - a * points, y: 0)
            CATransaction.commit()
        }

        @objc private func pan(_ g: UIPanGestureRecognizer) {
            if g.state == .began { click.prepare() }
            let before = (last / 45).rounded(.down)
            turntable?.turn(by: -Float(g.translation(in: self).x / points))
            g.setTranslation(.zero, in: self)
            if (last / 45).rounded(.down) != before { click.selectionChanged() }
        }

        override var accessibilityValue: String? {
            get {
                let a = Int((last < 0 ? last + 360 : last).rounded())
                return a < 20 || a > 340 ? "Front" : abs(a - 180) < 20 ? "Back" : a < 180 ? "Left side" : "Right side"
            }
            set {}
        }
        override func accessibilityIncrement() { turntable?.turn(by: 30) }
        override func accessibilityDecrement() { turntable?.turn(by: -30) }
    }
}
