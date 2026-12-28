import SwiftUI
import AppKit
import QuartzCore
import simd

/// Walking around in the viewer: builds the body once, then runs it from the keyboard.
@MainActor
final class Walker: NSObject, ObservableObject {
    weak var viewer: Viewer?
    @Published private(set) var on = false
    @Published private(set) var busy = false
    @Published private(set) var error: String?
    private(set) var stage: Stage?
    /// For the self-test, which has no other way to the window's viewer.
    private(set) static weak var latest: Walker?
    private var idled = false
    private var parts: (portrait: ObjectIdentifier, bust: Bust, garments: Garments)?
    private var starting: Task<Void, Never>?
    private var link: CADisplayLink?
    private var watchers = [Any]()
    private var observer: NSObjectProtocol?
    private var held = Set<UInt16>()
    private var fast = false
    private var last = 0.0
    private(set) var ticks = 0

    override init() {
        super.init()
        Self.latest = self
    }

    func toggle() { on || busy ? stop() : start() }

    func start() {
        guard !on, !busy, let viewer, let portrait = viewer.portrait, portrait.mesh != nil else { return }
        busy = true
        error = nil
        viewer.spinning = false
        viewer.actor.setShowPoints(false)
        viewer.setMode(.character)
        // Idle motion also fits the face, which the neck and the skin colour need.
        idled = viewer.actor.idle
        viewer.actor.setIdle(true)
        starting = Task {
            defer { busy = false }
            var waited = 0
            while !(portrait.puppet != nil && portrait.photo != nil && viewer.message == nil) {
                try? await Task.sleep(for: .milliseconds(50))
                waited += 1
                guard !Task.isCancelled else { return }
                if let e = viewer.colorError ?? viewer.actor.expressionError { error = e; return }
                if waited > 1200 { error = "The face took too long to prepare. Try again."; return }
            }
            guard let puppet = portrait.puppet, let photo = portrait.photo else { return }
            let id = ObjectIdentifier(portrait)
            if parts?.portrait != id {
                viewer.message = "Building the body…"
                let mesh = puppet.skinMesh, rig = puppet.field.rig
                let made = await Task.detached(priority: .userInitiated) { () -> (Bust, Garments)? in
                    guard photo.colors.count == mesh.vertices.count else { return nil }
                    let bust = Bust(mesh: mesh, colors: photo.colors, rig: rig)
                    return (bust, Garments(bust: bust))
                }.value
                viewer.message = nil
                guard !Task.isCancelled, let made else { return }
                guard made.0.usable else { error = "This scan is too incomplete for a body. Try one that covers the whole head."; return }
                parts = (id, made.0, made.1)
            }
            guard viewer.portrait === portrait, viewer.mode == .character, let parts,
                  let stage = Stage(portrait: portrait, puppet: puppet, bust: parts.bust, garments: parts.garments) else {
                error = "Couldn’t build a body for this scan."
                return
            }
            run(stage, viewer)
        }
    }

    private func run(_ stage: Stage, _ viewer: Viewer) {
        self.stage = stage
        let canvas = viewer.canvas
        canvas.stage = stage
        canvas.rendersContinuously = true
        held = []
        fast = false
        last = 0
        let link = canvas.displayLink(target: self, selector: #selector(tick(_:)))
        link.add(to: .main, forMode: .common)
        self.link = link
        if let w = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .keyUp, .flagsChanged], handler: { [weak self] e in
            MainActor.assumeIsolated { self?.key(e) ?? false } ? nil : e
        }) { watchers.append(w) }
        observer = NotificationCenter.default.addObserver(forName: NSWindow.didResignKeyNotification, object: canvas.window, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.held = []; self?.fast = false }
        }
        on = true
    }

    func stop() {
        starting?.cancel()
        starting = nil
        guard on else { return }
        on = false
        link?.invalidate()
        link = nil
        watchers.forEach(NSEvent.removeMonitor)
        watchers = []
        if let observer { NotificationCenter.default.removeObserver(observer) }
        observer = nil
        stage?.leave()
        stage = nil
        viewer?.canvas.stage = nil
        viewer?.canvas.rendersContinuously = false
        viewer?.canvas.preset(0)
        if !idled { viewer?.actor.setIdle(false) }
    }

    // W A S D and the arrows; returns whether the key was ours.
    private func key(_ e: NSEvent) -> Bool {
        guard let window = viewer?.canvas.window, e.window === window, !(window.firstResponder is NSTextView) else { return false }
        fast = e.modifierFlags.contains(.shift)
        guard e.type != .flagsChanged, Self.keys[e.keyCode] != nil else { return false }
        if e.type == .keyUp { return held.remove(e.keyCode) != nil }
        guard e.modifierFlags.intersection([.command, .control, .option]).isEmpty else { return false }
        held.insert(e.keyCode)
        return true
    }
    private static let keys: [UInt16: SIMD2<Float>] = [13: [0, 1], 126: [0, 1], 1: [0, -1], 125: [0, -1], 0: [-1, 0], 123: [-1, 0], 2: [1, 0], 124: [1, 0]]

    @objc private func tick(_ link: CADisplayLink) {
        guard let stage else { return }
        let now = link.targetTimestamp, dt = last > 0 ? Float(min(0.05, max(0, now - last))) : 0
        last = now
        ticks += 1
        var stick = SIMD2<Float>.zero
        for k in held { stick += Self.keys[k] ?? .zero }
        let l = simd_length(stick)
        if l > 1 { stick /= l }
        stage.step(dt, wish: stage.direction(stick), fast: fast)
        viewer?.canvas.needsDisplay = true
    }
}

/// The controls, over the picture while walking.
struct WalkHint: View {
    @ObservedObject var walker: Walker
    var body: some View {
        if walker.on {
            Text("W A S D or arrows to walk   ·   Shift to run   ·   drag to look around")
                .font(.callout).padding(.horizontal, 14).padding(.vertical, 7)
                .background(.black.opacity(0.5), in: Capsule())
                .allowsHitTesting(false)
        }
    }
}

struct WalkPanel: View {
    @ObservedObject var walker: Walker

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack {
                SectionTitle("Walk")
                Spacer()
                if walker.busy { ProgressView().controlSize(.small) }
            }
            Button { walker.toggle() } label: {
                Label(walker.on ? "Stop Walking" : "Walk Around", systemImage: "figure.walk").frame(maxWidth: .infinity)
            }.controlSize(.regular).disabled(walker.busy)
            if walker.on {
                VStack(spacing: 7) {
                    hint("Walk", "W A S D or arrows")
                    hint("Run", "Hold Shift")
                    hint("Look around", "Drag")
                    hint("Zoom", "Scroll or pinch")
                }.font(.callout)
            } else {
                Text("Puts the head on a generated body you steer from the keyboard. It can talk or sing while it walks.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if let error = walker.error { Text(error).font(.caption).foregroundStyle(.orange) }
        }
    }

    private func hint(_ title: String, _ value: String) -> some View {
        HStack {
            Text(title).foregroundStyle(.secondary)
            Spacer()
            Text(value)
        }
    }
}
