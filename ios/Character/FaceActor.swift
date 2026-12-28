import AVFoundation
import SceneKit

/// Everything that moves a face, for the Mac viewer and the phone: expressions, the mouth
/// sliders, handles, speech and song playback, and idle motion. The app shows `portrait` and
/// supplies the hooks.
@MainActor
final class FaceActor: ObservableObject {
    /// The model being shown. Call `cancel` before changing it, and `forget` when its mesh changes.
    var portrait: Portrait?
    @Published private(set) var message: String?
    // Hooks into the app's view.
    var redraw: () -> Void = {}
    /// The handles are ready to be shown and picked.
    var attach: (HandleOverlay) -> Void = { _ in }
    /// Load the photo if it isn't yet: the lips and eyes are traced in it, not in clay.
    var loadPhoto: () async -> Void = {}
    /// The face is about to move: stop a turntable.
    var willMove: () -> Void = {}
    /// A performance is about to start: it looks best in the Character view.
    var willPerform: () -> Void = {}
    #if targetEnvironment(simulator)
    // Vision's landmark detector fails, or gives nonsense on the CPU, in the simulator.
    static let noFace = "Face detection doesn’t work in the iOS simulator. Use an iPhone, or run this app on a Mac."
    #else
    static let noFace = "Couldn’t locate the face. Try a front-facing scan with Color loaded."
    #endif

    @Published private(set) var expression = Expression.neutral
    @Published var intensity = 1.0
    @Published private(set) var fitting = false
    @Published private(set) var expressionError: String?
    /// Handles shown and draggable.
    @Published private(set) var showPoints = false
    /// The pose was changed by hand since the last preset.
    @Published private(set) var edited = false
    /// Name and displacement of the handle under the cursor, or last dragged.
    @Published private(set) var handleInfo: String?
    private var named: Int? { didSet { nameHandle() } }
    /// Mouth sliders, added to the handle pose.
    @Published private(set) var mouth = MouthControls()
    /// The loaded song, whether it's playing, and where.
    @Published private(set) var song: URL?
    @Published private(set) var vocals: URL?
    @Published private(set) var singing = false
    @Published var songTime: Double = 0
    @Published private(set) var songDuration: Double = 0
    @Published var singStrength = 1.0
    /// The loaded song is a line from the microphone. It is only in memory.
    @Published private(set) var recorded = false
    @Published private(set) var recording = false
    @Published private(set) var recordTime = 0.0
    @Published private(set) var recordLevel: Float = 0
    private var recorder: LineRecorder?
    private var meter: Timer?
    private var asking = false
    var posed: Bool { expression != .neutral || edited || !mouth.isZero }
    /// Blinks, glances and head sway while nothing is playing.
    @Published private(set) var idle = false
    private var performer: Performer?
    private var player: AVAudioPlayer?
    private var clock: Timer?
    private var idler: Performer?
    private var idleStart = 0.0
    private var puppet: Puppet? { portrait?.puppet }
    private(set) var field: FaceField?
    private var fieldTask: Task<FaceField?, Never>?
    private(set) var overlay: HandleOverlay?
    // Work started for an earlier mesh, or before a cancel, must not land later.
    private var meshID = 0, session = 0
    /// Handle displacements (face millimetres) of the current expression, at full intensity.
    private var pose = [SIMD3<Float>](repeating: .zero, count: FaceHandle.count)
    private var dragStart: [SIMD3<Float>]?
    private var transition: Task<Void, Never>?

    /// Back to the face as scanned, with everything stopped. The fit is kept.
    func cancel() {
        session += 1
        cancelRecording()
        stopSinging(restore: false)
        setIdle(false)
        transition?.cancel()
        message = nil
        fitting = false
        expression = .neutral
        expressionError = nil
        edited = false
        showPoints = false
        named = nil
        dragStart = nil
        pose = Self.rest
        mouth = MouthControls()
        shown = 0
        puppet?.apply(FaceState())
        overlay?.root.isHidden = true
    }

    /// The mesh changed: the fit, handles and song no longer apply.
    func forget() {
        cancel()
        meshID += 1
        forgetSong()
        transition?.cancel()
        overlay?.root.removeFromParentNode()
        overlay = nil
        field = nil
        fieldTask?.cancel()
        fieldTask = nil
        last = nil
    }

    /// Fit the face now. The Character lighting needs the rig, even with nothing moving.
    func prepare() {
        guard field == nil, portrait?.mesh != nil else { return }
        let id = session
        Task { if await prepareField() == nil, id == session { expressionError = Self.noFace } }
    }

    /// The photo color as the shown mesh needs it (the rig's mesh has extra vertices).
    func fitted(_ photo: PhotoPaint.Surface) -> PhotoPaint.Surface { field.map { $0.rigged.remap(photo) } ?? photo }

    func setIntensity(_ value: Double) {
        intensity = value
        show(Float(value))
    }

    private static let rest = [SIMD3<Float>](repeating: .zero, count: FaceHandle.count)

    // The face fit runs once per model, for presets and for the handles.
    private func prepareField() async -> FaceField? {
        if let field { return field }
        guard portrait?.mesh != nil else { return nil }
        let id = meshID
        if portrait?.photo == nil { await loadPhoto() }
        guard id == meshID, let p = portrait, let mesh = p.mesh else { return nil }
        if let field { return field }
        if fieldTask == nil {
            let photo = p.photo, front = p.front
            fieldTask = Task.detached(priority: .userInitiated) {
                guard let rig = try? FaceRig.fit(mesh: mesh, photo: photo, front: front),
                      let rigged = RigMesh.build(mesh, rig: rig) else { return nil }
                return FaceField(rig: rig, rigged: rigged)
            }
        }
        fitting = true
        let result = await fieldTask?.value
        guard id == meshID else { return nil }
        fitting = false
        if result == nil { fieldTask = nil }
        if let result, field == nil { install(result) }
        field = result
        return result
    }

    // Swap in the mesh opened at the lips and eyes, with the parts behind them.
    private func install(_ f: FaceField) {
        guard let p = portrait, let model = p.model else { return }
        model.update(mesh: f.rigged.mesh)
        if let photo = p.photo, photo.colors.count == p.mesh?.vertices.count { p.photo = f.rigged.remap(photo) }
        p.redisplay()
        p.puppet = Puppet(f, model: model)
        p.redisplay()
        redraw()
    }

    /// The handle pose plus the mouth sliders.
    private func combined(_ p: [SIMD3<Float>]) -> [SIMD3<Float>] {
        zip(p, mouth.handles()).map { $0 + $1 }
    }

    func setMouth(_ key: WritableKeyPath<MouthControls, Float>, _ value: Float) {
        guard portrait?.mesh != nil else { return }
        if field == nil {
            mouth[keyPath: key] = value
            Task { if await prepareField() != nil { applyPose() } }
            return
        }
        if singing { stopSinging(restore: false) }
        bake()
        mouth[keyPath: key] = value
        applyPose()
    }

    func resetMouth() {
        guard field != nil else { mouth = MouthControls(); return }
        bake()
        mouth = MouthControls()
        applyPose()
    }

    func setShowPoints(_ on: Bool) {
        showPoints = on
        named = nil
        guard on else { overlay?.root.isHidden = true; redraw(); return }
        expressionError = nil
        Task {
            guard let f = await prepareField(), showPoints, let p = portrait else {
                if showPoints {
                    showPoints = false
                    expressionError = Self.noFace
                }
                return
            }
            if overlay == nil {
                let o = HandleOverlay(radii: FaceHandle.allCases.map { CGFloat(($0.isLip ? 1.5 : 2.6) * f.rig.scale) },
                                      front: f.rig.axes.columns.2)
                p.scene.rootNode.addChildNode(o.root)
                overlay = o
                attach(o)
            }
            refreshHandles(weight: shown)
        }
    }

    /// How much of the pose is showing (it differs from `intensity` during a fade).
    private var shown: Float = 0

    private func pose(_ weight: Float) -> FaceState {
        var s = FaceState()
        s.handles = combined(pose).map { $0 * weight }
        return s
    }

    /// Show the current expression and mouth sliders at the given strength.
    private func show(_ weight: Float) {
        shown = weight
        guard clock == nil else { return }     // the running performance picks it up
        puppet?.apply(pose(weight))
        refreshHandles(weight: weight)
        redraw()
    }

    private func refreshHandles(weight: Float) {
        guard let o = overlay else { return }
        guard showPoints, let f = field else { o.root.isHidden = true; return }
        let lift = SIMD3<Float>(0, 0, 1), moved = f.displacements(pose(weight))
        o.update(rest: f.anchors.map { f.rig.world($0 + lift) },
                 moved: f.anchors.indices.map { f.rig.world(f.anchors[$0] + moved[$0] + lift) })
        o.root.isHidden = false
        nameHandle()
        redraw()
    }

    private func nameHandle() {
        let info = named.map(describe)
        if info != handleInfo { handleInfo = info }
    }

    private func describe(_ k: Int) -> String {
        guard let f = field else { return "" }
        let mm = f.displacements(pose(Float(intensity)))[k] * (f.rig.scale * 1000)
        let name = FaceHandle(rawValue: k)!.name
        guard simd_length(mm) >= 0.05 else { return name }
        return name + String(format: "   x %+.1f  y %+.1f  z %+.1f mm", mm.x, mm.y, mm.z)
    }

    private func applyPose() { show(Float(intensity)) }

    // Fold the intensity into the pose so a drag follows the cursor one to one.
    private func bake() {
        transition?.cancel()
        let weight = posed ? shown : 1
        pose = pose.map { $0 * weight }
        intensity = 1
    }

    func handle(_ event: HandleEvent) {
        guard let f = field else { return }
        switch event {
        case .hover(let k):
            guard dragStart == nil else { return }
            overlay?.highlighted = k
            named = k
            redraw()
        case .begin(let k):
            willMove()
            bake()
            dragStart = pose
            overlay?.highlighted = k
            named = k
            applyPose()
        case .drag(let k, let world):
            guard let start = dragStart else { return }
            let local = f.rig.axes.transpose * world / f.rig.scale
            pose[k] = start[k] + f.poseChange(k, moving: local)
            edited = true
            applyPose()
        case .end(let k):
            dragStart = nil
            named = k
        case .reset(let k):
            bake()
            pose[k] = .zero
            edited = true
            named = k
            applyPose()
        }
    }

    func select(_ next: Expression) {
        guard let p = portrait, p.mesh != nil else { return }
        if singing { stopSinging(restore: false) }
        transition?.cancel()
        expression = next
        edited = false
        expressionError = nil
        dragStart = nil
        named = nil
        overlay?.highlighted = nil
        if intensity == 0 { intensity = 1 }
        transition = Task {
            if puppet != nil, shown > 0 { await fade(to: 0, seconds: 0.18) }
            guard !Task.isCancelled else { return }
            pose = Self.rest
            guard next != .neutral || !mouth.isZero else { show(0); return }
            guard await prepareField() != nil, !Task.isCancelled else {
                if !Task.isCancelled {
                    expression = .neutral
                    expressionError = Self.noFace
                }
                return
            }
            pose = next.handles()
            await fade(to: Float(intensity), seconds: 0.34)
        }
    }

    private func fade(to end: Float, seconds: Double) async {
        let start = CACurrentMediaTime(), from = shown
        while !Task.isCancelled {
            let t = min(1, (CACurrentMediaTime() - start) / seconds)
            show(from + (end - from) * smoothstep(Float(t)))
            if t == 1 { return }
            try? await Task.sleep(for: .milliseconds(16))
        }
    }

    // MARK: singing

    func loadSong(_ url: URL, vocals: URL?) {
        cancelRecording()
        load(url, vocals: vocals)
    }

    // A take is deleted when this is done with it, whatever happens; it plays from memory.
    private func load(_ url: URL, vocals: URL? = nil, take: Bool = false, playing: Bool = true) {
        guard portrait?.mesh != nil else {
            if take { LineRecorder.discard(url) }
            return
        }
        stopSinging(restore: true)
        expressionError = nil
        message = "Listening to the voice…"
        session += 1
        let id = session
        Task {
            defer { if take { LineRecorder.discard(url) } }
            let ready = await prepareField() != nil
            guard id == session else { return }
            guard ready else {
                message = nil
                expressionError = Self.noFace
                return
            }
            let heard = await Task.detached(priority: .userInitiated) {
                Result { Performer(try SpeechTrack.analyze(vocals ?? url)) }
            }.value
            guard id == session else { return }
            message = nil
            switch heard {
            case .success(let p):
                guard let audio = try? take ? AVAudioPlayer(data: Data(contentsOf: url)) : AVAudioPlayer(contentsOf: url) else {
                    expressionError = "Couldn’t play that file."
                    return
                }
                audio.prepareToPlay()
                player = audio
                performer = p
                song = url
                self.vocals = vocals
                recorded = take
                songDuration = audio.duration
                songTime = 0
                // Performances look best lit as a character.
                willPerform()
                if playing { play() }
            case .failure(let e):
                expressionError = String(describing: e)
            }
        }
    }

    // MARK: recording a line

    func startRecording() {
        guard portrait?.mesh != nil, !recording, !asking, message == nil else { return }
        stopSinging(restore: true)
        expressionError = nil
        asking = true
        let id = session
        Task {
            let allowed = await LineRecorder.allowed()
            asking = false
            guard id == session else { return }
            do {
                guard allowed else { throw LineRecorder.Failure.denied }
                recorder = try LineRecorder()
                recordTime = 0
                recordLevel = 0
                recording = true
                let t = Timer(timeInterval: 1 / 20, repeats: true) { [weak self] _ in MainActor.assumeIsolated { self?.listen() } }
                RunLoop.main.add(t, forMode: .common)
                meter = t
            } catch {
                stopAudio()
                expressionError = String(describing: error)
            }
        }
    }

    private func listen() {
        guard let recorder else { return }
        guard recorder.running else { finishRecording(); return }   // the time limit, or a phone call
        recordTime = recorder.time
        recordLevel = recorder.level()
    }

    /// Stop, and have the face say it.
    func finishRecording(playing: Bool = true) {
        guard let take = recorder else { return }
        endRecording()
        do { load(try take.finish(), take: true, playing: playing) } catch { expressionError = String(describing: error) }
        stopAudio()
    }

    func cancelRecording() {
        guard let take = recorder else { return }
        endRecording()
        take.cancel()
        stopAudio()
    }

    private func endRecording() {
        meter?.invalidate()
        meter = nil
        recorder = nil
        recording = false
    }

    /// The app went to the background: keep what was said, but stay quiet.
    func suspend() {
        finishRecording(playing: false)
        pause()
    }

    func play() {
        guard !recording, let player, performer != nil, puppet != nil else { return }
        transition?.cancel()
        if showPoints { setShowPoints(false) }
        willMove()
        startAudio()
        player.play()
        singing = true
        run()
    }

    func pause() {
        player?.pause()
        if singing { stopAudio() }
        singing = false
        settle()
    }

    func seek(_ t: Double) {
        songTime = t
        player?.currentTime = t
        if !singing { tick() }
    }

    func setIdle(_ on: Bool) {
        guard on else {
            idle = false
            settle()
            if clock == nil { relax() }
            return
        }
        let id = session
        Task {
            let ready = await prepareField() != nil
            guard id == session else { return }
            guard ready, puppet != nil else {
                expressionError = Self.noFace
                return
            }
            if showPoints { setShowPoints(false) }
            idle = true
            idler = Performer(idle: 3600)
            idleStart = CACurrentMediaTime()
            run()
        }
    }

    private func run() {
        guard clock == nil else { return }
        let t = Timer(timeInterval: 1 / 60, repeats: true) { [weak self] _ in MainActor.assumeIsolated { self?.tick() } }
        RunLoop.main.add(t, forMode: .common)   // keeps going while a slider or the view is dragged
        clock = t
    }

    /// Stop the clock when nothing needs it, and go back to the held expression.
    private func settle() {
        guard !singing, !idle else { return }
        clock?.invalidate()
        clock = nil
    }

    private var last: FaceState?

    private func tick() {
        guard let puppet else { return }
        var s: FaceState
        if let performer, singing || !idle {
            songTime = player?.currentTime ?? 0
            s = performer.state(at: songTime, strength: Float(singStrength))
        } else if let idler {
            s = idler.state(at: CACurrentMediaTime() - idleStart)
        } else { return }
        if posed {
            // An expression carries through the performance; its own lips yield to the speech.
            var held = pose(shown)
            if singing { for k in FaceHandle.chin.rawValue..<FaceHandle.count { held.handles[k] *= 0.3 } }
            else { s.seal = 0 }
            s = s + held
        }
        last = s
        puppet.apply(s)
        redraw()
        if singing, let player, !player.isPlaying {
            // At its end the player is back at 0; anywhere else something interrupted it.
            if player.currentTime > 0.05, player.currentTime < player.duration - 0.1 { pause() } else { stopSinging(restore: true) }
        }
    }

    /// Stop the song and, if asked, put the held expression back.
    func stopSinging(restore: Bool) {
        let was = song != nil
        pause()
        player?.currentTime = 0
        songTime = 0
        if was, restore, !idle { relax() }
    }

    /// Ease from the performance back to the held expression.
    private func relax() {
        let from = last, weight: Float = posed ? Float(intensity) : 0
        shown = weight
        transition?.cancel()
        transition = Task {
            let start = CACurrentMediaTime()
            while let from, !Task.isCancelled, clock == nil {
                let u = Float((CACurrentMediaTime() - start) / 0.45)
                guard u < 1 else { break }
                let k = smoothstep(u)
                puppet?.apply(from.scaled(1 - k) + pose(weight).scaled(k))
                redraw()
                try? await Task.sleep(for: .milliseconds(16))
            }
            if !Task.isCancelled { show(weight) }
        }
    }

    func forgetSong() {
        stopSinging(restore: true)
        player = nil
        performer = nil
        song = nil
        vocals = nil
        recorded = false
    }

    // MARK: audio session

    private func startAudio() {
        #if os(iOS)
        // Heard with the ring switch on silent, like any player.
        try? AVAudioSession.sharedInstance().setCategory(.playback)
        try? AVAudioSession.sharedInstance().setActive(true)
        #endif
    }

    private func stopAudio() {
        #if os(iOS)
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        #endif
    }
}
