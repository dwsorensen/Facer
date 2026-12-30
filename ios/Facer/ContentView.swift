// Home: the camera. The live depth fills the screen as a relief (ReliefView); step back and you
// sink into it. Laid out like a camera app: left, your heads; centre, start; right, the look.
// Words appear only when something needs doing. While scanning, the relief turns into the clay
// model as the fusion sees it, and two rings of ticks around the stop button fill with the loops.

import AVFoundation
import SwiftUI

struct ContentView: View {
    @StateObject private var capture = CaptureController()
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @AppStorage(ReliefLook.key) private var look = ReliefLook.pins
    @AppStorage("depthStyle") private var mapStyle: DepthStyle = .tide
    @AppStorage(ContourSettings.stepKey) private var contourMM = 5.0
    @AppStorage(AppSettings.maxDepthKey) private var maxDepthCM = 80.0
    @AppStorage("trackingMode") private var trackingMode = TrackingMode.gpt
    @State private var showShelf = false
    @State private var showSettings = false
    @State private var thumb: UIImage?
    @State private var model: ModelItem?
    @State private var lookName: String?

    private var busy: Bool { showShelf || model != nil }
    private var lost: Bool { capture.isRecording && !capture.liveTracking }

    var body: some View {
        ZStack {
            // The rotation coordinator that orients the picture and the saved frames is tied to a
            // preview layer. It only has to exist, so it is one point big behind the picture.
            CameraPreview(capture: capture).frame(width: 1, height: 1).accessibilityHidden(true)
            ReliefView(feed: capture.relief, look: look, mapStyle: mapStyle, contourMM: contourMM,
                       scanning: capture.isRecording, reduceMotion: reduceMotion)
                .ignoresSafeArea()
            if !capture.cameraReady, let problem { problemView(problem) }
            edge
            VStack(spacing: 0) {
                top
                Spacer(minLength: 0)
                message
                controls
            }
        }
        .foregroundStyle(.white)
        .background(Color(red: 0.24, green: 0.275, blue: 0.30))
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
            capture.setMaxDepth(maxDepthCM / 100)
            capture.start()
            loadThumb()
        }
        .onDisappear { capture.stop() }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active, !busy { capture.resume() }
        }
        .onChange(of: maxDepthCM) { _, cm in capture.setMaxDepth(cm / 100) }
        .onChange(of: capture.finishedScan) { _, url in
            // a recording stopped: open its model (the viewer waits while it is finished)
            if let url { model = ModelItem(scan: url); capture.finishedScan = nil }
        }
        .onChange(of: busy) { _, b in
            // the camera and the GPU fusion would compete; nothing to see behind anyway
            if b { showSettings = false; capture.stop() } else { capture.start(); loadThumb() }
        }
        .onChange(of: capture.isRecording) { _, recording in if recording { showSettings = false } }
        .sheet(isPresented: $showSettings) {
            CameraSettings(capture: capture).inkSheet([.height(330), .large], through: .height(330))
        }
        .fullScreenCover(isPresented: $showShelf) { ShelfView() }
        .fullScreenCover(item: $model) { ModelView(scan: $0.scan) }
    }

    private func loadThumb() {
        Task { thumb = await Task.detached(priority: .utility) { ScanInfo.latestBust() }.value }
    }

    // MARK: top

    private var top: some View {
        ZStack {
            Text(headline ?? " ")
                .font(.title.weight(.semibold))
                .multilineTextAlignment(.center)
                .contentTransition(.opacity)
                .animation(.easeInOut(duration: 0.25), value: headline)
                .padding(.horizontal, 24)
                .opacity(capture.isRecording ? 1 : 0)
                .accessibilityHidden(!capture.isRecording)
            HStack {
                Spacer()
                IconButton(icon: "slider.horizontal.3", label: "Camera settings") { showSettings.toggle() }
            }
            .opacity(capture.isRecording ? 0 : 1)
            .disabled(capture.isRecording)
            .accessibilityHidden(capture.isRecording)
        }
        .padding(.horizontal, 12)
        .padding(.top, 8)
    }

    private var headline: String? {
        guard capture.isRecording else { return nil }
        if lost { return "Go back a little" }
        if !capture.liveIntegrating { return "Hold steady" }
        switch capture.progressDegrees {
        case ..<360: return "Keep circling"
        case ..<720: return "Once more, a little higher"
        default: return "All the way round"
        }
    }

    /// Tracking lost: an orange edge, seen without reading.
    private var edge: some View {
        RoundedRectangle(cornerRadius: 52, style: .continuous)
            .strokeBorder(Color.ember, lineWidth: 7)
            .ignoresSafeArea()
            .opacity(lost ? 1 : 0)
            .animation(.easeInOut(duration: 0.2), value: lost)
            .allowsHitTesting(false)
            .accessibilityHidden(true)
    }

    // MARK: message

    private var cue: String? {
        guard capture.cameraReady, !capture.isRecording else { return nil }
        switch capture.cue {
        case .closer: return "Come closer"
        case .back: return "Move back"
        case .none, .ready: return nil
        }
    }

    private var message: some View {
        Text(lookName ?? cue ?? " ")
            .font(.title2.weight(.semibold))
            .shadow(color: .ink.opacity(0.7), radius: 8)
            .opacity(lookName ?? cue == nil ? 0 : 1)
            .animation(.easeInOut(duration: 0.2), value: lookName ?? cue)
            .padding(.bottom, 18)
            .accessibilityHidden(lookName ?? cue == nil)
            .task(id: lookName) {
                guard lookName != nil else { return }
                try? await Task.sleep(for: .seconds(1.2))
                if !Task.isCancelled { lookName = nil }
            }
    }

    private var problem: String? {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .denied, .restricted: return "Facer needs the camera to see you."
        default: return capture.status
        }
    }

    private func problemView(_ text: String) -> some View {
        VStack(spacing: 18) {
            Text(text).font(.title3.weight(.medium)).multilineTextAlignment(.center)
            if AVCaptureDevice.authorizationStatus(for: .video) == .denied,
               let url = URL(string: UIApplication.openSettingsURLString) {
                Button("Open Settings") { UIApplication.shared.open(url) }.buttonStyle(PillStyle(kind: .white))
            }
        }
        .padding(40)
    }

    // MARK: controls

    private var controls: some View {
        HStack {
            side("Your heads") { showShelf = true } icon: {
                if let thumb {
                    Image(uiImage: thumb).resizable().scaledToFill().scaleEffect(1.25, anchor: UnitPoint(x: 0.5, y: 0.35))
                } else {
                    Image(systemName: "person.bust").font(.title2)
                }
            }
            Spacer()
            shutter
            Spacer()
            lookButton
        }
        .padding(.horizontal, 28)
        .padding(.bottom, 14)
    }

    private func side<Icon: View>(_ title: String, action: @escaping () -> Void, @ViewBuilder icon: () -> Icon) -> some View {
        Button(action: action) {
            icon().frame(width: 62, height: 62).background(Color.fog).clipShape(Circle())
        }
        .buttonStyle(.plain)
        .foregroundStyle(Color.ink)
        .accessibilityLabel(title)
        .modifier(HiddenWhile(capture.isRecording))
    }

    /// Tap for the next look; hold to pick one, or the colours of the map.
    private var lookButton: some View {
        Menu {
            Picker("Look", selection: $look) {
                ForEach(ReliefLook.allCases) { Label($0.name, systemImage: $0.icon).tag($0) }
            }
            Menu("Map Colors") {
                Picker("Map Colors", selection: Binding(get: { mapStyle }, set: { mapStyle = $0; look = .map })) {
                    ForEach(DepthStyle.contourThemes + DepthStyle.colourScales) { Text($0.name).tag($0) }
                }
            }
        } label: {
            Image(systemName: look.icon).font(.system(size: 24, weight: .medium))
                .contentTransition(.symbolEffect(.replace))
                .frame(width: 62, height: 62).background(Color.fog, in: Circle())
        } primaryAction: {
            let all = ReliefLook.allCases
            look = all[(look.rawValue + 1) % all.count]
        }
        .buttonStyle(.plain)
        .foregroundStyle(Color.ink)
        .sensoryFeedback(.selection, trigger: look)
        .onChange(of: look) { _, l in lookName = l.name }
        .accessibilityLabel("Look")
        .accessibilityValue(look.name)
        .modifier(HiddenWhile(capture.isRecording))
    }

    private var shutter: some View {
        let far = capture.cue == .closer || capture.cue == .back
        return Button { capture.toggleRecording(mode: trackingMode) } label: {
            ZStack {
                if capture.isRecording {
                    TickRings(degrees: capture.progressDegrees)
                        .frame(width: 148, height: 148)
                        .transition(.scale(scale: 0.6).combined(with: .opacity))
                } else {
                    Circle().strokeBorder(.white.opacity(far ? 0.4 : 1), lineWidth: 4).frame(width: 90, height: 90)
                        .transition(.opacity)
                }
                Circle().fill(.white).frame(width: 72, height: 72)
                    .scaleEffect(far && !capture.isRecording ? 0.55 : 1)
                    .opacity(far && !capture.isRecording ? 0.6 : 1)
                if capture.isRecording {
                    RoundedRectangle(cornerRadius: 6, style: .continuous).fill(Color.signal).frame(width: 26, height: 26)
                        .transition(.scale)
                }
            }
            .frame(width: 90, height: 90)
            .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .animation(.spring(response: 0.38, dampingFraction: 0.75), value: far)
        .animation(.spring(response: 0.42, dampingFraction: 0.8), value: capture.isRecording)
        .sensoryFeedback(.impact(weight: .heavy), trigger: capture.isRecording)
        .sensoryFeedback(.impact(weight: .light), trigger: capture.cue == .ready) { _, ready in ready && !capture.isRecording }
        .accessibilityLabel(capture.isRecording ? "Stop scan" : "Start scan")
        .accessibilityValue(capture.isRecording ? "\(Int(min(capture.progressDegrees / 7.2, 100))) percent" : cue ?? "")
        .disabled(!capture.cameraReady)
        .opacity(capture.cameraReady ? 1 : 0.35)
    }
}

private struct HiddenWhile: ViewModifier {
    let hidden: Bool
    init(_ hidden: Bool) { self.hidden = hidden }
    func body(content: Content) -> some View {
        content.opacity(hidden ? 0 : 1).disabled(hidden).accessibilityHidden(hidden)
            .animation(.easeOut(duration: 0.2), value: hidden)
    }
}

extension ReliefLook {
    var icon: String {
        switch self {
        case .pins: return "circle.hexagongrid.fill"
        case .layers: return "square.3.layers.3d"
        case .plaster: return "circle.righthalf.filled"
        case .map: return "map"
        }
    }
}

/// Like the edge of a turntable: one ring of ticks per loop, filling as the scan goes round.
struct TickRings: View {
    var degrees: Double
    var body: some View {
        Canvas { context, size in
            let c = CGPoint(x: size.width / 2, y: size.height / 2)
            for loop in 0..<2 {
                let r0 = 49.0 + Double(loop) * 13, n = 60
                var on = Path(), off = Path()
                for i in 0..<n {
                    let a = Double(i) / Double(n) * 2 * .pi - .pi / 2
                    let done = degrees - Double(loop) * 360 > Double(i) / Double(n) * 360
                    let r1 = r0 + (done ? 9 : 6)
                    var p = Path()
                    p.move(to: CGPoint(x: c.x + r0 * cos(a), y: c.y + r0 * sin(a)))
                    p.addLine(to: CGPoint(x: c.x + r1 * cos(a), y: c.y + r1 * sin(a)))
                    if done { on.addPath(p) } else { off.addPath(p) }
                }
                context.stroke(off, with: .color(.white.opacity(0.32)), style: StrokeStyle(lineWidth: 1.6, lineCap: .round))
                context.stroke(on, with: .color(.white), style: StrokeStyle(lineWidth: 2.8, lineCap: .round))
            }
        }
        .accessibilityHidden(true)
    }
}

/// What the camera should do. The picture stays live above it, so the limit can be set by eye.
struct CameraSettings: View {
    @ObservedObject var capture: CaptureController
    @AppStorage(AppSettings.maxDepthKey) private var maxDepthCM = 80.0
    @AppStorage(AppSettings.keepRawKey) private var keepRaw = false
    @AppStorage("trackingMode") private var trackingMode = TrackingMode.gpt
    @AppStorage(ReliefLook.key) private var look = ReliefLook.pins
    @AppStorage(ContourSettings.stepKey) private var contourMM = 5.0

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                VStack(alignment: .leading, spacing: 6) {
                    row("Ignore beyond", "\(Int(maxDepthCM)) cm")
                    Slider(value: $maxDepthCM, in: 25...100, step: 1)
                        .accessibilityLabel("Ignore beyond").accessibilityValue("\(Int(maxDepthCM)) centimeters")
                }
                VStack(alignment: .leading, spacing: 10) {
                    row("Detail", capture.colorSize)
                    Picker("Scan resolution", selection: Binding(get: { capture.resolution }, set: { capture.chooseResolution($0) })) {
                        ForEach(ScanResolution.allCases, id: \.self) { Text($0.title).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    .disabled(!capture.cameraReady)
                    note("Finer scans use more storage and take longer to finish.")
                }
                VStack(alignment: .leading, spacing: 10) {
                    row("Tracking", "")
                    Picker("Tracking mode", selection: $trackingMode) {
                        ForEach(TrackingMode.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    note("GPT combines motion and depth. Claude uses the original tracker. Both run on this device.")
                }
                if look == .map {
                    VStack(alignment: .leading, spacing: 6) {
                        row("Contour spacing", String(format: "%g mm", contourMM))
                        Slider(value: $contourMM, in: 1...20, step: 0.5).accessibilityLabel("Contour spacing")
                    }
                }
                VStack(alignment: .leading, spacing: 6) {
                    Toggle("Keep raw scans", isOn: $keepRaw).font(.body.weight(.semibold))
                    note(keepRaw ? "Photos and depth frames are kept, so a model can be rebuilt."
                                 : "Only the finished color model is kept.")
                }
            }
            .padding(.horizontal, 24)
            .padding(.top, 30)
            .padding(.bottom, 24)
        }
        .scrollBounceBehavior(.basedOnSize)
        .foregroundStyle(.white)
    }

    private func row(_ title: String, _ value: String) -> some View {
        HStack {
            Text(title).font(.body.weight(.semibold))
            Spacer()
            Text(value).font(.body.monospacedDigit()).foregroundStyle(.white.opacity(0.7))
        }
    }
    private func note(_ s: String) -> some View { Text(s).font(.footnote).foregroundStyle(.white.opacity(0.7)) }
}

struct SelfieItem: Identifiable {
    let id = UUID()
    let snapshot: DepthSnapshot
    var title = "3D selfie"
}

/// The camera's preview layer. Never seen; see ContentView.
struct CameraPreview: UIViewRepresentable {
    let capture: CaptureController

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }

    func makeUIView(context: Context) -> PreviewView {
        let v = PreviewView()
        v.previewLayer.session = capture.session
        v.previewLayer.videoGravity = .resizeAspectFill
        capture.attach(previewLayer: v.previewLayer)
        return v
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {}
}
