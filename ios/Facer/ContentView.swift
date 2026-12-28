// Main screen, laid out like a camera app: the live depth view in a 3:4 frame, and three
// controls under it. Left: scans (the latest model's thumbnail). Centre: start / stop (the ring
// fills as the scan goes round). Right: display style. Top right: how far to look.
// While recording, the frame shows the model as it is being fused instead of the depth.
// Pace comes from haptic ticks (ScanGuide), not text.

import AVFoundation
import SwiftUI

extension Color {
    static let seafoam = Color(red: 0.55, green: 0.94, blue: 0.81)
    static let graphite = Color(red: 0.035, green: 0.045, blue: 0.05)
    static let panel = Color(red: 0.095, green: 0.115, blue: 0.12)
}

struct ContourMark: View {
    var body: some View {
        Canvas { context, size in
            let unit = min(size.width, size.height) / 40
            context.scaleBy(x: unit, y: unit)
            for i in 0..<4 {
                let k = 1 - Double(i) * 0.21
                var path = Path()
                for j in 0...96 {
                    let a = Double(j) * .pi / 48
                    let r = k * (16 + 2.4 * sin(3 * a + k) - 1.8 * sin(2 * a))
                    let p = CGPoint(x: 20 + r * cos(a) + (1-k)*4, y: 20 + r * sin(a) - (1-k)*4)
                    if j == 0 { path.move(to: p) } else { path.addLine(to: p) }
                }
                context.stroke(path, with: .color(.seafoam), lineWidth: 1.9)
            }
        }.accessibilityHidden(true)
    }
}

struct ContentView: View {
    @StateObject private var capture = CaptureController()
    @Environment(\.scenePhase) private var scenePhase
    @AppStorage("depthStyle") private var depthStyle: DepthStyle = .tide
    @AppStorage(ContourSettings.stepKey) private var contourStepMM = 5.0
    @AppStorage(ContourSettings.smoothKey) private var contourSmoothPx = 2
    @AppStorage(AppSettings.keepRawKey) private var keepRaw = false
    @AppStorage(AppSettings.maxDepthKey) private var maxDepthCM = 80.0
    @State private var showScans = false
    @AppStorage("trackingMode") private var trackingMode = TrackingMode.gpt
    @State private var showSettings = false
    @State private var showRange = false
    @State private var thumb: UIImage?
    @State private var model: ModelItem?

    /// Two loops make a full scan.
    private var targetDegrees: Double { 360 * Double(capture.guide.loops) }
    private var contour: ContourSettings { ContourSettings(stepMM: contourStepMM, smoothPx: contourSmoothPx) }
    private var busy: Bool { showScans || model != nil }

    var body: some View {
        ZStack {
            // The preview layer stays (hidden under the background): the rotation coordinator that orients
            // the depth view and the saved frames is tied to it.
            CameraPreview(capture: capture).ignoresSafeArea()
            Color.graphite.ignoresSafeArea()

            VStack(spacing: 0) {
                topBar
                Spacer(minLength: 0)
                depthFrame
                    .simultaneousGesture(TapGesture().onEnded {
                        showRange = false
                        showSettings = false
                    })
                Spacer(minLength: 0)
                ZStack {
                    VStack(spacing: 0) {
                        guidance
                        Spacer(minLength: 0)
                        controls.padding(.bottom, 8)
                    }
                    .opacity(showSettings ? 0 : 1)
                    .allowsHitTesting(!showSettings)
                    .accessibilityHidden(showSettings)
                    if showSettings {
                        DepthSettingsView(style: $depthStyle, stepMM: $contourStepMM,
                                          smoothPx: $contourSmoothPx) { showSettings = false }
                    }
                }
                .frame(height: showSettings ? 142 : 112)
                .animation(.easeInOut(duration: 0.18), value: showSettings)
            }
        }
        .tint(.seafoam)
        .preferredColorScheme(.dark)
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
            capture.setDepthView(true)
            capture.setDepthStyle(depthStyle, contour: contour)
            capture.setMaxDepth(maxDepthCM / 100)
            capture.start()
            loadThumb()
        }
        .onDisappear { capture.stop() }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active, !busy { capture.resume() }
        }
        .onChange(of: depthStyle) { _, s in capture.setDepthStyle(s, contour: contour) }
        .onChange(of: contour) { _, c in capture.setDepthStyle(depthStyle, contour: c) }
        .onChange(of: maxDepthCM) { _, cm in capture.setMaxDepth(cm / 100) }
        .onChange(of: capture.finishedScan) { _, url in
            // a recording stopped: open its model (the viewer waits while it is finished)
            if let url { model = ModelItem(scan: url); capture.finishedScan = nil }
        }
        .onChange(of: busy) { _, b in
            // the camera and the GPU fusion would compete; nothing to see behind anyway
            if b { showRange = false; capture.stop() } else { capture.start(); loadThumb() }
        }
        .onChange(of: capture.isRecording) { _, recording in if recording { showRange = false; showSettings = false } }
        .sheet(isPresented: $showScans) { ScansView() }
        .fullScreenCover(item: $model) { item in ModelView(scan: item.scan) }
    }

    private func loadThumb() {
        Task { thumb = await Task.detached(priority: .utility) { ScanInfo.latestThumbnail() }.value }
    }

    private var topBar: some View {
        HStack(spacing: 10) {
            if capture.isRecording {
                let loop = min(Int(capture.progressDegrees / 360) + 1, capture.guide.loops)
                Label("Loop \(loop) of \(capture.guide.loops)", systemImage: "arrow.triangle.2.circlepath")
                    .foregroundStyle(Color.seafoam)
            } else {
                if !showRange {
                    Menu {
                        Picker("Scan resolution", selection: Binding(get: { capture.resolution },
                                                                     set: { capture.chooseResolution($0) })) {
                            ForEach(ScanResolution.allCases, id: \.self) { mode in
                                Text("\(mode.title) · \(mode.width)×\(mode.height)").tag(mode)
                            }
                        }
                        Toggle("Keep Raw Scans", isOn: $keepRaw)
                        Text(keepRaw ? "Save photos and depth frames for later reconstruction." : "Save the editable color model and remove raw frames after processing.")
                        Text("Actual size depends on TrueDepth support. HD and 4K use more storage and take longer to finish.")
                    } label: {
                        HStack(spacing: 6) {
                            VStack(alignment: .leading, spacing: 1) {
                                Text(capture.resolution.title)
                                if !capture.colorSize.isEmpty {
                                    Text(capture.colorSize).font(.caption2).foregroundStyle(.secondary)
                                }
                            }
                            Image(systemName: "chevron.down").font(.caption2.bold())
                        }
                        .padding(.horizontal, 12).frame(height: 38)
                        .background(Color.panel, in: Capsule())
                    }
                    .disabled(!capture.cameraReady)
                    .accessibilityLabel("Scan resolution")
                    .accessibilityValue("\(capture.resolution.title) \(capture.colorSize)")
                    Spacer(minLength: 0)
                    Menu {
                        Picker("Tracking mode", selection: $trackingMode) {
                            ForEach(TrackingMode.allCases, id: \.self) { mode in
                                Text(mode.rawValue).tag(mode)
                            }
                        }
                        Text("GPT combines motion and depth. Claude uses the original tracker. Both run on this device.")
                    } label: {
                        HStack(spacing: 5) {
                            Text(trackingMode.rawValue)
                            Image(systemName: "chevron.down").font(.caption2.bold())
                        }
                        .padding(.horizontal, 10).frame(height: 38)
                        .background(Color.panel, in: Capsule())
                    }
                    .accessibilityLabel("Tracking mode")
                    .accessibilityValue(trackingMode.rawValue)
                    Spacer(minLength: 0)
                }
                if showRange {
                    Slider(value: $maxDepthCM, in: 25...100, step: 1)
                        .accessibilityLabel("Depth limit")
                        .accessibilityValue("\(Int(maxDepthCM)) centimeters")
                        .transition(.scale(scale: 0.01, anchor: .trailing).combined(with: .opacity))
                }
                Button { showRange.toggle() } label: {
                    HStack(spacing: 8) {
                        Image(systemName: "scope")
                        Text("\(Int(maxDepthCM)) cm")
                        Image(systemName: "chevron.left").font(.caption2.bold()).foregroundStyle(.secondary)
                            .rotationEffect(.degrees(showRange ? 180 : 0))
                    }
                    .padding(.horizontal, 12).frame(height: 38)
                    .background(Color.panel, in: Capsule())
                    .frame(minHeight: 44)
                }
                .fixedSize()
                .accessibilityLabel(showRange ? "Hide depth limit slider" : "Show depth limit slider")
                .accessibilityValue("\(Int(maxDepthCM)) centimeters")
            }
        }
        .buttonStyle(.plain)
        .font(.subheadline.weight(.medium).monospacedDigit())
        .frame(maxWidth: .infinity, minHeight: 44, alignment: .trailing)
        .animation(.snappy(duration: 0.25), value: showRange)
        .padding(.horizontal, 16)
        .padding(.vertical, 3)
    }

    private var lost: Bool { capture.isRecording && !capture.liveTracking }

    private var depthFrame: some View {
        let frame = RoundedRectangle(cornerRadius: 14, style: .continuous)
        return Color.black
            .aspectRatio(3.0 / 4, contentMode: .fit)
            .overlay {
                if let img = capture.isRecording ? capture.liveImage ?? capture.depthImage : capture.depthImage {
                    Image(decorative: img, scale: 1).resizable().scaledToFit()
                } else {
                    VStack(spacing: 18) {
                        ContourMark().frame(width: 68, height: 68)
                        Text(capture.status).font(.subheadline).foregroundStyle(.secondary)
                            .multilineTextAlignment(.center)
                        if AVCaptureDevice.authorizationStatus(for: .video) == .denied,
                           let url = URL(string: UIApplication.openSettingsURLString) {
                            Button("Open Settings") { UIApplication.shared.open(url) }
                        }
                    }.padding(30)
                }
            }
            .clipShape(frame)
            .overlay {
                frame.strokeBorder(lost ? Color.orange : .white.opacity(0.13), lineWidth: lost ? 3 : 1)
                    .animation(.easeInOut(duration: 0.2), value: lost)
            }
    }

    private var guidance: some View {
        HStack(spacing: 8) {
            if lost {
                Label("Tracking lost", systemImage: "exclamationmark.triangle").foregroundStyle(.orange)
            } else if capture.isRecording && !capture.liveIntegrating {
                Label("Hold steady", systemImage: "hand.raised").foregroundStyle(.orange)
            } else if capture.isRecording {
                Text(capture.progressDegrees >= targetDegrees ? "Loops complete · Tap stop" : "Scanning")
                Text("\(Int(min(1, capture.progressDegrees / targetDegrees) * 100))%")
                    .foregroundStyle(Color.seafoam)
            } else if let d = capture.distance {
                let ready = capture.guide.isInRange(d) && d * 100 <= Float(maxDepthCM)
                let tooClose = d < capture.guide.nearLimit
                Group {
                    if ready {
                        Image(systemName: "checkmark.circle.fill")
                    } else {
                        HStack(spacing: 1) {
                            Image(systemName: tooClose ? "arrow.left" : "arrow.right")
                            Image(systemName: tooClose ? "arrow.right" : "arrow.left")
                        }
                        .environment(\.layoutDirection, .leftToRight)
                    }
                }
                .font(.headline)
                .foregroundStyle(ready ? Color.seafoam : .orange)
                .accessibilityElement(children: .ignore)
                .accessibilityLabel(ready ? "Ready" : tooClose ? "Move back" : "Move closer")
                .accessibilityValue("\(Int((d * 100).rounded())) centimeters")
            } else if capture.cameraReady {
                Text("Center a face in the frame").foregroundStyle(.secondary)
            }
        }
        .accessibilityElement(children: .combine)
        .font(.subheadline.weight(.medium).monospacedDigit())
        .frame(minHeight: 36)
    }

    private var controls: some View {
        HStack {
            sideButton("Scans", action: { showScans = true }) {
                if let thumb {
                    Image(uiImage: thumb).resizable().scaledToFill()
                } else {
                    Image(systemName: "square.stack.3d.up").font(.title2)
                }
            }
            Spacer()
            shutter
            Spacer()
            sideButton(depthStyle.name, action: { showSettings = true }) {
                if let img = Swatches.image(depthStyle) {
                    Image(decorative: img, scale: 1).resizable().scaledToFill()
                }
            }
            .accessibilityLabel("Preview style")
            .accessibilityValue(depthStyle.name)
        }
        .padding(.horizontal, 32)
    }

    private func sideButton<Icon: View>(_ title: String, action: @escaping () -> Void,
                                         @ViewBuilder icon: () -> Icon) -> some View {
        let shape = RoundedRectangle(cornerRadius: 16, style: .continuous)
        return Button(action: action) {
            icon().frame(width: 46, height: 46)
                .background(Color.panel).clipShape(shape)
                .overlay(shape.strokeBorder(.white.opacity(0.18)))
                .frame(width: 70).contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title)
        .opacity(capture.isRecording ? 0 : 1)
        .disabled(capture.isRecording)
        .accessibilityHidden(capture.isRecording)
        .animation(.easeOut(duration: 0.2), value: capture.isRecording)
    }

    /// Tap to start; while recording, a stop square inside a ring that fills with the loops.
    private var shutter: some View {
        let f = capture.isRecording ? min(capture.progressDegrees / targetDegrees, 1) : 0
        return Button { capture.toggleRecording(mode: trackingMode) } label: {
            ZStack {
                Circle().stroke(Color.seafoam.opacity(capture.isRecording ? 0.25 : 1), lineWidth: 2)
                Circle()
                    .trim(from: 0, to: f)
                    .stroke(Color.seafoam, style: StrokeStyle(lineWidth: 4, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                    .animation(.easeOut(duration: 0.2), value: f)
                if capture.isRecording {
                    RoundedRectangle(cornerRadius: 6, style: .continuous).fill(Color.red).frame(width: 28, height: 28)
                } else {
                    Circle().fill(Color.seafoam).padding(6)
                    Image(systemName: "viewfinder")
                        .font(.system(size: 24, weight: .bold))
                        .foregroundStyle(.black)
                }
            }
            .frame(width: 68, height: 68)
            .animation(.easeInOut(duration: 0.15), value: capture.isRecording)
        }
        .sensoryFeedback(.impact(weight: .medium), trigger: capture.isRecording)
        .accessibilityLabel(capture.isRecording ? "Stop scan" : "Start scan")
        .disabled(!capture.cameraReady)
        .opacity(capture.cameraReady ? 1 : 0.35)
    }
}

/// Display style for the depth view: a colour scale or a contour theme, and contour options.
struct DepthSettingsView: View {
    @Binding var style: DepthStyle
    @Binding var stepMM: Double
    @Binding var smoothPx: Int

    let close: () -> Void

    var body: some View {
        VStack(spacing: 10) {
            HStack(spacing: 8) {
                ScrollViewReader { proxy in
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 12) {
                            ForEach(DepthStyle.contourThemes) { s in swatch(s).id(s) }
                            Divider().frame(height: 40)
                            ForEach(DepthStyle.colourScales) { s in swatch(s).id(s) }
                        }
                        .padding(.horizontal, 20)
                    }
                    .onAppear { proxy.scrollTo(style, anchor: .center) }
                    .onChange(of: style) { _, selected in
                        withAnimation(.snappy) { proxy.scrollTo(selected, anchor: .center) }
                    }
                }
                .sensoryFeedback(.selection, trigger: style)
                Button(action: close) {
                    Image(systemName: "checkmark").font(.headline)
                        .foregroundStyle(Color.graphite)
                        .frame(width: 44, height: 44)
                        .background(Color.seafoam, in: Circle())
                }
                .accessibilityLabel("Done")
                .padding(.trailing, 16)
            }
            if style.isContour {
                HStack(spacing: 24) {
                    slider("Spacing", value: $stepMM, range: 1...20, step: 0.5,
                           label: String(format: "%.1f mm", stepMM))
                    slider("Smoothing", value: Binding(get: { Double(smoothPx) }, set: { smoothPx = Int($0.rounded()) }),
                           range: 0...10, step: 1, label: smoothPx == 0 ? "Off" : "\(smoothPx) px")
                }
                .padding(.horizontal, 20)
            }
        }
        .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
        .accessibilityAction(.escape, close)
    }

    private func swatch(_ s: DepthStyle) -> some View {
        Button { style = s } label: {
            VStack(spacing: 6) {
                Group {
                    if let img = Swatches.image(s) {
                        Image(decorative: img, scale: 1).resizable().interpolation(.high)
                    } else {
                        Color.gray
                    }
                }
                .frame(width: 56, height: 44)
                .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder(s == style ? Color.seafoam : Color.white.opacity(0.1), lineWidth: s == style ? 2.5 : 1))
                Text(s.name)
                    .font(.caption.weight(s == style ? .semibold : .regular))
                    .foregroundStyle(s == style ? Color.seafoam : Color.secondary)
            }
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(s == style ? .isSelected : [])
    }

    private func slider(_ title: String, value: Binding<Double>, range: ClosedRange<Double>, step: Double, label: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title).font(.caption.weight(.semibold))
                Spacer()
                Text(label).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            }
            .lineLimit(1).minimumScaleFactor(0.75)
            Slider(value: value, in: range, step: step).accessibilityLabel(title).accessibilityValue(label)
        }
    }
}

/// Swatch previews: each style drawn on the same relief, rendered once.
enum Swatches {
    private static var cache: [DepthStyle: CGImage] = [:]
    private static let depth: [Float] = {
        var map = [Float]()
        for y in 0..<128 {
            for x in 0..<128 {
                let u = Double(x) / 128, v = Double(y) / 128
                let a = sin(5 * u + 2 * v + sin(6 * v))
                let b = cos(5 * v - 2 * u)
                map.append(Float(0.35 + 0.045 * a + 0.06 * b))
            }
        }
        return map
    }()

    static func image(_ s: DepthStyle) -> CGImage? {
        if let c = cache[s] { return c }
        let img = DepthColormap.image(depth, w: 128, h: 128, style: s, contour: ContourSettings(stepMM: 8, smoothPx: 0), maxDepth: 0.5)
        cache[s] = img
        return img
    }
}

struct SelfieItem: Identifiable {
    let id = UUID()
    let snapshot: DepthSnapshot
    var title = "3D selfie"
}

/// Mirrored live preview, so the person being scanned sees themselves like a mirror.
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
