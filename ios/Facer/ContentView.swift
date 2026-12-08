// Main screen, laid out like a camera app: the live depth view in a 3:4 frame, and three
// controls under it. Left: scans (the latest model's thumbnail). Centre: start / stop (the ring
// fills as the scan goes round). Right: display style. Top right: how far to look.
// While recording, the frame shows the model as it is being fused instead of the depth.
// Distance and pace come from the voice and haptic cues, not text.

import AVFoundation
import SwiftUI

struct ContentView: View {
    @StateObject private var capture = CaptureController()
    @Environment(\.scenePhase) private var scenePhase
    @AppStorage("depthStyle") private var depthStyle: DepthStyle = .turbo
    @AppStorage(ContourSettings.stepKey) private var contourStepMM = 5.0
    @AppStorage(ContourSettings.smoothKey) private var contourSmoothPx = 2
    @AppStorage(AppSettings.maxDepthKey) private var maxDepthCM = 80.0
    @State private var showScans = false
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
            // The preview layer stays (hidden under black): the rotation coordinator that orients
            // the depth view and the saved frames is tied to it.
            CameraPreview(capture: capture).ignoresSafeArea()
            Color.black.ignoresSafeArea()

            VStack(spacing: 0) {
                topBar
                depthFrame
                Spacer(minLength: 0)
                controls
                    .padding(.bottom, 18)
            }
        }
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
        .sheet(isPresented: $showScans) { ScansView() }
        .fullScreenCover(item: $model) { item in ModelView(scan: item.scan) }
        .sheet(isPresented: $showSettings) {
            DepthSettingsView(style: $depthStyle, stepMM: $contourStepMM, smoothPx: $contourSmoothPx)
                .presentationDetents([.height(depthStyle.isContour ? 430 : 330)])
                .presentationBackground(.regularMaterial)
                .presentationCornerRadius(28)
        }
    }

    private func loadThumb() {
        Task { thumb = await Task.detached(priority: .utility) { ScanInfo.latestThumbnail() }.value }
    }

    private var topBar: some View {
        HStack(spacing: 10) {
            Spacer()
            if showRange { rangePanel.transition(.move(edge: .trailing).combined(with: .opacity)) }
            Button {
                withAnimation(.spring(response: 0.3, dampingFraction: 0.85)) { showRange.toggle() }
            } label: {
                Image(systemName: "ellipsis")
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(showRange ? .black : .white)
                    .frame(width: 36, height: 36)
                    .background(showRange ? AnyShapeStyle(Color.white) : AnyShapeStyle(Color.white.opacity(0.14)), in: Circle())
            }
        }
        .frame(height: 44)
        .padding(.horizontal, 16)
        .opacity(capture.isRecording ? 0 : 1)
        .disabled(capture.isRecording)
        .animation(.easeInOut(duration: 0.2), value: capture.isRecording)
    }

    /// "Exclude beyond": everything further away is ignored by the view and the fusion.
    private var rangePanel: some View {
        HStack(spacing: 10) {
            Image(systemName: "scope").font(.system(size: 14, weight: .semibold)).foregroundStyle(.secondary)
            Slider(value: $maxDepthCM, in: 25...100, step: 1)
                .tint(.white)
            Text("\(Int(maxDepthCM)) cm")
                .font(.system(size: 13, weight: .semibold).monospacedDigit())
                .frame(width: 48, alignment: .trailing)
        }
        .padding(.horizontal, 14)
        .frame(height: 36)
        .background(.ultraThinMaterial, in: Capsule())
    }

    private var depthFrame: some View {
        ZStack {
            Color.black
            if capture.isRecording, let img = capture.liveImage {
                Image(decorative: img, scale: 1)
                    .resizable()
                    .scaledToFit()
                    .transition(.opacity)
            } else if let img = capture.depthImage {
                Image(decorative: img, scale: 1)
                    .resizable()
                    .scaledToFit()
            } else if !capture.cameraReady {
                // only until the first depth frame: why the camera isn't running, if it can't
                Text(capture.status)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .padding()
            }
        }
        .aspectRatio(3.0 / 4.0, contentMode: .fit)
        .frame(maxWidth: .infinity)
        .overlay {
            // tracking lost: a soft amber edge until it locks on again
            Rectangle()
                .strokeBorder(Color.orange.opacity(capture.isRecording && !capture.liveTracking ? 0.8 : 0), lineWidth: 3)
                .animation(.easeInOut(duration: 0.25), value: capture.liveTracking)
        }
        .animation(.easeInOut(duration: 0.3), value: capture.liveImage == nil)
    }

    private var controls: some View {
        HStack {
            scansButton
            Spacer()
            shutter
            Spacer()
            sideButton("paintpalette.fill") { showSettings = true }
        }
        .padding(.horizontal, 36)
    }

    private var scansButton: some View {
        Button { showScans = true } label: {
            Group {
                if let thumb {
                    Image(uiImage: thumb).resizable().scaledToFill()
                } else {
                    Image(systemName: "square.stack.3d.up.fill")
                        .font(.system(size: 18, weight: .semibold))
                        .foregroundStyle(.white)
                }
            }
            .frame(width: 48, height: 48)
            .background(Color.white.opacity(0.14))
            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(.white.opacity(0.25), lineWidth: 1))
        }
        .opacity(capture.isRecording ? 0 : 1)
        .disabled(capture.isRecording)
        .animation(.easeInOut(duration: 0.2), value: capture.isRecording)
    }

    private func sideButton(_ icon: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: icon)
                .font(.system(size: 18, weight: .semibold))
                .foregroundStyle(.white)
                .frame(width: 48, height: 48)
                .background(Color.white.opacity(0.14), in: Circle())
        }
        .opacity(capture.isRecording ? 0 : 1)
        .disabled(capture.isRecording)
        .animation(.easeInOut(duration: 0.2), value: capture.isRecording)
    }

    /// Play to start; while recording, a stop square inside a ring that fills with the loops.
    private var shutter: some View {
        let f = capture.isRecording ? min(capture.progressDegrees / targetDegrees, 1) : 0
        return Button { capture.toggleRecording() } label: {
            ZStack {
                Circle().stroke(Color.white.opacity(capture.isRecording ? 0.25 : 1), lineWidth: 4)
                Circle()
                    .trim(from: 0, to: f)
                    .stroke(Color.white, style: StrokeStyle(lineWidth: 4, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                    .animation(.easeOut(duration: 0.2), value: f)
                if capture.isRecording {
                    RoundedRectangle(cornerRadius: 6, style: .continuous).fill(Color.red).frame(width: 28, height: 28)
                } else {
                    Circle().fill(Color.white).padding(7)
                    Image(systemName: "play.fill")
                        .font(.system(size: 24, weight: .bold))
                        .foregroundStyle(.black)
                        .offset(x: 2)
                }
            }
            .frame(width: 74, height: 74)
            .animation(.easeInOut(duration: 0.15), value: capture.isRecording)
        }
        .sensoryFeedback(.impact(weight: .medium), trigger: capture.isRecording)
        .disabled(!capture.cameraReady)
        .opacity(capture.cameraReady ? 1 : 0.35)
    }
}

/// Display style for the depth view: a colour scale or a contour theme, and contour options.
struct DepthSettingsView: View {
    @Binding var style: DepthStyle
    @Binding var stepMM: Double
    @Binding var smoothPx: Int

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                Text("Display").font(.headline).frame(maxWidth: .infinity).padding(.top, 4)
                section("Colour", DepthStyle.colourScales)
                section("Contours", DepthStyle.contourThemes)
                if style.isContour {
                    VStack(alignment: .leading, spacing: 16) {
                        slider("Line Spacing", value: $stepMM, range: 1...20, step: 0.5,
                               label: String(format: stepMM < 10 ? "%.1f mm" : "%.0f mm", stepMM))
                        slider("Smoothing", value: Binding(get: { Double(smoothPx) }, set: { smoothPx = Int($0.rounded()) }),
                               range: 0...10, step: 1, label: smoothPx == 0 ? "Off" : "\(smoothPx) px")
                    }
                    .padding(.horizontal, 20)
                    .transition(.opacity)
                }
            }
            .padding(.vertical, 18)
        }
        .scrollBounceBehavior(.basedOnSize)
        .animation(.easeInOut(duration: 0.2), value: style.isContour)
    }

    private func section(_ title: String, _ styles: [DepthStyle]) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(title.uppercased())
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
                .padding(.horizontal, 20)
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 12) {
                    ForEach(styles) { s in swatch(s) }
                }
                .padding(.horizontal, 20)
                .padding(.vertical, 3)
            }
        }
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
                .frame(width: 64, height: 64)
                .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder(s == style ? Color.white : Color.white.opacity(0.1), lineWidth: s == style ? 2.5 : 1))
                Text(s.name)
                    .font(.caption.weight(s == style ? .semibold : .regular))
                    .foregroundStyle(s == style ? .primary : .secondary)
            }
        }
        .buttonStyle(.plain)
        .sensoryFeedback(.selection, trigger: style)
    }

    private func slider(_ title: String, value: Binding<Double>, range: ClosedRange<Double>, step: Double, label: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title).font(.subheadline.weight(.semibold))
                Spacer()
                Text(label).font(.subheadline.monospacedDigit()).foregroundStyle(.secondary)
            }
            Slider(value: value, in: range, step: step).tint(.white)
        }
    }
}

/// Swatch previews: each style drawn on the same synthetic face, rendered once.
enum Swatches {
    private static var cache: [DepthStyle: CGImage] = [:]
    private static let depth = DepthColormap.sampleDepth(w: 128, h: 128)

    static func image(_ s: DepthStyle) -> CGImage? {
        if let c = cache[s] { return c }
        let img = DepthColormap.image(depth, w: 128, h: 128, style: s, contour: ContourSettings(stepMM: 3, smoothPx: 0), maxDepth: 0.5)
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
