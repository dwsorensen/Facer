// Main screen, laid out like a camera app: the live depth view in a 3:4 frame, and three
// controls under it. Left: scans. Centre: start / stop (the ring fills as the scan goes round).
// Right: depth colours. Distance and pace come from the voice and haptic cues, not text.

import AVFoundation
import SwiftUI

struct ContentView: View {
    @StateObject private var capture = CaptureController()
    @Environment(\.scenePhase) private var scenePhase
    @AppStorage("scanMode") private var mode: ScanGuide.Mode = .orbit
    @AppStorage("depthStyle") private var depthStyle: DepthStyle = .turbo
    @AppStorage(ContourSettings.stepKey) private var contourStepMM = 5.0
    @AppStorage(ContourSettings.smoothKey) private var contourSmoothPx = 2
    @State private var showScans = false
    @State private var showSettings = false
    @State private var newScan = false

    /// Two loops make a full scan.
    private var targetDegrees: Double { 360 * Double(capture.guide.loops) }
    private var contour: ContourSettings { ContourSettings(stepMM: contourStepMM, smoothPx: contourSmoothPx) }

    var body: some View {
        ZStack {
            // The preview layer stays (hidden under black): the rotation coordinator that orients
            // the depth view and the saved frames is tied to it.
            CameraPreview(capture: capture).ignoresSafeArea()
            Color.black.ignoresSafeArea()

            VStack(spacing: 0) {
                depthFrame
                Spacer(minLength: 0)
                controls
                    .padding(.bottom, 18)
            }
        }
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
            capture.setDepthView(true)
            capture.setDepthStyle(depthStyle, contour: contour)
            capture.start()
        }
        .onDisappear { capture.stop() }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active { capture.resume() }
        }
        .onChange(of: depthStyle) { _, s in capture.setDepthStyle(s, contour: contour) }
        .onChange(of: contour) { _, c in capture.setDepthStyle(depthStyle, contour: c) }
        .onChange(of: capture.isRecording) { was, now in if was && !now { newScan = true } }
        .onChange(of: showScans) { _, open in
            // the camera and the GPU fusion would compete; nothing to see behind the list anyway
            if open { newScan = false; capture.stop() } else { capture.start() }
        }
        .sheet(isPresented: $showScans) { ScansView() }
        .sheet(isPresented: $showSettings) {
            DepthSettingsView(style: $depthStyle, stepMM: $contourStepMM, smoothPx: $contourSmoothPx, mode: $mode)
                .presentationDetents([.height(320)])
                .presentationBackground(.ultraThinMaterial)
        }
    }

    private var depthFrame: some View {
        ZStack {
            Color.black
            if let img = capture.depthImage {
                Image(decorative: img, scale: 1)
                    .resizable()
                    .scaledToFit()
            } else {
                // only shown until the first depth frame: "Starting camera…", or why it can't
                Text(capture.status)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .padding()
            }
        }
        .aspectRatio(3.0 / 4.0, contentMode: .fit)
        .frame(maxWidth: .infinity)
        .padding(.top, 8)
    }

    private var controls: some View {
        HStack {
            sideButton("square.stack.3d.up.fill", dot: newScan) { showScans = true }
            Spacer()
            shutter
            Spacer()
            sideButton("paintpalette.fill", dot: false) { showSettings = true }
        }
        .padding(.horizontal, 40)
    }

    private func sideButton(_ icon: String, dot: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: icon)
                .font(.system(size: 18, weight: .semibold))
                .foregroundStyle(.white)
                .frame(width: 46, height: 46)
                .background(Color.white.opacity(0.14), in: Circle())
                .overlay(alignment: .topTrailing) {
                    if dot { Circle().fill(Color.cyan).frame(width: 10, height: 10).offset(x: -2, y: 2) }
                }
        }
        .opacity(capture.isRecording ? 0 : 1)
        .disabled(capture.isRecording)
        .animation(.easeInOut(duration: 0.2), value: capture.isRecording)
    }

    /// Play to start; while recording, a stop square inside a ring that fills with the loops.
    private var shutter: some View {
        let f = capture.isRecording ? min(capture.progressDegrees / targetDegrees, 1) : 0
        return Button { capture.toggleRecording(mode: mode) } label: {
            ZStack {
                Circle().stroke(Color.white.opacity(capture.isRecording ? 0.25 : 0.9), lineWidth: 4)
                Circle()
                    .trim(from: 0, to: f)
                    .stroke(f >= 1 ? Color.green : Color.cyan, style: StrokeStyle(lineWidth: 4, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                    .animation(.easeOut(duration: 0.2), value: f)
                if capture.isRecording {
                    RoundedRectangle(cornerRadius: 6).fill(Color.red).frame(width: 26, height: 26)
                } else {
                    Circle().fill(Color.white).padding(7)
                    Image(systemName: "play.fill")
                        .font(.system(size: 24, weight: .bold))
                        .foregroundStyle(.black)
                        .offset(x: 2)
                }
            }
            .frame(width: 72, height: 72)
            .animation(.easeInOut(duration: 0.15), value: capture.isRecording)
        }
        .disabled(!capture.cameraReady)
        .opacity(capture.cameraReady ? 1 : 0.35)
    }
}

/// Colour map for the depth view, contour options, scan mode.
struct DepthSettingsView: View {
    @Binding var style: DepthStyle
    @Binding var stepMM: Double
    @Binding var smoothPx: Int
    @Binding var mode: ScanGuide.Mode

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 10) {
                        ForEach(DepthStyle.allCases) { s in swatch(s) }
                    }
                    .padding(.horizontal)
                }
                if style == .contours {
                    VStack(alignment: .leading, spacing: 14) {
                        slider("Line spacing", value: $stepMM, range: 1...20, step: 0.5,
                               label: String(format: stepMM < 10 ? "%.1f mm" : "%.0f mm", stepMM))
                        slider("Smoothing", value: Binding(get: { Double(smoothPx) }, set: { smoothPx = Int($0.rounded()) }),
                               range: 0...10, step: 1, label: smoothPx == 0 ? "off" : "\(smoothPx) px")
                    }
                    .padding(.horizontal)
                }
                Picker("Scan mode", selection: $mode) {
                    Text("Walk around").tag(ScanGuide.Mode.orbit)
                    Text("Swivel chair").tag(ScanGuide.Mode.swivel)
                }
                .pickerStyle(.segmented)
                .padding(.horizontal)
            }
            .padding(.vertical, 20)
        }
        .animation(.easeInOut(duration: 0.2), value: style)
    }

    private func swatch(_ s: DepthStyle) -> some View {
        Button { style = s } label: {
            VStack(spacing: 6) {
                RoundedRectangle(cornerRadius: 10)
                    .fill(LinearGradient(colors: s.stops, startPoint: .leading, endPoint: .trailing))
                    .overlay {
                        if s == .contours {
                            HStack(spacing: 6) { ForEach(0..<6, id: \.self) { i in Rectangle().fill(i % 5 == 0 ? Color.yellow : Color.teal).frame(width: 1.5) } }
                        }
                    }
                    .frame(width: 62, height: 40)
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(s == style ? Color.white : .clear, lineWidth: 2.5))
                Text(s.name).font(.caption).foregroundStyle(s == style ? .primary : .secondary)
            }
        }
        .buttonStyle(.plain)
    }

    private func slider(_ title: String, value: Binding<Double>, range: ClosedRange<Double>, step: Double, label: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title).font(.subheadline)
                Spacer()
                Text(label).font(.subheadline.monospacedDigit()).foregroundStyle(.secondary)
            }
            Slider(value: value, in: range, step: step)
        }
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
